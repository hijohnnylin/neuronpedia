import logging
import re
from collections.abc import Mapping
from typing import Protocol

import torch
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from neuronpedia_inference.config import Config
from neuronpedia_inference.endpoints.util.request_checks import reject_if_unknown_source
from neuronpedia_inference.engine_adapter import (
    BackendUnsupported,
    DfaInputs,
    DfaResult,
    LazyCaptureCache,
    capture_cache_lazy_async,
    capture_dfa_inputs,
    dense_expert_rows,
    dfa_from_v_and_probs,
)
from neuronpedia_inference.inference_utils.neuron_act_range import (
    NO_TABLE_MESSAGE,
    NeuronActRangeError,
    neuron_rarity,
)
from neuronpedia_inference.inference_utils.token_limit import raise_if_over_token_limit
from neuronpedia_inference.memory_cost import EXPERT_TOKEN_CHUNK as _EXPERT_TOKEN_CHUNK
from neuronpedia_inference.memory_cost import activation_all_cost, capture_groups
from neuronpedia_inference.sae_manager import SAEManager
from neuronpedia_inference.schemas import (
    ActivationAllFeature,
    ActivationAllRequest,
    ActivationAllResponse,
)
from neuronpedia_inference.shared import (
    LoadedModel,
    Model,
    RecoverableOutOfMemory,
    UserInputError,
    recover_from_oom,
    with_request_lock,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Result rows are [layer_num, feature_index, max_value, max_value_index, sum_values, sort_key,
# ranked_by_lowest, *activations]. sort_key is max_value or sum_values, or with
# rank_by_percentile the rarity of the neuron's rarer sort-token extreme. ranked_by_lowest is 1
# when that extreme is its lowest activation. The raw values stay as they are.
_ROW_HEADER_WIDTH = 7
_SORT_KEY_COL = 5
_RANKED_BY_LOWEST_COL = 6

# Ceiling on `num_results`. The running top-K buffer is [num_results, n_tokens + 6] and the
# response carries every one of those rows as JSON floats, so an unbounded value is both a
# memory and a payload problem. The webapp asks for 50 and caps itself at 100.
MAX_NUM_RESULTS = 1000


def resolve_sort_indexes(indexes: list[int], n_tokens: int) -> list[int]:
    """Token positions for ``indexes``, where a negative index counts from the end (-1 is the last token).

    Raises ``UserInputError`` for an index outside the prompt. Indexes must be checked here: a bad
    one reaches the GPU as an advanced index and a device-side assert kills the server.
    """
    positions = []
    for index in indexes:
        position = index + n_tokens if index < 0 else index
        if not 0 <= position < n_tokens:
            raise UserInputError(
                f"Sort by token index {index} is out of range for the given prompt, which only has {n_tokens} tokens."
            )
        positions.append(position)
    return positions


class ActivationTopKRequest(Protocol):
    """Shared fields used by single-prompt and batch activation top-K helpers."""

    num_results: int | None
    source_set: str
    selected_sources: list[str]
    ignore_bos: bool
    sort_by_token_indexes: list[int]
    rank_by_percentile: bool


def rank_by_percentile_error(request: ActivationTopKRequest) -> JSONResponse | None:
    """A 400 when `rank_by_percentile` cannot be served for this request, else None."""
    if not request.rank_by_percentile:
        return None
    if request.source_set != SAEManager.NEURONS_SOURCESET:
        return JSONResponse(
            content={"error": f"rankByPercentile is only for the {SAEManager.NEURONS_SOURCESET} source set"},
            status_code=400,
        )
    if not Config.get_instance().neuron_act_range_path:
        return JSONResponse(content={"error": NO_TABLE_MESSAGE}, status_code=400)
    return None


@router.post("/activation/all", responses={200: {"model": ActivationAllResponse}})
@with_request_lock(exclusive=False, cost=activation_all_cost)
async def activation_all(
    request: ActivationAllRequest,
):
    sae_manager = SAEManager.get_instance()
    config = Config.get_instance()
    config.check_requested_model(request.model)
    if not sae_manager.is_searchable_sae_set(request.source_set):
        logger.warning(
            "Invalid source set: %s, valid sets are %s",
            request.source_set,
            sae_manager.get_valid_sae_sets(),
        )
        return JSONResponse(content={"error": "Invalid source set"}, status_code=400)
    if (error := rank_by_percentile_error(request)) is not None:
        return error

    if len(request.selected_sources) == 0:
        request.selected_sources = sae_manager.sae_set_to_saes[request.source_set]

    unknown_source = reject_if_unknown_source(*request.selected_sources)
    if unknown_source is not None:
        return unknown_source

    # if the request doesn't start with the bos, prepend it
    bos_token = Model.get_instance().tokenizer.bos_token
    if bos_token and not request.prompt.startswith(bos_token):
        request.prompt = bos_token + request.prompt

    # # Removed this check because our SAE manager will just load and unload as needed (though it will be a little slower)
    # # Check if the number of requested layers exceeds the maximum
    # if len(request.selected_sources) > config.max_loaded_saes:
    #     logger.error(
    #         "Number of requested layers (%s) exceeds the maximum allowed (%s)",
    #         len(request.selected_sources),
    #         config.max_loaded_saes,
    #     )
    #     return JSONResponse(
    #         content={
    #             "error": f"Number of requested SAEs ({len(request.selected_sources)}) exceeds the maximum allowed ({config.max_loaded_saes})"
    #         },
    #         status_code=400,
    #     )

    try:
        logger.info("Processing activations")
        processor = ActivationProcessor()
        result = await processor.process_activations(request)
        logger.info("Activations result processed successfully")

        return result
    except (BackendUnsupported, NeuronActRangeError, UserInputError) as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)
    except Exception as e:
        # An allocation OOM here is retryable and does not poison the CUDA context, so it
        # gets a 503 and a reclaimed allocator rather than being flattened into a 500 that
        # leaves the next request to inherit the fragmentation.
        if recover_from_oom(e):
            return JSONResponse(content={"error": str(RecoverableOutOfMemory())}, status_code=503)
        logger.error(f"Error processing activations: {str(e)}")
        import traceback

        logger.error("Stack trace: %s", traceback.format_exc())
        return JSONResponse(
            content={"error": "An error occurred while processing the request"},
            status_code=500,
        )


class ActivationProcessor:
    def __init__(self) -> None:
        # Per-request memo of engine value+attn_probs caches, keyed by layer (DFA reuse).
        self._dfa_cache: dict[int, DfaInputs] = {}

    async def process_activations(self, request: ActivationAllRequest) -> ActivationAllResponse:
        model = Model.get_instance()

        # Get the first sae and check if prepend bos is true, then pass to token getter
        # first_layer = request.selected_sources[0]
        # prepend_bos = sae_manager.get_sae(first_layer).cfg.metadata.prepend_bos
        prepend_bos = False
        # if the prompt doesn't start with the bos, prepend it
        bos_token = model.tokenizer.bos_token
        if bos_token and not request.prompt.startswith(bos_token):
            request.prompt = bos_token + request.prompt

        tokens, str_tokens = self._tokenize(request.prompt, prepend_bos, request)

        request = request.model_copy(
            update={"sort_by_token_indexes": resolve_sort_indexes(request.sort_by_token_indexes, len(str_tokens))}
        )

        # Capture the sources a group at a time (capture_groups) and fold each group into the running
        # top-K as it lands, so neither the capture nor the laid-out activations of every source are
        # ever held at once.
        top_rows: torch.Tensor | None = None
        for group in capture_groups(list(request.selected_sources), len(str_tokens)):
            cache = await self._capture(tokens, group)
            top_rows = self._reduce_sources(request, cache, group, top_rows)
            del cache
        sorted_activations = [] if top_rows is None else top_rows.tolist()
        feature_activations = await self._format_result_and_calculate_dfa(sorted_activations, model, tokens, request)

        # The schema's optional `counts` (a [layer, token] histogram) is intentionally left
        # unset: no client reads it, and filling it costs a full pass over every source's
        # [d_sae, n_tokens] block plus a layers x tokens array in the payload.
        return ActivationAllResponse(
            activations=feature_activations,
            tokens=str_tokens,
        )

    async def _tokenize_and_get_cache(
        self,
        text: str,
        prepend_bos: bool,
        request: ActivationAllRequest,
    ) -> tuple[torch.Tensor, list[str], LazyCaptureCache]:
        """Process input text and return tokens, string tokens, and every selected source's capture."""
        tokens, str_tokens = self._tokenize(text, prepend_bos, request)
        return tokens, str_tokens, await self._capture(tokens, list(request.selected_sources))

    def _tokenize(
        self,
        text: str,
        prepend_bos: bool,
        request: ActivationAllRequest,
    ) -> tuple[torch.Tensor, list[str]]:
        """Tokens and string tokens of ``text``, refused over the activation token limit."""
        model = Model.get_instance()
        config = Config.get_instance()
        sae_manager = SAEManager.get_instance()

        tokens = model.to_tokens(
            text,
            prepend_bos=prepend_bos,
            truncate=False,
        )[0]
        raise_if_over_token_limit(len(tokens), config.activation_token_limit)

        str_tokens = model.to_str_tokens(text, prepend_bos=prepend_bos)

        # Ensure each selected source has metadata (hook/type) before capture: get_sae_hook
        # alone does not load, so a source missing from the startup set would otherwise hand
        # capture a None hook. Deliberately NOT get_sae -- that would stage every selected
        # source onto the GPU here (see sae_cache), when the encode loop below wants exactly
        # one at a time.
        for source in request.selected_sources:
            sae_manager.ensure_source(source)
        return tokens, str_tokens

    async def _capture(self, tokens: torch.Tensor, sources: list[str]) -> LazyCaptureCache:
        """One forward capturing the hooks ``sources`` read (backend-aware), finished on read."""
        model = Model.get_instance()
        sae_manager = SAEManager.get_instance()
        hook_names = list(dict.fromkeys(sae_manager.get_sae_hook(s) for s in sources))
        # Lazily: each source's hook is finished when the loop below reads it, so only one
        # expert-neuron visit is ever laid out flat (see LazyCaptureCache).
        return await capture_cache_lazy_async(model, tokens, hook_names)

    def _stream_top_activations(
        self,
        request: ActivationTopKRequest,
        cache: Mapping[str, torch.Tensor],
        str_tokens: list[str],
    ) -> list[list[float]]:
        """Reduce the selected sources to the global top-K, one source at a time.

        Peak GPU memory is ONE source's ``[d_sae, n_tokens]`` encode plus the
        ``[num_results, n_tokens + 6]`` result buffer, so it does not grow with the number
        of selected sources. That matters because an empty ``selected_sources`` expands to
        the whole set (the all-layers default in the UI): holding every source at once and
        then sorting a copy of the concatenation cost ~9.4 GiB for 26 gemmascope-res-65k
        sources at 550 tokens, against roughly 2.4 GiB of real headroom outside the vLLM
        pool.
        """
        top_rows = self._reduce_sources(request, cache, list(request.selected_sources), None)
        if top_rows is None:
            return []
        return top_rows.tolist()

    def _reduce_sources(
        self,
        request: ActivationTopKRequest,
        cache: Mapping[str, torch.Tensor],
        sources: list[str],
        top_rows: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Fold ``sources`` (all captured in ``cache``) into the running top-K ``top_rows``."""
        sae_manager = SAEManager.get_instance()
        # OpenAPI default is 25; treat an explicit null the same way.
        num_results = min(
            request.num_results if request.num_results is not None else 25,
            MAX_NUM_RESULTS,
        )

        model = Model.get_instance()
        # With no BOS token (Qwen3), position 0 is a real token, so keep it.
        drop_bos = request.ignore_bos and model.default_prepend_bos and bool(model.tokenizer.bos_token)

        for selected_source in sources:
            layer_num = self._get_layer_num(selected_source)
            hook_name = sae_manager.get_sae_hook(selected_source)
            sae_type = sae_manager.get_sae_type(selected_source)

            # The batch endpoint hands in a plain dict of already-sliced tensors, which has no routed parts.
            expert_parts = (
                cache.expert_parts(hook_name) if sae_type == "neurons" and isinstance(cache, LazyCaptureCache) else None
            )
            if expert_parts is not None:
                candidates = self._expert_source_top_rows(
                    expert_parts, layer_num, request, num_results, drop_bos=drop_bos
                )
                top_rows = self._merge_top_rows(top_rows, candidates, request, num_results)
                del expert_parts, candidates
                continue

            activations_by_index = self._get_activations_by_index(sae_type, selected_source, cache, hook_name)

            if drop_bos:
                activations_by_index[:, 0] = 0

            candidates = self._source_top_rows(activations_by_index, layer_num, request, num_results)
            top_rows = self._merge_top_rows(top_rows, candidates, request, num_results)

            # Drop this source's [d_sae, n_tokens] block before encoding the next one. The
            # caching allocator then reuses the same block, which is the whole point.
            del activations_by_index, candidates

        return top_rows

    def _source_top_rows(
        self,
        activations_by_index: torch.Tensor,
        layer_num: int,
        request: ActivationTopKRequest,
        num_results: int,
    ) -> torch.Tensor:
        """The best ``num_results`` rows from ONE source, in descending sort-key order.

        Reducing per source before merging is exact, not an approximation: the sort key is
        per-row and rows are never combined across sources, so the global top-K can draw at
        most K rows from any single source.
        """
        device = Config.get_instance().device
        max_values, max_indices = torch.max(activations_by_index, dim=1)

        if request.sort_by_token_indexes:
            # Re-check against the ACTUAL captured width, not len(str_tokens) as the caller
            # did: these are GPU advanced indices, so an out-of-range one triggers a
            # device-side assert that poisons the CUDA context and kills the whole server
            # rather than failing this one request. Tripping this means the backend captured
            # fewer positions than the prompt has tokens.
            captured_len = activations_by_index.shape[1]
            out_of_range = [i for i in request.sort_by_token_indexes if i < 0 or i >= captured_len]
            if out_of_range:
                raise ValueError(
                    f"Sort by token indexes {out_of_range} are out of range for the captured "
                    f"activations, which cover only {captured_len} token position(s)."
                )
            sort_acts = activations_by_index[:, request.sort_by_token_indexes]
            sum_values = sort_acts.sum(dim=1)
            sort_key = sum_values
        else:
            sort_acts = activations_by_index
            sum_values = torch.zeros_like(max_values)
            sort_key = max_values

        ranked_by_lowest = torch.zeros_like(max_values)
        if request.rank_by_percentile:
            # Rarity is monotonic in each tail, so the rarest sort token is the highest or the lowest one.
            sort_key, low_is_rarer = neuron_rarity(
                Config.get_instance().neuron_act_range_path,
                layer_num,
                sort_acts.max(dim=1).values,
                sort_acts.min(dim=1).values,
            )
            ranked_by_lowest = low_is_rarer.to(max_values.dtype)

        keep = min(num_results, int(sort_key.shape[0]))
        # Stable, so equal keys keep feature-index order. Ties are the common case rather
        # than a curiosity: on a short prompt most features never fire, so the tail of the
        # top-K is all exact zeros.
        _, order = torch.sort(sort_key.to(torch.float32), descending=True, stable=True)
        order = order[:keep]

        return torch.cat(
            (
                torch.full((keep, 1), layer_num, dtype=torch.float32, device=device),
                order.unsqueeze(1).to(torch.float32).to(device),
                max_values[order].unsqueeze(1).to(torch.float32).to(device),
                max_indices[order].unsqueeze(1).to(torch.float32).to(device),
                sum_values[order].unsqueeze(1).to(torch.float32).to(device),
                sort_key[order].unsqueeze(1).to(torch.float32).to(device),
                ranked_by_lowest[order].unsqueeze(1).to(torch.float32).to(device),
                activations_by_index[order].to(torch.float32).to(device),
            ),
            dim=1,
        )

    def _expert_source_top_rows(
        self,
        expert_parts: tuple[torch.Tensor, torch.Tensor],
        layer_num: int,
        request: ActivationTopKRequest,
        num_results: int,
        *,
        drop_bos: bool,
    ) -> torch.Tensor:
        """:meth:`_source_top_rows` of an expert-neuron visit, from its routed capture.

        The same rows, bit for bit, without ever holding the visit at full width: a token's
        unrouted experts are exact zeros in the flat layout, so it is laid out on the GPU
        ``_EXPERT_TOKEN_CHUNK`` tokens at a time, which is all a max or a min over tokens needs.
        Only the ``num_results`` chosen neurons are then read over every token. A sum over sort
        tokens is taken over all of them at once, as the flat path sums them, so its rounding is
        the same.
        """
        device = Config.get_instance().device
        acts, ids = (t.to(device) for t in expert_parts)
        if drop_bos:
            acts = acts.clone()
            acts[0] = 0
        n_tokens = int(acts.shape[0])

        def token_rows(positions: torch.Tensor | slice) -> torch.Tensor:
            return dense_expert_rows(acts[positions], ids[positions])

        chunks = [slice(start, start + _EXPERT_TOKEN_CHUNK) for start in range(0, n_tokens, _EXPERT_TOKEN_CHUNK)]
        sum_values: torch.Tensor | None = None
        if request.sort_by_token_indexes:
            out_of_range = [i for i in request.sort_by_token_indexes if i < 0 or i >= n_tokens]
            if out_of_range:
                raise ValueError(
                    f"Sort by token indexes {out_of_range} are out of range for the captured "
                    f"activations, which cover only {n_tokens} token position(s)."
                )
            sort_acts = token_rows(torch.tensor(request.sort_by_token_indexes, device=device)).T
            sum_values = sort_acts.sum(dim=1)
            highest, lowest = sort_acts.max(dim=1).values, sort_acts.min(dim=1).values
            sort_key = sum_values
            del sort_acts
        else:
            highest = lowest = None
            for chunk in chunks:
                rows = token_rows(chunk)
                top, bottom = rows.max(dim=0).values, rows.min(dim=0).values
                highest = top if highest is None else torch.maximum(highest, top)
                lowest = bottom if lowest is None else torch.minimum(lowest, bottom)
                del rows
            assert highest is not None and lowest is not None
            sort_key = highest

        ranked_by_lowest = torch.zeros_like(highest)
        if request.rank_by_percentile:
            sort_key, low_is_rarer = neuron_rarity(
                Config.get_instance().neuron_act_range_path, layer_num, highest, lowest
            )
            ranked_by_lowest = low_is_rarer.to(highest.dtype)

        keep = min(num_results, int(sort_key.shape[0]))
        _, order = torch.sort(sort_key.to(torch.float32), descending=True, stable=True)
        order = order[:keep]

        # The chosen neurons over every token: [keep, n_tokens].
        chosen = torch.cat([token_rows(chunk)[:, order] for chunk in chunks], dim=0).T
        max_values, max_indices = torch.max(chosen, dim=1)
        chosen_sums = sum_values[order] if sum_values is not None else torch.zeros_like(max_values)
        return torch.cat(
            (
                torch.full((keep, 1), layer_num, dtype=torch.float32, device=device),
                order.unsqueeze(1).to(torch.float32),
                max_values.unsqueeze(1).to(torch.float32),
                max_indices.unsqueeze(1).to(torch.float32),
                chosen_sums.unsqueeze(1).to(torch.float32),
                sort_key[order].unsqueeze(1).to(torch.float32),
                ranked_by_lowest[order].unsqueeze(1).to(torch.float32),
                chosen.to(torch.float32),
            ),
            dim=1,
        )

    def _merge_top_rows(
        self,
        top_rows: torch.Tensor | None,
        candidates: torch.Tensor,
        request: ActivationTopKRequest,
        num_results: int,
    ) -> torch.Tensor:
        """Fold one source's rows into the running top-K.

        ``top_rows`` is concatenated ahead of ``candidates`` and the sort is stable, so among
        equal keys the earlier source wins -- the same order the single global sort over the
        full concatenation used to produce.
        """
        if top_rows is None:
            return candidates
        merged = torch.cat((top_rows, candidates), dim=0)
        _, order = torch.sort(merged[:, _SORT_KEY_COL], descending=True, stable=True)
        return merged[order[:num_results]]

    def _get_activations_by_index(
        self,
        sae_type: str,
        selected_source: str,
        cache: Mapping[str, torch.Tensor],
        hook_name: str,
    ) -> torch.Tensor:
        """Get activations by index for a specific layer and SAE type."""
        if sae_type == "neurons":
            mlp_activation_data = cache[hook_name].to(Config.get_instance().device)
            return torch.transpose(mlp_activation_data[0], 0, 1)

        activation_data = cache[hook_name].to(Config.get_instance().device)
        feature_activation_data = SAEManager.get_instance().get_sae(selected_source).encode(activation_data)
        return torch.transpose(feature_activation_data.squeeze(0), 0, 1)

    async def _format_result_and_calculate_dfa(
        self,
        sorted_activations: list[list[float]],
        model: LoadedModel,
        tokens: torch.Tensor,
        request: ActivationTopKRequest,
    ) -> list[ActivationAllFeature]:
        """Format results and if needed, calculate DFA values for sorted activations.

        DFA (attention probs x value) runs on EagerModel and vLLM (off-kernel recompute);
        per-layer capture is memoized in ``self._dfa_cache`` and reused across features.
        """
        feature_activations: list[ActivationAllFeature] = []
        for result in sorted_activations:
            source = (
                f"{int(result[0])}-{request.source_set}" if request.source_set != "neurons" else str(int(result[0]))
            )
            feature_index = int(result[1])
            max_value = result[2]
            max_value_index = int(result[3])
            sum_values = result[4]

            feature_activation = ActivationAllFeature(
                source=source,
                index=feature_index,
                values=result[_ROW_HEADER_WIDTH:],
                sum_values=sum_values,
                max_value=max_value,
                max_value_index=max_value_index,
                ranked_by_lowest=bool(result[_RANKED_BY_LOWEST_COL]) if request.rank_by_percentile else None,
            )
            if SAEManager.get_instance().is_dfa_enabled(source):
                dfa = await self._calculate_dfa_values(
                    model,
                    tokens,
                    int(result[0]),
                    feature_index,
                    max_value_index,
                    request.source_set,
                )
                feature_activation.dfa_values = dfa["dfa_values"]
                feature_activation.dfa_target_index = dfa["dfa_target_index"]
                feature_activation.dfa_max_value = dfa["dfa_max_value"]

            feature_activations.append(feature_activation)

        return feature_activations

    async def _dfa_layer_cache(self, model: LoadedModel, tokens: torch.Tensor, layer_num: int):
        """Memoized backend-aware (value, attn_probs, dims) for a layer (reused across features)."""
        cached = self._dfa_cache.get(layer_num)
        if cached is None:
            cached = await capture_dfa_inputs(model, tokens, layer_num)
            self._dfa_cache[layer_num] = cached
        return cached

    async def _calculate_dfa_values(
        self,
        model: LoadedModel,
        tokens: torch.Tensor,
        layer_num: int,
        idx: int,
        max_value_index: int,
        source_set: str,
    ) -> DfaResult:
        """DFA for one feature (GQA-aware), backend-agnostic via the shared engine helper."""
        encoder = SAEManager.get_instance().get_sae(f"{layer_num}-{source_set}")
        v, attn_weights, dims = await self._dfa_layer_cache(model, tokens, layer_num)
        return dfa_from_v_and_probs(
            v,
            attn_weights,
            encoder.W_enc,
            idx,
            max_value_index,
            value_constant=getattr(encoder, "value_constant", None),
            **dims,
        )

    @staticmethod
    def _get_layer_num(sae_id: str) -> int:
        """Get layer number from SAE ID."""
        try:
            return int(sae_id.split("-")[0]) if not sae_id.isdigit() else int(sae_id)

        except ValueError as e:
            if "blocks" in sae_id:
                pattern = r"blocks\.(\d+)\.hook"
                match = re.search(pattern, sae_id)
                if match:
                    return int(match.group(1))
                raise ValueError(f"Can't retrieve layer number from SAE ID: {sae_id}") from e
            if "layer" in sae_id:
                pattern = r"layer_(\d+)"
                match = re.search(pattern, sae_id)
                if match:
                    return int(match.group(1))
                raise ValueError(f"Can't retrieve layer number from SAE ID: {sae_id}") from e
            raise ValueError(f"Can't retrieve layer number from SAE ID: {sae_id}") from e
