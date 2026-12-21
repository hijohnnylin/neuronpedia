"""Faster feature collection for llamascopium's CRM attribution.

llamascopium's ``greedily_collect_attribution`` (at the pinned rev) re-ranks the candidate features
after every backward batch: it re-normalizes the whole attribution matrix, re-indexes it and
appends each batch's rows with ``torch.cat``, which costs more than the backward passes
themselves. The version here ranks every ``UPDATE_INTERVAL`` batches (as circuit-tracer does), not
at all when every active feature fits under the cap, and writes rows into a preallocated buffer
with a normalizing scale per row instead of a normalized copy. On Gemma 2 2B with Lorsa and
transcoders this is about 4x faster per graph and uses less GPU memory, with replacement and
completeness scores unchanged to within 5e-5.

It also clamps the cap to the number of active features. Upstream, a cap above that count makes
the last batches select already collected features again.

:func:`install` swaps it into ``llamascopium.circuits.attribution``, whose ``attribute`` looks the
function up there at call time; nothing else in llamascopium changes. Derived from llamascopium
(OpenMOSS, MIT licensed). See NOTICE.
"""

from __future__ import annotations

import torch
from llamascopium.circuits import attribution as _attribution
from llamascopium.circuits.attribution import IntermediateRefs, NodeRefs, attribution_scores
from llamascopium.circuits.indexed_tensor import NodeDimension, NodeIndexedMatrix
from llamascopium.utils.distributed.ops import maybe_local_map
from llamascopium.utils.timer import timer
from tqdm import tqdm

# Backward batches between re-rankings. 1 ranks after every batch, as upstream does.
UPDATE_INTERVAL = 4


def greedily_collect_attribution(
    targets: NodeRefs,
    sources: NodeRefs,
    intermediates: IntermediateRefs,
    max_intermediates: int,
    reduction_weight: torch.Tensor,
    max_iter: int = 100,
    update_interval: int = UPDATE_INTERVAL,
) -> tuple[NodeIndexedMatrix, NodeDimension]:
    """Greedily collect attribution from targets to sources through intermediates.

    A drop-in replacement for llamascopium's function of the same name, returning the same matrix and
    collected nodes. Rows go into a preallocated buffer with a normalizing scale per row, the
    ranking runs every ``update_interval`` backward batches, and not at all when every active
    intermediate is collected. The ranking's influence is the same quantity as llamascopium's
    ``compute_intermediates_attribution`` reduced by ``reduction_weight``, summed in another order.
    """

    assert targets.device_mesh is None, "the local greedily_collect_attribution does not support tensor parallelism"
    all_sources = sources + intermediates.downstream
    down = intermediates.downstream.dimension
    n_targets, n_sources = len(targets.dimension), len(all_sources.dimension)
    max_intermediates = min(max_intermediates, len(down))
    batch_size = targets.batch_size
    dtype = targets.dtype

    rows = torch.zeros(n_targets + max_intermediates, n_sources, device=targets.device, dtype=dtype)
    # Row i normalized, as get_normalized_matrix: |rows[i]| * inv_norm[i]. Kept as a scale, not a copy.
    inv_norm = torch.zeros(len(rows), device=targets.device, dtype=torch.float32)
    down_cols = all_sources.dimension.nodes_to_offsets(down)  # column of each intermediate
    n_rows = 0

    @timer.time("per_target_attribution")
    def per_target_attribution(targets: NodeRefs) -> torch.Tensor:
        root = maybe_local_map(torch.diag)(torch.cat(targets.values, dim=1))
        grad_refs = torch.autograd.grad(
            root.sum(),
            all_sources.refs(),
            retain_graph=True,
            materialize_grads=True,
        )
        return attribution_scores(grad_refs, all_sources)[: root.shape[0]]

    def write_rows(scores: torch.Tensor) -> None:
        nonlocal n_rows
        scores = scores.to(dtype)
        end = n_rows + scores.shape[0]
        rows[n_rows:end] = scores
        inv_norm[n_rows:end] = 1 / scores.abs().sum(dim=1, dtype=torch.float32).clamp(min=1e-8)
        n_rows = end

    for target_batch in targets.iter_batches(batch_size):
        write_rows(per_target_attribution(target_batch))

    @timer.time("influence")
    def influence(collected_idx: torch.Tensor) -> torch.Tensor:
        """Influence of every intermediate on the targets, weighted by reduction_weight.

        sum_k w T I^k A, with T the targets' rows, A the collected rows and I their columns of A
        (all normalized): the I^k terms are summed first, so A is read once.
        """
        w = reduction_weight.float() * inv_norm[:n_targets]
        total = w.to(dtype) @ rows[:n_targets].abs()
        if len(collected_idx) > 0:
            cols = down_cols[collected_idx]
            inv = inv_norm[n_targets:n_rows]
            i2i = rows[n_targets:n_rows][:, cols].abs() * inv[:, None].to(dtype)
            cur = w.to(dtype) @ rows[:n_targets, cols].abs()
            acc = torch.zeros(len(cols), device=rows.device, dtype=torch.float32)
            for it in range(max_iter):
                acc += cur
                cur = cur @ i2i
                if it % 8 == 7 and not torch.any(cur):  # one CPU sync per 8 steps
                    break
            acc = (acc * inv).to(dtype)
            total = total.float()
            for s in range(0, len(cols), 1024):  # |A| in chunks, to bound the temporary
                e = min(s + 1024, len(cols))
                total += (acc[s:e] @ rows[n_targets + s : n_targets + e].abs()).float()
            total = total.to(dtype)
        return total[down_cols]

    order: list[torch.Tensor] = []
    n_collected = 0
    if max_intermediates == len(down):  # every intermediate: no ranking needed
        pending = torch.arange(len(down), device=down_cols.device)
    else:
        pending = down_cols.new_empty(0)
    with tqdm(total=max_intermediates, desc="OV Attribution") as pbar:
        while n_collected < max_intermediates:
            if len(pending) == 0:
                n = min(update_interval * batch_size, max_intermediates - n_collected)
                scores = influence(torch.cat(order) if order else down_cols.new_empty(0))
                if order:
                    scores[torch.cat(order)] = float("-inf")
                pending = torch.topk(scores, k=n).indices
            batch, pending = pending[:batch_size], pending[batch_size:]
            selected_nodes = down.offsets_to_nodes(batch)
            write_rows(per_target_attribution(intermediates.upstream[selected_nodes]))
            order.append(batch)
            n_collected += len(batch)
            pbar.update(len(batch))

    collected = down.offsets_to_nodes(torch.cat(order)) if order else NodeDimension.empty(device=targets.device)
    attribution = NodeIndexedMatrix.from_data(
        rows[:n_rows], dimensions=(targets.dimension + collected, all_sources.dimension)
    )
    return attribution, collected


def install() -> None:
    """Use :func:`greedily_collect_attribution` in llamascopium's ``attribute``. Idempotent."""
    _attribution.greedily_collect_attribution = greedily_collect_attribution
