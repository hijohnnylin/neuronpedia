import logging
import re
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from sae_lens.saes.sae import SAE
from safetensors import safe_open

from neuronpedia_inference.saes.base import BaseSAE

logger = logging.getLogger(__name__)

# Hook points that carry what the model writes to its residual stream. Centering the writing
# weights moves these and nothing else: attention's z and every post-LayerNorm input are the same
# with or without it.
_RESIDUAL_WRITE_HOOKS = ("hook_resid_pre", "hook_resid_mid", "hook_resid_post", "hook_attn_out", "hook_mlp_out")


def center_activations(x: torch.Tensor) -> torch.Tensor:
    """Subtract each position's mean over the hidden dimension."""
    return x - x.mean(dim=-1, keepdim=True)


def _model_kwargs(sae: Any) -> dict[str, Any]:
    """How SAELens says the model ``sae`` was trained on was loaded."""
    return getattr(sae.cfg.metadata, "model_from_pretrained_kwargs", None) or {}


def _hook_name(sae: Any) -> str:
    return getattr(sae.cfg.metadata, "hook_name", None) or ""


def needs_centered_input(sae: Any) -> bool:
    """Whether ``sae`` was trained on a model whose residual writes had zero mean.

    TransformerLens' ``center_writing_weights`` subtracts the d_model mean from everything written
    to the residual stream. SAELens records it for the SAEs trained that way (gpt2-small res-jb and
    its feature-splitting set), and the engine runs the unprocessed HF weights, so the SAE's input
    has to be centered to match.
    """
    return _model_kwargs(sae).get("center_writing_weights") is True and _hook_name(sae).endswith(_RESIDUAL_WRITE_HOOKS)


def has_folded_value_biases(sae: Any) -> bool:
    """Whether ``sae`` reads z from a model whose z had no input-independent part.

    TransformerLens' ``fold_value_biases``, after ``fold_ln``, moves the part of every value vector
    that does not depend on the input out of z and into b_O. SAELens records it for the gpt2-small
    att-kk SAEs. See `gpt2_value_constant`.
    """
    return _model_kwargs(sae).get("fold_value_biases") is True and _hook_name(sae).endswith("attn.hook_z")


_GPT2_REPO = "openai-community/gpt2"
_Z_LAYER = re.compile(r"^blocks\.(\d+)\.")


def gpt2_value_constant(layer: int) -> torch.Tensor:
    """The input-independent part of GPT-2 small's value vectors at ``layer``, ``[n_heads * d_head]``.

    A value is ``(x_normalized * w + b_ln) @ W_V + b_V``, so ``b_ln @ W_V + b_V`` is the same at every
    position. Attention weights sum to one, so z carries exactly this constant.
    """
    path = hf_hub_download(_GPT2_REPO, "model.safetensors")
    with safe_open(path, framework="pt") as weights:
        c_attn = weights.get_tensor(f"h.{layer}.attn.c_attn.weight")
        c_attn_bias = weights.get_tensor(f"h.{layer}.attn.c_attn.bias")
        ln_bias = weights.get_tensor(f"h.{layer}.ln_1.bias")
    d_model = ln_bias.shape[0]
    # c_attn is q, k and v side by side.
    return ln_bias @ c_attn[:, 2 * d_model :] + c_attn_bias[2 * d_model :]


def remove_input_constant(sae: Any, constant: torch.Tensor) -> None:
    """Make ``sae`` read ``x - constant`` where the engine gives it ``x``.

    Moving it into b_dec does both halves: encode subtracts b_dec, and decode adds it back, so the
    reconstruction is of the engine's own z. DFA splits z into value vectors and needs the constant
    itself, so it is kept on the SAE.
    """
    if not sae.cfg.apply_b_dec_to_input:
        raise ValueError("The constant can only move into b_dec if the encoder subtracts b_dec")
    with torch.no_grad():
        sae.b_dec += constant.to(sae.b_dec)
    sae.value_constant = constant


class SaeLensSAE(BaseSAE):
    @staticmethod
    def load(release: str, sae_id: str, device: str, dtype: str) -> tuple[Any, str]:
        # load to cpu first, then GPU - this reduces fragmentation of the GPU memory (saves memory)
        loaded_sae = SAE.from_pretrained(
            release=release,
            sae_id=sae_id,
            device="cpu",
            dtype=dtype,
        )
        loaded_sae.to(device)
        # Attention-output SAEs (`hook_z`: gpt2 att-kk, gemma-2 gemmascope-att) come out of
        # SAELens with input reshaping ON, which folds the last two dims of the input
        # (`... n_heads d_head -> ... (n_heads d_head)`) because TransformerLens' hook_z is
        # [batch, pos, n_heads, d_head]. The engine captures z as the attention output
        # projection's INPUT, which is already concatenated ([batch, pos, n_heads*d_head] ==
        # d_in), so leaving the reshape on folds the position axis into d_in instead and
        # `encode` fails on a `[1, pos*d_in]` tensor. Everything else here (W_enc columns for
        # DFA, W_dec rows for steering) is already in that concatenated space.
        if getattr(loaded_sae.cfg, "reshape_activations", "none") == "hook_z":
            loaded_sae.turn_off_forward_pass_hook_z_reshaping()
        if needs_centered_input(loaded_sae):
            # reshape_fn_in is the first thing every architecture's encode applies to its input, so
            # setting it here covers each endpoint without any of them knowing about centering.
            loaded_sae.reshape_fn_in = center_activations
            logger.info("Centering the input of %s/%s (center_writing_weights)", release, sae_id)
        if has_folded_value_biases(loaded_sae):
            layer = _Z_LAYER.match(_hook_name(loaded_sae))
            model_name = loaded_sae.cfg.metadata.model_name
            # The constant is read from GPT-2 small's weights, so no other model may use it.
            if layer is None or model_name != "gpt2-small":
                raise ValueError(f"fold_value_biases is only handled for gpt2-small, not {release}/{sae_id}")
            remove_input_constant(loaded_sae, gpt2_value_constant(int(layer[1])))
            logger.info("Removing the constant value-vector term from the input of %s/%s", release, sae_id)
        if loaded_sae.cfg.architecture() in ["temporal"]:
            logger.info("Temporal architecture detected, skipping fold_W_dec_norm")
        elif not getattr(loaded_sae.cfg, "rescale_acts_by_decoder_norm", True):
            # Folding W_dec_norm is not safe for TopK SAEs when
            # rescale_acts_by_decoder_norm is False, since it would change which
            # features are selected in the top-k. Leave the weights as trained.
            logger.info("rescale_acts_by_decoder_norm is False, skipping fold_W_dec_norm")
        else:
            loaded_sae.fold_W_dec_norm()
        loaded_sae.eval()

        return loaded_sae, loaded_sae.cfg.metadata.hook_name
