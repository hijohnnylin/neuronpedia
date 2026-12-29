"""SAEs trained on a processed TransformerLens model get the input they were trained on.

Covers centered writing weights and the value-vector constant that fold_value_biases moves out of z.
"""

from typing import Any
from unittest.mock import patch

import pytest
import torch
from sae_lens.saes.sae import SAE, SAEMetadata
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig
from transformers import GPT2Model

from neuronpedia_inference.engine_adapter import dfa_from_v_and_probs
from neuronpedia_inference.saes import saelens
from neuronpedia_inference.saes.saelens import SaeLensSAE, center_activations, gpt2_value_constant

D_IN, D_SAE = 8, 16
CENTERED = {"center_writing_weights": True}
# What SAELens records for gpt2-small att-kk. Centering does not change z, so it must not center it.
FOLDED = {"center_writing_weights": True, "fold_ln": True, "fold_value_biases": True}


def build_sae(hook_name: str, kwargs: dict[str, Any] | None) -> StandardSAE:
    """A small SAE with fixed random weights and the given SAELens metadata."""
    metadata = SAEMetadata(model_name="gpt2-small", hook_name=hook_name, model_from_pretrained_kwargs=kwargs)
    cfg = StandardSAEConfig(d_in=D_IN, d_sae=D_SAE, dtype="float32", device="cpu", metadata=metadata)
    if hook_name.endswith("hook_z"):
        cfg.reshape_activations = "hook_z"
    sae = StandardSAE(cfg)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in sae.parameters():
            param.copy_(torch.randn(param.shape, generator=generator))
    return sae


def _load(hook_name: str, kwargs: dict[str, Any] | None) -> Any:
    with patch.object(SAE, "from_pretrained", return_value=build_sae(hook_name, kwargs)):
        return SaeLensSAE.load("release", "sae", "cpu", "float32")[0]


@pytest.fixture
def x() -> torch.Tensor:
    """Activations whose per-position mean is far from zero."""
    return torch.randn(1, 5, D_IN, generator=torch.Generator().manual_seed(1)) + 3.0


@pytest.mark.parametrize("hook_name", ["blocks.7.hook_resid_pre", "blocks.11.hook_resid_post"])
def test_residual_sae_encodes_the_centered_input(hook_name: str, x: torch.Tensor):
    plain, centered = _load(hook_name, None), _load(hook_name, CENTERED)

    torch.testing.assert_close(centered.encode(x), plain.encode(center_activations(x)))
    assert not torch.allclose(centered.encode(x), plain.encode(x))
    # The model's own mean no longer reaches the features.
    torch.testing.assert_close(centered.encode(x + 5.0), centered.encode(x), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("hook_name", "kwargs"),
    [
        ("blocks.7.hook_resid_pre", None),
        ("blocks.7.hook_resid_pre", {"center_writing_weights": False}),
        ("blocks.7.attn.hook_z", CENTERED),
        ("blocks.7.ln2.hook_normalized", CENTERED),
        ("blocks.7.hook_resid_pre", {"fold_value_biases": True}),
    ],
)
def test_other_saes_encode_the_raw_input(hook_name: str, kwargs: dict[str, Any] | None, x: torch.Tensor):
    sae = _load(hook_name, kwargs)
    expected = torch.relu((x - sae.b_dec * sae.cfg.apply_b_dec_to_input) @ sae.W_enc + sae.b_enc)
    torch.testing.assert_close(sae.encode(x), expected)


def test_folded_value_biases_encode_z_without_the_value_constant(x: torch.Tensor, monkeypatch: pytest.MonkeyPatch):
    constant = torch.arange(D_IN, dtype=torch.float32)
    monkeypatch.setattr(saelens, "gpt2_value_constant", lambda layer: constant * layer)
    plain = _load("blocks.5.attn.hook_z", None)
    sae = _load("blocks.5.attn.hook_z", FOLDED)

    features = plain.encode(x)
    torch.testing.assert_close(sae.encode(x + 5 * constant), features, atol=1e-4, rtol=1e-4)
    # The reconstruction is of the engine's own z.
    torch.testing.assert_close(sae.decode(features), plain.decode(features) + 5 * constant)


def test_folded_value_biases_are_refused_for_another_model():
    sae = build_sae("blocks.5.attn.hook_z", FOLDED)
    sae.cfg.metadata.model_name = "pythia-70m"
    with patch.object(SAE, "from_pretrained", return_value=sae), pytest.raises(ValueError, match="gpt2-small"):
        SaeLensSAE.load("release", "sae", "cpu", "float32")


def test_dfa_with_a_value_constant_sums_to_the_encoder_input():
    """Attribution over source positions adds up to (z - constant) @ W_enc."""
    generator = torch.Generator().manual_seed(2)
    n_heads, head_dim, seq = 2, 4, 5
    v = torch.randn(1, seq, n_heads, head_dim, generator=generator)
    attn = torch.softmax(torch.randn(1, n_heads, seq, seq, generator=generator), dim=-1)
    w_enc, constant = torch.randn(D_IN, D_SAE, generator=generator), torch.randn(D_IN, generator=generator)
    z = torch.einsum("hds,shk->dhk", attn[0], v[0]).reshape(seq, D_IN)

    dfa = dfa_from_v_and_probs(
        v, attn, w_enc, 3, 4, n_heads=n_heads, n_kv_heads=n_heads, head_dim=head_dim, value_constant=constant
    )
    assert sum(dfa["dfa_values"]) == pytest.approx(((z[4] - constant) @ w_enc[:, 3]).item(), abs=1e-5)


def test_gpt2_value_constant_is_what_a_flat_input_leaves():
    """Checked against the model itself: LayerNorm of a constant vector is its bias alone."""
    block: Any = GPT2Model.from_pretrained("openai-community/gpt2").h[6]
    with torch.no_grad():
        value = block.attn.c_attn(block.ln_1(torch.ones(1, 1, 768)))[0, 0, 2 * 768 :]
    torch.testing.assert_close(gpt2_value_constant(6), value, atol=1e-5, rtol=1e-4)
