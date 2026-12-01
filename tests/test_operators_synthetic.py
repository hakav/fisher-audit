"""Small native Hugging Face fixtures. No weights or tokenizers are downloaded."""

import json

import numpy as np
import pytest
import torch
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from fisher_audit import FisherAuditor, HFSuffixAdapter, audit_vector, prefix_token_split, quiet_wrap, verify_adapter
from fisher_audit.operators import apply_fisher_cov, curvature_terms, fisher_vp


MODEL_CASES = (
    pytest.param(Qwen2Config, Qwen2ForCausalLM, {}, id="qwen2"),
    pytest.param(LlamaConfig, LlamaForCausalLM, {}, id="llama"),
    pytest.param(MistralConfig, MistralForCausalLM, {"sliding_window": 4}, id="mistral"),
    pytest.param(
        Gemma2Config, Gemma2ForCausalLM,
        {"head_dim": 8, "query_pre_attn_scalar": 8, "sliding_window": 4, "final_logit_softcapping": 30.0},
        id="gemma2-softcap",
    ),
)


@pytest.fixture(scope="module", autouse=True)
def small_fixture_threads():
    count = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(count)


def _tiny(config_type, model_type, extras):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1337)
        config = config_type(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32, **extras,
        )
        config._attn_implementation = "eager"
        return model_type(config).eval()


def _dense_fisher(adapter, state, direction, targets):
    jacobian = torch.func.jacrev(lambda h: adapter.suffix_logits(state, h))(state.h_cut)
    j = jacobian.detach().cpu().double().numpy()
    p = state.clean_probs
    cov = np.diag(p) - np.outer(p, p)
    if targets is not None:
        idx = np.array(targets)
        pt = p[idx]
        cov[np.ix_(idx, idx)] -= np.diag(pt) - np.outer(pt, pt) / pt.sum()
    return j.T @ cov @ j @ direction


@pytest.mark.parametrize("config_type,model_type,extras", MODEL_CASES)
def test_synthetic_public_api(config_type, model_type, extras):
    adapter = HFSuffixAdapter(_tiny(config_type, model_type, extras), tokenizer=None, cut_layer=1, device="cpu")
    auditor = FisherAuditor(adapter)
    rng = np.random.default_rng(32)
    direction = rng.normal(size=adapter.hidden_size)
    direction /= np.linalg.norm(direction)
    targets = (2, 3)
    train = [adapter.prepare_prompt(ids) for ids in ([1, 2, 4, 8, 11], [3, 10, 12, 14, 21, 33, 42])]
    heldout = [adapter.prepare_prompt(ids) for ids in ([2, 5, 6, 9, 13, 17, 26], [13, 9, 7, 42, 55, 33])]
    report = verify_adapter(auditor, heldout, target_ids=targets)
    assert report["passed"]
    assert report["checks"]["immutable_prefix_cache"]["passed"]
    assert report["checks"]["zero_dose"]["max_error"] == 0
    assert report["checks"]["forward_parity"]["max_error"] < 1e-4
    gate_stats = {name: item.get("max_error", item.get("min_rayleigh_or_ritz"))
                  for name, item in report["checks"].items()}
    print(f"{config_type.__name__} verification {json.dumps(gate_stats, sort_keys=True)}")
    assert heldout[0].h_cut.shape == (32,)
    assert heldout[0].h_cut.dtype == torch.float32
    assert heldout[0].clean_probs.dtype == np.float64
    assert heldout[0].clean_probs.sum() == pytest.approx(1, abs=1e-14)
    assert all(not value.requires_grad for layer in heldout[0].prefix_kv for value in layer)

    for protected in (None, targets):
        dense = _dense_fisher(adapter, heldout[0], direction, protected)
        np.testing.assert_allclose(fisher_vp(adapter, heldout[0], direction, protected), dense, rtol=2e-5, atol=1e-8)
        audit = audit_vector(
            auditor, heldout, direction, target_tokens=protected, top_k=5,
            eval_rel_steps=(0.04, 0.08), task_margins=targets,
        )
        assert audit.data["n_prompts"] == 2
        json.dumps(audit.to_dict(), allow_nan=False)
        assert "Fisher vector audit" in audit.summary()
        for row in audit.per_prompt:
            assert len(row["top_tokens"]) == 5
            assert np.isfinite(row["e_lin_base"]) and np.isfinite(row["e_lin_wrapped"])
            assert 0 < row["top10_share"] <= 1
            assert len(row["qbr_profile"]) == 2

        row = audit.per_prompt[0]
        goal = 0.5 * (0.05 * row["residual_norm"])**2 * row["q_wrapped"]
        result = quiet_wrap(auditor, heldout[0], direction, protect_tokens=protected, kl_target=goal)
        assert result["alpha"] > 0
        assert not result["capped"]
        assert abs(result["kl_actual"] / goal - 1) < 0.025
        assert np.linalg.norm(result["wrapped_vector"]) == pytest.approx(1, abs=1e-10)
        assert np.linalg.norm(result["edit_vector"]) == pytest.approx(result["alpha"], rel=1e-10)
        if protected is not None:
            assert result["kl_full"] == pytest.approx(result["kl_target"] + result["kl_off"], abs=1e-10)

    split = prefix_token_split(auditor, train, heldout, margin_fn=targets)
    assert split["centered_variance_defined"]
    assert split["max_vector_closure"] < 1e-5
    assert split["token_share"] + split["prefix_share"] + split["jensen_share"] == pytest.approx(1, abs=1e-6)


def test_softcapped_head_derivatives_with_bias():
    config, model = Gemma2Config, Gemma2ForCausalLM
    tiny = _tiny(config, model, {"head_dim": 8, "query_pre_attn_scalar": 8, "final_logit_softcapping": 30.0})
    biased = torch.nn.Linear(32, 64, bias=True)
    with torch.no_grad():
        biased.weight.copy_(tiny.get_output_embeddings().weight)
        biased.bias.copy_(torch.linspace(-90, 90, 64))
    tiny.set_output_embeddings(biased)
    adapter = HFSuffixAdapter(tiny, tokenizer=None, cut_layer=1)
    final = torch.linspace(-1, 1, 32)
    tangent = torch.linspace(1, -3, 32)
    cotangent = torch.linspace(1, -3, 64)

    def reference(hidden):
        return 30.0 * torch.tanh(biased(hidden) / 30.0)

    raw = biased(final).detach()
    anchor, jvp = torch.func.jvp(reference, (final,), (tangent,))
    _, vjp = torch.func.vjp(reference, final)
    assert bool(torch.any((raw - anchor).abs() > 5.0))
    torch.testing.assert_close(adapter.head_logits(final), anchor)
    torch.testing.assert_close(adapter.head_jvp(final, tangent), jvp, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(adapter.head_vjp(final, cotangent), vjp(cotangent)[0], rtol=1e-5, atol=1e-7)


def test_fisher_covariance_at_small_positive_target_mass():
    p = np.array([0.5, 0.5 - 1e-14, 1e-14])
    v = np.array([0.0, 0.0, 1e8])
    targets = (2,)
    # With one target there is no within-target contrast to remove.
    exact = (np.diag(p) - np.outer(p, p)) @ v
    np.testing.assert_allclose(apply_fisher_cov(p, v, targets), exact, rtol=1e-12)
    assert v @ exact == pytest.approx(curvature_terms(p, v, targets)["quadratic"], rel=1e-12)


def test_from_model_constructor():
    auditor = FisherAuditor.from_model(_tiny(Qwen2Config, Qwen2ForCausalLM, {}), tokenizer=None, cut_layer=1, device="cpu")
    assert isinstance(auditor.adapter, HFSuffixAdapter)
    assert auditor.adapter.cut_layer == 1
    state = auditor.prepare_prompt([1, 2, 4, 8])
    assert state.h_cut.shape == (32,)
