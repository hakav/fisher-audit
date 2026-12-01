"""Public vector, steering, and prefix-versus-token diagnostics."""

from dataclasses import dataclass, field
from numbers import Integral
from collections.abc import Mapping

import numpy as np
import torch

from .adapter import HFSuffixAdapter, PromptState
from .operators import (
    calibrate_step_to_kl,
    curvature_terms,
    kl_decompose,
    lanczos_solve,
    logit_jvp,
    make_fisher_matvec,
)


_ENERGY_FLOOR = 1e-18


def _array(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _serializable(value):
    if isinstance(value, Mapping):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class VectorAuditReport:
    """Compact report, with wrapped directions retained separately for reuse."""

    data: dict
    wrapped_directions: tuple = field(repr=False)
    task_gradients: tuple = field(default=(), repr=False)

    @property
    def per_prompt(self):
        return self.data["per_prompt"]

    def to_dict(self):
        """Return JSON-native metrics and token previews."""
        return _serializable(self.data)

    def summary(self):
        """Return a short terminal summary."""
        total = len(self.per_prompt)
        name = "off-target" if self.data["target_ids"] else "full-vocabulary"
        lines = [f"Fisher vector audit on {total} prompt{'s' if total != 1 else ''}",
                 f"Cut {self.data['cut_layer']} · {name} Fisher · damping {self.data['eta']:g}"]
        if self.data["mean_top10_share"] is not None:
            lines.append(f"Mean top-10 curvature share {self.data['mean_top10_share']:.1%}")
        gradient_cosine = self.data["cosine_to_mean_task_gradient"]
        if gradient_cosine is not None:
            lines.append(f"Cosine with mean task gradient {gradient_cosine:+.3f}")
        for index, row in enumerate(self.per_prompt):
            preview = ", ".join(item["token_repr"] for item in row["top_tokens"][:3])
            ratio = row["q_wrapped_over_base"]
            detail = f" · wrapped/base curvature {ratio:.3f}" if ratio is not None else ""
            lines.append(f"Prompt {index + 1} · colliding tokens {preview}{detail}")
        return "\n".join(lines)


class FisherAuditor:
    """Use one frozen Hugging Face model and residual cut for related probes."""

    def __init__(self, adapter: HFSuffixAdapter):
        self.adapter = adapter

    @classmethod
    def from_model(cls, model, tokenizer, cut_layer, device=None, dtype=torch.float32):
        """Wrap a Hugging Face causal LM directly without creating HFSuffixAdapter manually."""
        return cls(HFSuffixAdapter(model, tokenizer, cut_layer=cut_layer, device=device, dtype=dtype))

    def prepare_prompt(self, prompt):
        """Accept a prepared state, token IDs, or a string to tokenize as given."""
        if isinstance(prompt, PromptState):
            return prompt
        if isinstance(prompt, Mapping):
            if "token_ids" in prompt:
                prompt = prompt["token_ids"]
            elif "prompt_ids" in prompt:
                prompt = prompt["prompt_ids"]
            elif "prompt" in prompt:
                prompt = prompt["prompt"]
            else:
                raise ValueError("A prompt record needs token_ids, prompt_ids, or prompt.")
        if isinstance(prompt, str):
            if self.adapter.tokenizer is None:
                raise ValueError("Text prompts require an adapter tokenizer or explicit input IDs.")
            prompt = self.adapter.tokenizer.encode(prompt, add_special_tokens=False)
        return self.adapter.prepare_prompt(prompt)

    def audit_vector(self, prompts, vector, **kwargs):
        return audit_vector(self, prompts, vector, **kwargs)

    def quiet_wrap(self, prompt_state, vector, **kwargs):
        return quiet_wrap(self, prompt_state, vector, **kwargs)

    def prefix_token_split(self, train_prompts, val_prompts, margin_fn):
        return prefix_token_split(self, train_prompts, val_prompts, margin_fn)


def _states(auditor, prompts):
    if isinstance(prompts, (PromptState, str, Mapping)):
        prompts = [prompts]
    elif isinstance(prompts, (torch.Tensor, np.ndarray)) and prompts.ndim == 1:
        prompts = [prompts]
    else:
        prompts = list(prompts)
        if prompts and all(isinstance(item, Integral) for item in prompts):
            prompts = [prompts]
    if not prompts:
        raise ValueError("Supply at least one prompt.")
    return [auditor.prepare_prompt(prompt) for prompt in prompts]


def _token_ids(adapter, tokens):
    if tokens is None:
        return None
    if isinstance(tokens, (str, Integral)):
        tokens = [tokens]
    result = []
    for token in tokens:
        if isinstance(token, str):
            if adapter.tokenizer is None:
                raise ValueError("Token strings require an adapter tokenizer.")
            ids = adapter.tokenizer.encode(token, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"{token!r} must encode as exactly one token.")
            token = ids[0]
        if not isinstance(token, Integral) or isinstance(token, bool) or not 0 <= token < adapter.vocab_size:
            raise ValueError("Supply valid integer vocabulary IDs or exact single-token strings.")
        if int(token) not in result:
            result.append(int(token))
    if not result:
        raise ValueError("Supply a nonempty protected token set or None.")
    return tuple(result)


def _unit(adapter, vector):
    base = _array(vector)
    if base.shape != (adapter.hidden_size,) or not np.isfinite(base).all():
        raise ValueError("The steering vector must be finite and have one entry per residual channel.")
    norm = float(np.linalg.norm(base))
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("The steering vector must have a positive finite norm.")
    return base / norm


def _wrap(adapter, state, vector, targets, eta, steps):
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("Relative Fisher damping eta must be finite and positive.")
    fit = lanczos_solve(make_fisher_matvec(adapter, state, target_ids=targets),
                        vector, steps=steps, etas=(float(eta),))
    return _array(fit["directions"][float(eta)]), fit


def _pair(value, vocab_size):
    if isinstance(value, (np.ndarray, torch.Tensor)):
        value = value.tolist()
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(item, Integral) and not isinstance(item, bool)
                       and 0 <= item < vocab_size for item in value)
            or value[0] == value[1]):
        raise ValueError("Each margin needs distinct valid positive and negative token IDs.")
    return tuple(int(item) for item in value)


def _looks_like_pair(value):
    if isinstance(value, (np.ndarray, torch.Tensor)):
        value = value.tolist()
    return isinstance(value, (tuple, list)) and len(value) == 2 and all(
        isinstance(v, Integral) for v in value
    )


def _margins(values, n, vocab_size, *, allow_callable=False):
    if values is None:
        if allow_callable:
            raise ValueError("Supply a fixed logit margin callable or token-ID pair.")
        return [None] * n
    if _looks_like_pair(values) or (allow_callable and callable(values)):
        values = [values] * n
    else:
        values = list(values)
    if len(values) != n:
        raise ValueError("Supply one readout for all prompts or one readout per validation prompt.")
    return [item if allow_callable and callable(item) else _pair(item, vocab_size) for item in values]


def _gradient(adapter, state, readout, h=None):
    """Apply the exact head and suffix VJPs for a fixed scalar objective."""
    if h is None:
        h = state.h_cut
        final = state.clean_final_hidden
    else:
        with torch.no_grad():
            final = adapter.suffix_final_hidden(state, h)
    with torch.enable_grad():
        if callable(readout):
            logits = adapter.head_logits(final).detach().requires_grad_(True)
            margin = readout(logits)
            if not isinstance(margin, torch.Tensor) or margin.numel() != 1:
                raise TypeError("margin_fn must return one differentiable torch scalar from the logits.")
            covector, = torch.autograd.grad(margin, logits)
        else:
            covector = torch.zeros(adapter.vocab_size, dtype=torch.float32, device=final.device)
            covector[readout[0]], covector[readout[1]] = 1.0, -1.0
        gradient = _array(adapter.suffix_vjp_final(state, h, adapter.head_vjp(final, covector)))
    if not np.isfinite(gradient).all():
        raise FloatingPointError("The exact margin derivative is nonfinite.")
    return gradient


def _decoded(adapter, token_id):
    if adapter.tokenizer is None:
        return f"[{token_id}]"
    return adapter.tokenizer.decode(
        [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False,
    )


def _share(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _ranked_tokens(adapter, p, base, wrapped, removed, order, targets, q_base, q_removed):
    target_set = set(targets or ())
    result = []
    for index in order:
        token = int(index)
        label = _decoded(adapter, token)
        result.append({
            "token_id": token, "token": label, "token_repr": repr(label), "probability": float(p[token]),
            "base_kl_share": _share(base[token], q_base), "removed_kl_share": _share(removed[token], q_removed),
            "post_fisher_retention": _share(wrapped[token], base[token]),
            "bucket": "target" if token in target_set else "nuisance",
        })
    return result


def _top(values, k):
    return np.argsort(-values, kind="stable")[:k]


def _entanglement(adapter, p, base_logits, wrapped_logits, cosine, targets, top_k):
    removed_logits = base_logits - cosine * wrapped_logits
    base, wrapped, removed = (curvature_terms(p, slope)
                              for slope in (base_logits, wrapped_logits, removed_logits))
    b, w, r = (piece["tokens"] for piece in (base, wrapped, removed))
    q, qr = base["quadratic"], removed["quadratic"]
    top = _top(b, max(top_k, 10))
    nonzero = b[b > 0] / q if q > 0 else np.empty(0)
    effective_support = float(np.exp(-(nonzero * np.log(nonzero)).sum())) if len(nonzero) else None
    record = {
        "top_tokens": _ranked_tokens(adapter, p, b, w, r, top[:top_k], targets, q, qr),
        "top_removed_tokens": _ranked_tokens(adapter, p, b, w, r, _top(r, top_k), targets, q, qr),
        "top10_share": _share(b[top[:10]].sum(), q),
        "effective_token_support": effective_support,
        "full_curvature": {"base": q, "wrapped": wrapped["quadratic"], "removed": qr},
    }
    if targets is None:
        return record, q, wrapped["quadratic"]
    off = [curvature_terms(p, slope, target_ids=targets) for slope in (base_logits, wrapped_logits, removed_logits)]
    b_off, w_off, r_off = (piece["tokens"] for piece in off)
    q_off, qw_off, qr_off = (piece["quadratic"] for piece in off)
    mask = np.ones(len(p), dtype=bool)
    mask[list(targets)] = False
    nuisance = np.flatnonzero(mask)
    order = nuisance[_top(b_off[nuisance], top_k)]
    record["off_target_curvature"] = {
        label: {"quadratic": piece["quadratic"], "format": piece["format"],
                "nuisance": float(piece["tokens"].sum())}
        for label, piece in zip(("base", "wrapped", "removed"), off, strict=True)
    }
    record["top_nuisance_tokens"] = _ranked_tokens(
        adapter, p, b_off, w_off, r_off, order, targets, q_off, qr_off,
    )
    return record, q_off, qw_off


@torch.no_grad()
def _finite_step(adapter, state, direction, alpha, quadratic, targets, pair=None):
    edit = torch.as_tensor(alpha * direction, dtype=state.h_cut.dtype, device=state.h_cut.device)
    h = state.h_cut + edit
    logits = _array(adapter.suffix_logits(state, h))
    kl = kl_decompose(state.clean_probs, logits, target_ids=targets, clean_logits=state.clean_logits)
    measured = kl["kl_off"] if targets is not None else kl["kl_full"]
    local_prediction = 0.5 * alpha * alpha * quadratic
    result = {**kl, "kl_actual": measured, "qbr": _share(measured, local_prediction),
              "predicted_local_kl": local_prediction, "argmax_id": int(np.argmax(logits))}
    if pair is not None:
        positive, negative = pair
        baseline = _array(state.clean_logits)
        initial = float(baseline[positive] - baseline[negative])
        margin = float(logits[positive] - logits[negative])
        result.update(baseline_margin=initial, margin=margin, margin_shift=margin - initial)
    return result


def audit_vector(
    auditor, prompts, vector, target_tokens=None, top_k=10, eta=0.3, steps=8,
    eval_rel_steps=(0.04, 0.08, 0.12, 0.18), task_margins=None,
):
    """Measure which tokens move, signed task gain, and finite-edit KL accuracy."""
    adapter = auditor.adapter
    states = _states(auditor, prompts)
    targets = _token_ids(adapter, target_tokens)
    base = _unit(adapter, vector)
    if not isinstance(top_k, Integral) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    rel_steps = tuple(float(step) for step in eval_rel_steps)
    if (len(set(rel_steps)) != len(rel_steps)
            or any(not np.isfinite(step) or step < 0 for step in rel_steps)):
        raise ValueError("Use distinct finite, nonnegative relative steps.")
    pairs = _margins(task_margins, len(states), adapter.vocab_size)
    rows, wrapped_all, gradients = [], [], []
    for i, (state, pair) in enumerate(zip(states, pairs, strict=True)):
        wrapped, fit = _wrap(adapter, state, base, targets, eta, steps)
        wrapped_all.append(wrapped)
        cosine = float(np.clip(base @ wrapped, -1.0, 1.0))
        token_report, q_base, q_wrapped = _entanglement(
            adapter, state.clean_probs, logit_jvp(adapter, state, base),
            logit_jvp(adapter, state, wrapped), cosine, targets, top_k,
        )
        residual_norm = float(np.linalg.norm(_array(state.h_cut)))
        card = {
            "prompt_index": i, **token_report, "cosine_to_base": cosine,
            "q_base": q_base, "q_wrapped": q_wrapped, "q_wrapped_over_base": _share(q_wrapped, q_base),
            "residual_norm": residual_norm, "lanczos_residual": fit["krylov_residual"][float(eta)],
            "solver": {"orthogonality_error": fit["orthogonality_error"], "effective_steps": fit["n_steps"],
                       "explicit_krylov_residual": fit["explicit_krylov_residual"][float(eta)],
                       "psd_safeguard": fit["psd_safeguard"]},
            "qbr_profile": {
                str(step): {
                    "base": _finite_step(adapter, state, base, step * residual_norm, q_base, targets, pair),
                    "wrapped": _finite_step(adapter, state, wrapped, step * residual_norm, q_wrapped, targets, pair),
                }
                for step in rel_steps
            },
        }
        if pair is not None:
            gradient = _gradient(adapter, state, pair)
            gradients.append(gradient)
            base_slope, quiet_slope = float(gradient @ base), float(gradient @ wrapped)
            card.update({
                "task_pair": pair, "task_margin_derivative_base": base_slope,
                "task_margin_derivative_wrapped": quiet_slope,
                "e_lin_base": base_slope / np.sqrt(max(q_base, _ENERGY_FLOOR)),
                "e_lin_wrapped": quiet_slope / np.sqrt(max(q_wrapped, _ENERGY_FLOOR)),
            })
        rows.append(card)
    mean_grad = np.mean(gradients, axis=0) if gradients else None
    cosine = _share(base @ mean_grad, np.linalg.norm(mean_grad)) if gradients else None
    shares = [item["top10_share"] for item in rows if item["top10_share"] is not None]
    return VectorAuditReport({
        "n_prompts": len(rows), "cut_layer": adapter.cut_layer, "vocab_size": adapter.vocab_size,
        "target_ids": targets, "eta": float(eta), "steps": steps, "top_k": int(top_k),
        "cosine_to_mean_task_gradient": cosine,
        "mean_top10_share": float(np.mean(shares)) if shares else None, "per_prompt": rows,
        "definitions": {
            "token_tables": "The top-token and effective-support statistics use full-vocabulary additive curvature. The nuisance table uses the within-nuisance part of the protected operator.",
            "removed_component": "Subtract the unit wrapped direction's Euclidean projection from the base unit direction.",
            "efficiency": "Signed positive-minus-negative margin derivative divided by square-root Fisher curvature.",
            "qbr": "Exact KL divided by the local quadratic prediction, using off-target KL when tokens are protected.",
        },
    }, tuple(wrapped_all), tuple(gradients))


def quiet_wrap(
    auditor, prompt_state, vector, protect_tokens=None, eta=0.3, steps=8,
    kl_target=None, rel_step=None, max_rel_step=0.45,
):
    """Choose a Fisher-quiet direction and optionally apply a finite steering dose."""
    if kl_target is not None and rel_step is not None:
        raise ValueError("Choose either an empirical KL target or a relative residual step.")
    if not np.isfinite(max_rel_step) or max_rel_step <= 0:
        raise ValueError("The relative step ceiling must be finite and positive.")
    if rel_step is not None and (not np.isfinite(rel_step) or rel_step < 0):
        raise ValueError("The relative residual step must be finite and nonnegative.")
    adapter = auditor.adapter
    state = auditor.prepare_prompt(prompt_state)
    targets = _token_ids(adapter, protect_tokens)
    base = _unit(adapter, vector)
    wrapped, fit = _wrap(adapter, state, base, targets, eta, steps)
    if kl_target is not None:
        result = calibrate_step_to_kl(
            adapter, state, wrapped, kl_target, target_ids=targets, max_rel_step=max_rel_step,
        )
    else:
        step = 0.0 if rel_step is None else min(float(rel_step), float(max_rel_step))
        alpha = step * float(np.linalg.norm(_array(state.h_cut)))
        q = curvature_terms(state.clean_probs, logit_jvp(adapter, state, wrapped),
                            target_ids=targets)["quadratic"]
        result = _finite_step(adapter, state, wrapped, alpha, q, targets)
        result.update(alpha=alpha, rel_step=step, capped=bool(rel_step is not None and rel_step > max_rel_step),
                      n_forwards=1)
    warnings = []
    if result["capped"]:
        warnings.append("The edit reached the residual-step ceiling.")
    if result["qbr"] is not None and result["qbr"] > 2.0:
        warnings.append("Measured KL exceeded twice the local quadratic prediction.")
    return {
        **result, "wrapped_vector": wrapped, "edit_vector": result["alpha"] * wrapped,
        "kl_off": result.get("kl_off"), "target_ids": targets, "warnings": warnings,
        "lanczos_residual": fit["krylov_residual"][float(eta)],
    }


def _covariance(parts, difference, *, center):
    reference = difference - difference.mean(axis=0) if center else difference
    total = float(np.square(reference).sum())
    if total <= 1e-20:
        return dict.fromkeys(parts), None, total
    shares = {
        key: float(np.sum((component - component.mean(axis=0) if center else component) * reference) / total)
        for key, component in parts.items()
    }
    total_share = sum(shares.values())
    if abs(total_share - 1.0) > 1e-6:
        raise FloatingPointError(f"Gradient covariance shares failed to close, with sum {total_share:.8g}.")
    return shares, total_share, total


def prefix_token_split(auditor, train_prompts, val_prompts, margin_fn):
    """Split gradient drift into final-token state, cached context, and Jensen terms.

    Pass one logit-to-scalar torch callable or positive/negative ID pair.
    A sequence of these supplies a separate frozen readout for each validation
    recipient. The same readout is carried across its training references.
    """
    adapter = auditor.adapter
    train, val = _states(auditor, train_prompts), _states(auditor, val_prompts)
    objectives = _margins(margin_fn, len(val), adapter.vocab_size, allow_callable=True)
    mean = np.mean([_array(state.h_cut) for state in train], axis=0, dtype=np.float64)
    references, token, prefix, jensen, total = {}, [], [], [], []
    for state, objective in zip(val, objectives, strict=True):
        key = ("callable", id(objective)) if callable(objective) else ("pair", objective)
        if key not in references:
            learned = np.mean([_gradient(adapter, item, objective) for item in train], axis=0)
            fixed = np.mean([_gradient(adapter, item, objective, mean) for item in train], axis=0)
            references[key] = learned, fixed
        learned, fixed = references[key]
        actual = _gradient(adapter, state, objective)
        reference = _gradient(adapter, state, objective, mean)
        token.append(actual - reference)
        prefix.append(reference - fixed)
        jensen.append(fixed - learned)
        total.append(actual - learned)

    difference = np.stack(total)
    parts = {key: np.stack(component) for key, component in zip(("token", "prefix", "jensen"),
                                                                (token, prefix, jensen), strict=True)}
    closure = float(np.max(np.linalg.norm(sum(parts.values()) - difference, axis=1)))
    if closure >= 1e-5:
        raise FloatingPointError(f"Prefix/token vector reconstruction error {closure:.8g} exceeds 1e-5.")
    centered, share_sum, total_centered = _covariance(parts, difference, center=True)
    energy, energy_share_sum, total_energy = _covariance(parts, difference, center=False)
    return {
        "n_train": len(train), "n_validation": len(val), "n_distinct_readouts": len(references),
        "token_share": centered["token"], "prefix_share": centered["prefix"], "jensen_share": centered["jensen"],
        "centered_variance_defined": share_sum is not None, "covariance_share_sum": share_sum,
        "max_vector_closure": closure, "centered_gradient_variance": total_centered / len(val),
        "uncentered_gradient_energy": total_energy / len(val),
        "uncentered_energy_shares": energy, "uncentered_energy_share_sum": energy_share_sum,
        "per_prompt_component_norms": {
            **{key: np.linalg.norm(value, axis=1).tolist() for key, value in parts.items()},
            "total": np.linalg.norm(difference, axis=1).tolist(),
        },
        "definitions": {
            "training_reference": "Average gradients over the original training anchors and over the same training prefixes with the mean training anchor. Validation readout covectors are frozen across these references.",
            "covariance_share": "Centered covariance with the total gradient deviation divided by its centered variance. Individual shares may be negative.",
            "jensen": "The difference between the two training gradient means. It is constant across recipients that share a frozen readout.",
        },
    }
