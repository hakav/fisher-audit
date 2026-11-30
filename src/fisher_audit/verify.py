"""Reproducible checks for adapter numerics and immutable prefix state."""

import hashlib

import numpy as np
import torch

from .operators import (
    apply_fisher_cov, cpu64, curvature_terms, kl_decompose, lanczos_solve,
    logit_jvp, make_fisher_matvec, target_indices, unit,
)


class VerificationError(FloatingPointError):
    """A strict numerical check failed. The complete results are in `report`."""

    def __init__(self, report):
        self.report = report
        failed = ", ".join(k for k, v in report["checks"].items() if not v["passed"])
        super().__init__(f"Adapter verification failed: {failed}.")


def _cache_hash(state):
    digest = hashlib.sha256()
    for pair in state.prefix_kv:
        if pair is None:
            continue
        for tensor in pair:
            if tensor is not None:
                whole = tensor.detach().cpu().contiguous().numpy()
                digest.update(memoryview(whole).cast("B"))
    return digest.hexdigest()


@torch.no_grad()
def _finite_logits(adapter, state, vector, radius):
    move = torch.as_tensor(vector * radius, dtype=torch.float32, device=state.h_cut.device)
    hidden = adapter.suffix_final_hidden(state, state.h_cut + move)
    clean = state.clean_final_hidden
    edited = adapter.head_logits(hidden)
    # The same head map in difference form avoids the subtraction of two
    # large, independently rounded logit vectors at this small radius.
    weight = adapter.lm_head.weight.detach()
    shift = cpu64(torch.nn.functional.linear(hidden - clean, weight))
    c = getattr(adapter, "final_logit_softcapping", None)
    if c is not None and c > 0:
        bias = adapter.lm_head.bias
        base = cpu64(torch.nn.functional.linear(clean, weight, bias))
        shift = c * (np.tanh((base + shift) / c) - np.tanh(base / c))
    return edited, cpu64(state.clean_logits) + shift


def _check(passed, error, threshold, rows):
    return {"passed": bool(passed), "max_error": float(error), "threshold": threshold, "per_prompt": rows}


def verify_adapter(auditor, sample_prompts, target_ids=None, strict=True):
    """Check full and target-protected Fisher forms on one or more sample prompts.

    When the protected set is unspecified, use the two most likely tokens of
    the first prompt. A strictly failing report raises `VerificationError`.
    """
    adapter = getattr(auditor, "adapter", auditor)
    prepare = getattr(auditor, "prepare_prompt", adapter.prepare_prompt)
    states = [p if hasattr(p, "h_cut") else prepare(p) for p in sample_prompts]
    if not states:
        raise ValueError("Verification needs at least one sample prompt.")
    if target_ids is None:
        target_ids = np.argsort(-states[0].clean_probs, kind="stable")[:2].tolist()
    ids = target_indices(target_ids, len(states[0].clean_probs))

    rng = np.random.default_rng(606)
    truth, zeros, hashes, pure, chain = [], [], [], [], []
    metrics = {form: {k: [] for k in ("symmetry", "psd", "orthogonality", "rayleigh", "closure", "quadratic_adjoint")}
               for form in ("full", "off")}
    for state in states:
        fingerprint = _cache_hash(state)
        p = state.clean_probs
        h = state.h_cut
        clean = state.clean_logits
        zero = adapter.suffix_logits(state, h + torch.zeros_like(h))
        truth.append(float(np.max(np.abs(cpu64(clean) - cpu64(state.native_logits)))))
        zero_kl = kl_decompose(p, zero, ids, clean_logits=clean)
        zeros.append(max(float(np.max(np.abs(cpu64(zero) - cpu64(clean)))), zero_kl["kl_full"], zero_kl["kl_off"]))
        first, second = [unit(x) for x in rng.normal(size=(2, h.numel()))]
        radius = 1e-3 * float(np.linalg.norm(cpu64(h)))
        if not radius:
            raise ValueError("The verification prompt has a zero cut residual.")
        dz = logit_jvp(adapter, state, first)
        finite_plus, stable_plus = _finite_logits(adapter, state, first, radius)
        finite_minus, stable_minus = _finite_logits(adapter, state, first, -radius)
        raw_plus, raw_minus, stable_plus, stable_minus = (
            kl_decompose(p, edited, ids, clean_logits=clean)
            for edited in (finite_plus, finite_minus, stable_plus, stable_minus)
        )
        full_64 = None
        replay64 = getattr(adapter, "suffix_logits_float64", None)
        for form, keep in (("full", None), ("off", ids)):
            op = make_fisher_matvec(adapter, state, keep)
            fa, fb = op(first), op(second)
            ab, ba = first @ fb, second @ fa
            # A normwise residual stays meaningful when the two bilinear
            # forms are nearly zero, as in the Experiment 4 check.
            scale = max(np.linalg.norm(fa), np.linalg.norm(fb), 1e-12)
            q = float(first @ fa)
            fit = lanczos_solve(op, first)
            stats = metrics[form]
            stats["symmetry"].append(float(abs(ab-ba) / scale))
            stats["psd"].append(float(min(q, second @ fb, fit["ritz_eigenvalues"].min())))
            stats["orthogonality"].append(fit["orthogonality_error"])
            exact = curvature_terms(p, dz, keep)["quadratic"]
            covariance_q = float((dz - dz[p.argmax()]) @ apply_fisher_cov(p, dz, keep))
            stats["closure"].append(float(abs(covariance_q-exact) / max(exact, 1e-12)))
            stats["quadratic_adjoint"].append(float(abs(q-covariance_q) / max(covariance_q, 1e-12)))
            name = "kl_" + form
            predicted = 0.5 * radius ** 2 * q
            # Averaging the two signs cancels the leading cubic term in KL
            # while testing the quadratic coefficient at the specified radius.
            plus, minus = stable_plus[name], stable_minus[name]
            raw = 0.5 * (raw_plus[name] + raw_minus[name])
            measured = 0.5 * (plus + minus)
            method = "symmetric stable head difference"
            if abs(predicted-measured) / max(measured, 1e-12) >= .01 and replay64 is not None:
                if full_64 is None:
                    # Optional adapter method returns (clean logits, edited logits)
                    # for the same FP32 weights and immutable frozen prefix.
                    try:
                        ref, value_plus = replay64(state, cpu64(h) + radius*first)
                        _, value_minus = replay64(state, cpu64(h) - radius*first)
                    except NotImplementedError:
                        replay64 = None
                    else:
                        ref = cpu64(ref)
                        probability = np.exp(ref-ref.max())
                        probability /= probability.sum()
                        full_64 = [kl_decompose(probability, edited, ids, clean_logits=ref)
                                   for edited in (value_plus, value_minus)]
                if full_64 is not None:
                    plus, minus = (m[name] for m in full_64)
                    measured = 0.5 * (plus + minus)
                    method = "symmetric float64 finite replay"
            stats["rayleigh"].append({
                "error": float(abs(predicted-measured) / max(measured, 1e-12)),
                "literal_float32_error": float(abs(predicted-raw) / max(raw, 1e-12)),
                "predicted_kl": float(predicted), "measured_kl": float(measured), "radius": radius,
                "positive_dose_kl": float(plus), "negative_dose_kl": float(minus),
                "positive_dose_relative_error": float(abs(predicted-plus) / max(plus, 1e-12)),
                "negative_dose_relative_error": float(abs(predicted-minus) / max(minus, 1e-12)),
                "reference": method,
            })
        null = np.zeros_like(p)
        if len(ids) >= 2:
            null[ids[0]], null[ids[1]] = p[ids[1]], -p[ids[0]]
        norm = np.linalg.norm(null)
        if norm:
            null /= norm
        pure.append(float(np.abs(apply_fisher_cov(p, null, ids)).max()))
        chain.append(max(abs(m["kl_full"] - m["kl_target"] - m["kl_off"])
                         for m in (zero_kl, raw_plus, raw_minus, stable_plus, stable_minus)))
        hashes.append(fingerprint == _cache_hash(state))

    checks = {
        "forward_parity": _check(max(truth) < 1e-4, max(truth), 1e-4, truth),
        "zero_dose": _check(max(zeros) == 0, max(zeros), 0.0, zeros),
        "pure_target_zero_damping": _check(max(pure) < 1e-12, max(pure), 1e-12, pure),
        "kl_chain_rule": _check(max(chain) < 1e-10, max(chain), 1e-10, chain),
        "immutable_prefix_cache": _check(all(hashes), int(not all(hashes)), 0, hashes),
    }
    for form, stats in metrics.items():
        for key, threshold in (("symmetry", 1e-4), ("orthogonality", 1e-10), ("closure", 1e-5)):
            values = stats[key]
            checks[f"{form}_{key}"] = _check(max(values) < threshold, max(values), threshold, values)
        minimum = min(stats["psd"])
        checks[f"{form}_psd"] = {"passed": minimum >= -1e-7, "min_rayleigh_or_ritz": minimum,
                                 "threshold": -1e-7, "per_prompt": stats["psd"]}
        rayleigh = max(v["error"] for v in stats["rayleigh"])
        checks[f"{form}_rayleigh_kl"] = _check(rayleigh < .01, rayleigh, .01, stats["rayleigh"])
    checks["pure_target_zero_damping"]["nontrivial_contrast"] = len(ids) >= 2
    adjoint = {form: {"max_error": max(stats["quadratic_adjoint"]), "per_prompt": stats["quadratic_adjoint"]}
               for form, stats in metrics.items()}
    report = {"passed": all(item["passed"] for item in checks.values()), "checks": checks,
              "quadratic_adjoint_relative_error": adjoint,
              "n_prompts": len(states), "target_ids": ids.tolist(), "cut_layer": adapter.cut_layer}
    if strict and not report["passed"]:
        raise VerificationError(report)
    return report
