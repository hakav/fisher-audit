"""Matrix-free pullback Fisher operations and CPU float64 metrics."""

from collections.abc import Callable

import numpy as np
import torch


def cpu64(value):
    """Make a CPU float64 array, transferring before casting on Metal."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().to(torch.float64).numpy()
    return np.asarray(value, dtype=np.float64)


def unit(value):
    v = cpu64(value)
    size = np.linalg.norm(v)
    if v.ndim != 1 or not np.isfinite(size) or size <= 1e-15:
        raise ValueError("Expected a finite nonzero vector.")
    return v / size


def target_indices(ids, width):
    if ids is None:
        return None
    ids = tuple(ids)
    if (not ids or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= width for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Target IDs must be distinct vocabulary indices.")
    return np.asarray(ids, dtype=np.intp)


def _probability(value):
    p = cpu64(value)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Expected one finite non-negative vocabulary probability vector.")
    total = p.sum()
    if not np.isclose(total, 1, atol=1e-6, rtol=0):
        raise ValueError("Clean probabilities must sum to one.")
    return p / total


def _partition(z):
    if not len(z):
        return -np.inf
    peak = z.max()
    return peak + np.log(np.exp(z - peak).sum())


def _kl(p, z):
    # Evaluate on the support of p, then account for edited mass outside it.
    keep = p > 0
    p_support, z_support = p[keep], z[keep]
    shift = (z_support - z_support.max()) - np.log(p_support)
    centered = shift - p_support @ shift
    roundoff = 32 * np.finfo(np.float64).eps * max(1.0, np.abs(shift).max())
    if np.abs(centered).max() <= roundoff:
        ans = 0.0
    elif centered.max() < 30:
        ans = np.log1p(p_support @ (np.expm1(centered) - centered))
    else:
        ans = _partition(np.log(p_support) + centered)
    if not keep.all():
        ans += np.logaddexp(0.0, _partition(z[~keep]) - _partition(z_support))
    return max(0.0, float(ans))


def kl_decompose(p_clean, logits_edited, target_ids=None, *, clean_logits=None):
    """Measure KL in nats and optionally separate within-target, format and nuisance KL.

    `clean_logits` is optional and identifies exactly an unchanged model output.
    All probabilities and sums are processed in CPU float64.
    """
    p = _probability(p_clean)
    z = cpu64(logits_edited)
    if z.shape != p.shape or not np.isfinite(z).all():
        raise ValueError("Edited logits must be finite and match the clean vocabulary.")
    unchanged = clean_logits is not None and np.array_equal(cpu64(clean_logits), z)
    full = 0.0 if unchanged else _kl(p, z)
    ids = target_indices(target_ids, len(p))
    result = {"kl_full": full}
    if ids is None:
        return result
    other = np.ones(len(p), dtype=bool)
    other[ids] = False
    mass_t, mass_n = p[ids].sum(), p[other].sum()
    if not other.any():
        return {**result, "kl_target": full, "kl_format": 0.0, "kl_nuis": 0.0, "kl_off": 0.0,
                "p_target_clean": 1.0, "p_target_edited": 1.0}
    groups = np.array([_partition(z[ids]), _partition(z[other])])
    edited_t = float(np.exp(groups[0] - np.logaddexp(*groups)))
    if unchanged:
        target = fmt = nuis = 0.0
        edited_t = float(mass_t)
    else:
        target = mass_t * _kl(p[ids] / mass_t, z[ids]) if mass_t else 0.0
        nuis = mass_n * _kl(p[other] / mass_n, z[other]) if mass_n else 0.0
        fmt = _kl(np.array([mass_t, mass_n]), groups)
    return {**result, "kl_target": float(target), "kl_format": float(fmt), "kl_nuis": float(nuis),
            "kl_off": float(fmt + nuis), "p_target_clean": float(mass_t), "p_target_edited": edited_t}


def apply_fisher_cov(p, u_z, target_ids=None):
    """Apply the categorical Fisher covariance in CPU float64."""
    p = _probability(p)
    u = cpu64(u_z)
    if u.shape != p.shape or not np.isfinite(u).all():
        raise ValueError("Logit tangents must be finite and match the vocabulary.")
    shift = u - u[p.argmax()]
    ids = target_indices(target_ids, len(p))
    if ids is None:
        return p * (shift - p @ shift)
    mass = p[ids].sum()
    if mass <= 1e-12:
        # Center on the full distribution when the target is very rare.
        # Dividing the probabilities by their mass first keeps the exact
        # within-target correction finite even for tiny nonzero masses.
        mean = p @ shift
        result = p * (shift - mean)
        if mass:
            target_mean = (p[ids] / mass) @ shift[ids]
            result[ids] = p[ids] * (target_mean - mean)
        return result
    # Compute μ_N−μ_T weighted by nuisance mass directly. This avoids
    # cancellation in μ_T−μ when nearly all mass is on the targets.
    relative = shift - shift[ids[0]]
    center = relative - ((p[ids] / mass) @ relative[ids])
    nuis = p * center
    nuis[ids] = 0.0
    imbalance = nuis.sum()
    result = p * (center - imbalance)
    result[ids] = -p[ids] * imbalance
    return result


def _features(p, slopes, ids):
    """Return weighted tangent rows whose Gram is the exact covariance."""
    if ids is None:
        centered = slopes - (slopes @ p)[:, None]
        return centered * np.sqrt(p), np.zeros(len(slopes), dtype=np.float64)
    nuisance = p.copy()
    nuisance[ids] = 0.0
    mass_n, mass_t = nuisance.sum(), p[ids].sum()
    mean_n = slopes @ (nuisance / mass_n) if mass_n else np.zeros(len(slopes))
    mean_t = slopes[:, ids] @ (p[ids] / mass_t) if mass_t else np.zeros(len(slopes))
    features = (slopes - mean_n[:, None]) * np.sqrt(nuisance)
    fmt = np.sqrt(mass_t * mass_n) * (mean_t - mean_n)
    return features, fmt


def curvature_terms(p, dz, target_ids=None):
    """Per-token quadratic coefficients and the target/nuisance format term."""
    p = _probability(p)
    dz = cpu64(dz)
    if dz.shape != p.shape or not np.isfinite(dz).all():
        raise ValueError("Logit tangents must be finite and match the vocabulary.")
    ids = target_indices(target_ids, len(p))
    rows, fmt = _features(p, (dz - dz[p.argmax()])[None], ids)
    token = np.square(rows[0])
    fmt2 = float(fmt[0] ** 2)
    return {"format": fmt2, "tokens": token, "quadratic": float(token.sum() + fmt2)}


def logit_jvp(adapter, state, v):
    tangent = adapter.suffix_jvp_final(state, state.h_cut, v)
    return cpu64(adapter.head_jvp(state.clean_final_hidden, tangent))


def _project(projector, vector):
    if projector is None:
        return cpu64(vector)
    vector = cpu64(vector)
    result = cpu64(projector(vector)) if isinstance(projector, Callable) else cpu64(projector) @ vector
    if result.shape != vector.shape:
        raise ValueError("The projection must map the residual space to itself.")
    return result


def fisher_vp(adapter, state, v, target_ids=None, projector=None):
    """Apply P F P with one exact suffix JVP and one suffix VJP."""
    vector = _project(projector, v)
    dz = logit_jvp(adapter, state, vector)
    covariance = apply_fisher_cov(state.clean_probs, dz, target_ids)
    g_final = adapter.head_vjp(state.clean_final_hidden, covariance)
    pullback = adapter.suffix_vjp_final(state, state.h_cut, g_final)
    return _project(projector, pullback)


def make_fisher_matvec(adapter, state, target_ids=None, projector=None):
    """Bind a Fisher matvec and its independent reduced Gram for PSD checks."""
    def matvec(v):
        return fisher_vp(adapter, state, v, target_ids, projector)

    def gram(basis):
        slopes = np.stack([logit_jvp(adapter, state, _project(projector, row)) for row in basis.T])
        p = _probability(state.clean_probs)
        ids = target_indices(target_ids, len(p))
        features, fmt = _features(p, slopes - slopes[:, p.argmax(), None], ids)
        return features @ features.T + np.outer(fmt, fmt)

    matvec.ritz_gram = gram
    return matvec


def _tridiagonalize(gram):
    t = gram.copy()
    rotation = np.eye(len(t))
    for j in range(len(t) - 2):
        x = t[j+1:, j].copy()
        if not np.any(x[1:]):
            continue
        x[0] += np.copysign(np.linalg.norm(x), x[0])
        x /= np.linalg.norm(x)
        reflection = np.eye(len(t))
        reflection[j+1:, j+1:] -= 2 * np.outer(x, x)
        t = reflection @ t @ reflection
        rotation = rotation @ reflection
    off = (np.diag(t, 1) + np.diag(t, -1)) / 2
    return np.diag(np.diag(t)) + np.diag(off, 1) + np.diag(off, -1), rotation


def lanczos_solve(matvec, v, steps=8, etas=(0.1, 0.3)):
    """Find normalized damped directions in one fully reorthogonalized Krylov space."""
    base = unit(v)
    etas = tuple(float(eta) for eta in etas)
    if steps < 1 or not etas or not all(np.isfinite(eta) and eta > 0 for eta in etas):
        raise ValueError("Expected a positive step count and positive damping values.")
    vectors, images, diagonal, betas = [], [], [], []
    q = base
    for _ in range(min(steps, len(base))):
        vectors.append(q)
        y = cpu64(matvec(q))
        if y.shape != q.shape or not np.isfinite(y).all():
            raise FloatingPointError("The Fisher matvec returned invalid values.")
        images.append(y)
        diagonal.append(float(q @ y))
        r = y - diagonal[-1] * q
        if len(vectors) > 1:
            r -= betas[-1] * vectors[-2]
        basis = np.column_stack(vectors)
        for _ in range(2):
            r -= basis @ (basis.T @ r)
        beta = float(np.linalg.norm(r))
        betas.append(beta)
        if beta < 1e-12:
            break
        q = r / beta
    t = np.diag(diagonal) + np.diag(betas[:-1], 1) + np.diag(betas[:-1], -1)
    products = np.column_stack(images)
    raw = np.linalg.eigvalsh(t)
    if raw[0] <= -1e-5:
        raise FloatingPointError(f"Indefinite Fisher projection, minimum Ritz value {raw[0]:.6g}.")
    safeguard = None
    if raw[0] < 0:
        if hasattr(matvec, "ritz_gram"):
            gram = cpu64(matvec.ritz_gram(basis))
            method = "independent weighted JVP Gram"
            drift = np.linalg.norm(gram - t) / max(np.linalg.norm(gram), 1e-300)
            if not np.isfinite(drift) or drift >= 1e-4:
                raise FloatingPointError(f"Fisher Gram reconstruction disagrees with the recurrence ({drift:.6g}).")
        else:
            eigenvalues, vectors_small = np.linalg.eigh((basis.T @ products + products.T @ basis) / 2)
            if eigenvalues[0] <= -1e-5:
                raise FloatingPointError("The directly projected Fisher is indefinite.")
            gram = (vectors_small * np.maximum(eigenvalues, 0.0)) @ vectors_small.T
            method = "symmetric PSD projection of recorded matvecs"
            drift = np.linalg.norm(gram-t) / max(np.linalg.norm(gram), 1e-300)
        t, rotation = _tridiagonalize(gram)
        basis, products = basis @ rotation, products @ rotation
        safeguard = {"method": method, "initial_min_ritz": float(raw[0]), "relative_projection_drift": float(drift)}
    residual_basis = products - basis @ t
    terminal = float(np.linalg.norm(residual_basis[:, -1])) if safeguard else betas[-1]
    eig = np.linalg.eigvalsh(t)
    ortho = float(np.linalg.norm(basis.T @ basis - np.eye(len(t)), ord="fro"))
    if eig[0] < -1e-7 or ortho >= 1e-10:
        raise FloatingPointError("The reduced Fisher failed PSD or orthogonality verification.")
    largest = float(eig[-1])
    rhs = np.zeros(len(t))
    rhs[0] = 1.0
    directions, q_form, residual, explicit = {}, {}, {}, {}
    for eta in etas:
        if largest <= 0:
            directions[eta], q_form[eta], residual[eta], explicit[eta] = base.copy(), 0.0, 0.0, 0.0
            continue
        coeff = np.linalg.solve(t + np.eye(len(t)) * eta * largest, rhs)
        directions[eta] = unit(basis @ coeff)
        q_form[eta] = max(0.0, float(coeff @ t @ coeff / (coeff @ coeff)))
        residual[eta] = abs(terminal * float(coeff[-1]))
        explicit[eta] = float(np.linalg.norm(residual_basis @ coeff))
    return {"directions": directions, "q_base": max(0.0, float(t[0, 0])),
            "q_wrapped": q_form, "ritz_q": q_form, "ritz_eigenvalues": eig,
            "lam_max": largest, "krylov_residual": residual, "explicit_krylov_residual": explicit,
            "orthogonality_error": ortho, "n_steps": len(t), "beta_terminal": terminal,
            "tridiagonal": t, "basis": basis, "psd_safeguard": safeguard}


def _edit(adapter, state, direction, alpha):
    edit = torch.as_tensor(np.asarray(direction * alpha).copy(), device=state.h_cut.device, dtype=torch.float32)
    return adapter.suffix_logits(state, state.h_cut + edit)


def calibrate_step_to_kl(adapter, state, u, kl_target, target_ids=None, max_rel_step=0.45, tol=0.025,
                         *, q_loc=None):
    """Search one nonnegative dose using a bracket and square-root KL interpolation."""
    direction = cpu64(u)
    if direction.shape != tuple(state.h_cut.shape) or not np.isclose(np.linalg.norm(direction), 1, atol=1e-6, rtol=0):
        raise ValueError("Calibrate a unit vector at the prompt's residual width.")
    if not np.isfinite(kl_target) or kl_target < 0 or max_rel_step <= 0 or not 0 < tol < 1:
        raise ValueError("Expected a nonnegative target, a positive step cap and 0 < tol < 1.")
    size = float(np.linalg.norm(cpu64(state.h_cut)))
    if not size or not np.isfinite(max_rel_step):
        raise ValueError("The cut residual and the step cap must have finite positive norms.")
    cost = "kl_off" if target_ids is not None else "kl_full"
    base_kl = kl_decompose(state.clean_probs, state.clean_logits, target_ids, clean_logits=state.clean_logits)
    if kl_target == 0:
        return {"alpha": 0.0, "rel_step": 0.0, "kl_actual": 0.0, "capped": False,
                "n_forwards": 0, "qbr": None, **base_kl}
    if q_loc is None:
        q_loc = curvature_terms(state.clean_probs, logit_jvp(adapter, state, direction), target_ids)["quadratic"]
    if not np.isfinite(q_loc) or q_loc < 0:
        raise ValueError("The local quadratic must be finite and nonnegative.")
    cap = max_rel_step * size
    evaluations = 0

    def observe(alpha):
        nonlocal evaluations
        output = _edit(adapter, state, direction, alpha)
        stats = kl_decompose(state.clean_probs, output, target_ids, clean_logits=state.clean_logits)
        evaluations += 1
        return alpha, stats[cost], stats

    def relative(point):
        return abs(point[1] / kl_target - 1)

    lower = (0.0, 0.0, base_kl)
    point = observe(min(cap, np.sqrt(2 * kl_target / max(q_loc, 1e-12))))
    while point[1] < kl_target and relative(point) >= tol and point[0] < cap:
        lower = point
        point = observe(min(cap, point[0] * 2))
    if relative(point) >= tol and point[1] < kl_target and point[0] == cap:
        # Probe the interior if a capped endpoint under-shoots. Finite KL
        # along a nonlinear suffix can have an interior crossing.
        lower = (0.0, 0.0, base_kl)
        for frac in (0.125, 0.25, 0.5, 0.75):
            trial = observe(cap * frac)
            if trial[1] >= kl_target or relative(trial) < tol:
                point = trial
                break
            lower = trial
    if relative(point) >= tol and point[1] >= kl_target:
        upper = best = point
        for _ in range(36):
            lo, hi = np.sqrt(lower[1]), np.sqrt(upper[1])
            f = np.clip((np.sqrt(kl_target) - lo) / (hi - lo), .10, .90)
            trial = observe(lower[0] + f * (upper[0] - lower[0]))
            if relative(trial) < relative(best):
                best = trial
            if relative(best) < tol:
                break
            if trial[1] < kl_target:
                lower = trial
            else:
                upper = trial
        point = best
    alpha, actual, info = point
    capped = alpha >= cap
    if not capped and relative(point) >= tol:
        raise FloatingPointError("Could not match the requested KL within tolerance.")
    quadratic = 0.5 * (alpha ** 2) * q_loc
    return {"alpha": float(alpha), "rel_step": float(alpha / size), "kl_actual": float(actual),
            "capped": bool(capped), "n_forwards": evaluations, "qbr": float(actual / quadratic) if quadratic else None,
            "q_loc": float(q_loc), **info}
