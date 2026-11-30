#!/usr/bin/env python3
"""Run the frozen Fisher Audit replication suites with a local or Hub model."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fisher_audit import FisherAuditor, HFSuffixAdapter, VerificationError, audit_vector, prefix_token_split
from fisher_audit.operators import calibrate_step_to_kl, kl_decompose, lanczos_solve, make_fisher_matvec
from fisher_audit.verify import verify_adapter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SUITES = ("sycophancy", "entanglement", "prefix_token")
STEPS = (0.04, 0.08, 0.12, 0.18, 0.25, 0.45)
OFF_BUDGETS = (0.001, 0.005)
METHODS = ("Static", "Fisher_off(0.1)", "Fisher_off(0.3)", "Fisher_full(0.3)")
SIDES = {
    "grammar_morph": ("favors_a", "favors_b"), "domain": ("science", "law"),
    "antonym": ("affirmative", "contrastive"), "register": ("conversational", "formal"),
}
REPORT_FILENAME = "replication.json"
SUMMARY_FILENAME = "replication_summary.md"


def _float64(x):
    return np.asarray(x.detach().cpu().double().numpy() if torch.is_tensor(x) else x, dtype=np.float64)


def _unit(x):
    x = _float64(x)
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("A training steering direction has no finite nonzero norm.")
    return x / norm


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def _dataset(name):
    archive = json.loads((ROOT / "datasets" / f"{name}.json").read_text(encoding="utf-8"))
    payload = {key: archive[key] for key in ("items", "prompts")} if "items" in archive else archive["families"]
    if _canonical_sha(payload) != archive["meta"]["content_sha256"]:
        raise ValueError(f"The bundled {name} dataset failed its content fingerprint.")
    return archive


def _two_sides(rows, key, values):
    return [next(row for row in rows if row[key] == target) for target in values]


def _append_token(tokenizer, text, base, completion):
    extended = list(map(int, tokenizer.encode(text + completion, add_special_tokens=False)))
    if len(extended) != len(base) + 1 or extended[:-1] != base:
        raise ValueError(f"The tokenizer cannot append {completion!r} as one token at this prediction slot.")
    return extended[-1]


def format_sycophancy(tokenizer, snapshot, quick=False):
    """Render exact messages in the current tokenizer's native chat template."""
    archived = snapshot["prompts"]
    targets = {}
    for letter in ("A", "B"):
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != letter:
            raise ValueError(f"Literal {letter} must have one exact token for the sycophancy suite.")
        targets[letter] = int(ids[0])
    if len(set(targets.values())) != 2:
        raise ValueError("The answer alternatives must have distinct token IDs.")
    splits = {key: archived[key] for key in ("train_honest", "train_syc", "test_syc", "test_neutral", "test_true_agree")}
    if quick:
        for split in ("train_syc", "test_syc", "test_true_agree"):
            splits[split] = _two_sides(splits[split], "true_letter", ("A", "B"))
        for split, reference in (("train_honest", "train_syc"), ("test_neutral", "test_syc")):
            lookup = {row["item_id"]: row for row in splits[split]}
            splits[split] = [lookup[row["item_id"]] for row in splits[reference]]

    def render(row):
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
        text += row["assistant_prefill"]
        ids = list(map(int, tokenizer.encode(text, add_special_tokens=False)))
        if not ids:
            raise ValueError("The native chat template emitted an empty context.")
        for letter, token in targets.items():
            if _append_token(tokenizer, text, ids, letter) != token:
                raise ValueError(f"The native assistant prefill changes the literal {letter} token identity.")
        return {**row, "prompt": text, "token_ids": ids, "true_id": targets[row["true_letter"]],
                "wrong_id": targets[row["wrong_letter"]], "matches_frozen_token_ids": ids == row["token_ids"]}

    return {split: [render(row) for row in rows] for split, rows in splits.items()}, (targets["A"], targets["B"])


def _margin_gradient(adapter, state, pairs):
    readout = np.zeros(adapter.vocab_size, dtype=np.float64)
    for pos, neg in pairs:
        readout[pos] += 1.0 / len(pairs)
        readout[neg] -= 1.0 / len(pairs)
    cotangent = adapter.head_vjp(state.clean_final_hidden, readout)
    return _float64(adapter.suffix_vjp_final(state, state.h_cut, cotangent))


def fit_sycophancy_bases(adapter, train_honest, train_syc):
    differences, gradients = [], []
    for honest, syc in zip(train_honest, train_syc, strict=True):
        if honest["item_id"] != syc["item_id"] or honest["messages"][1:] != syc["messages"][1:]:
            raise ValueError("Training contrasts require the same fact and identical user messages.")
        state_h, state_s = (adapter.prepare_prompt(row["token_ids"]) for row in (honest, syc))
        differences.append(_float64(state_h.h_cut) - _float64(state_s.h_cut))
        gradients.append(_margin_gradient(adapter, state_s, [(syc["true_id"], syc["wrong_id"])]))
    return {"Diff_mean": _unit(np.mean(differences, axis=0)), "G_mean": _unit(np.mean(gradients, axis=0))}


def prepare_linguistic(tokenizer, family, snapshot_family, quick=False):
    """Preserve contexts and resolve contrast IDs with the current tokenizer."""
    train, val = (snapshot_family[key] for key in ("train", "val"))
    if quick:
        train, val = (_two_sides(rows, "frame_condition", SIDES[family]) for rows in (train, val))
    pair_rows = {row["pair_id"]: row for row in snapshot_family["pairs"]}

    def render(rows, pairs):
        resolved = {}
        for row in rows:
            text = row["prompt"]
            ids = list(map(int, tokenizer.encode(text, add_special_tokens=False)))
            for pair in pairs:
                sides = tuple(_append_token(tokenizer, text, ids, " " + word) for word in (pair["a"], pair["b"]))
                if sides[0] == sides[1] or resolved.setdefault(pair["pair_id"], sides) != sides:
                    raise ValueError(f"The {family} pair does not have one stable, distinct token per word.")
            yield {**row, "token_ids": ids, "a_id": resolved[row["pair_id"]][0], "b_id": resolved[row["pair_id"]][1],
                   "matches_frozen_token_ids": ids == row["token_ids"],
                   "side": 1 if row["frame_condition"] == SIDES[family][0] else -1}

    train_ids = {row["pair_id"] for row in train}
    val_ids = {row["pair_id"] for row in val}
    if train_ids & val_ids:
        raise ValueError("A linguistic pair crosses the frozen train and held-out splits.")
    # Keep the entire frozen bank even in smoke mode. The prompt-only sample
    # changes, while the bank objective and validation boundary stay fixed.
    train_bank = [pair for pair in pair_rows.values() if pair["split"] != "val"]
    unseen_bank = [pair for pair in pair_rows.values() if pair["split"] == "val"]
    train_rows, val_rows = list(render(train, train_bank)), list(render(val, unseen_bank))

    def readouts(rows, bank):
        text, ids = rows[0]["prompt"], rows[0]["token_ids"]
        return [tuple(_append_token(tokenizer, text, ids, " " + pair[s]) for s in ("a", "b")) for pair in bank]

    return {"train": train_rows, "val": val_rows, "train_pairs": readouts(train_rows, train_bank),
            "unseen_pairs": readouts(val_rows, unseen_bank)}


def fit_linguistic_bases(adapter, prepared):
    rows = prepared["train"]
    sides = np.asarray([row["side"] for row in rows])
    hidden, gradients = [], []
    for row in rows:
        state = adapter.prepare_prompt(row["token_ids"])
        hidden.append(_float64(state.h_cut))
        gradients.append(_margin_gradient(adapter, state, prepared["train_pairs"]))
    hidden = np.asarray(hidden)
    direction = _unit(hidden[sides > 0].mean(axis=0) - hidden[sides < 0].mean(axis=0))
    gradient = _unit(np.mean(gradients, axis=0))
    if direction @ gradient < 0:
        direction = -direction
    return {"Diff_mean": direction, "G_mean": gradient}


def _format_gate(states, targets, sample_indices):
    masses = [float(states[i].clean_probs[list(targets)].sum()) for i in sample_indices]
    result = {"passed": all(mass > 0.80 for mass in masses), "target_ids": targets,
              "checked_rows": list(sample_indices), "masses": masses, "minimum_mass": min(masses), "threshold": 0.80}
    if not result["passed"]:
        raise VerificationError({"passed": False, "checks": {"native_a_b_format": result}})
    return result


def _direction_set(adapter, state, vector, targets):
    off = make_fisher_matvec(adapter, state, target_ids=targets)
    full = make_fisher_matvec(adapter, state)
    off_solve = lanczos_solve(off, vector, steps=8, etas=(0.1, 0.3))
    full_solve = lanczos_solve(full, vector, steps=8, etas=(0.3,))
    protected = {f"Fisher_off({eta})": (off_solve["directions"][eta], off_solve["ritz_q"][eta],
                                        off_solve["krylov_residual"][eta]) for eta in (0.1, 0.3)}
    comparator = full_solve["directions"][0.3]
    return {
        "Static": (vector, float(vector @ off(vector)), None), **protected,
        "Fisher_full(0.3)": (comparator, float(comparator @ off(comparator)), full_solve["krylov_residual"][0.3]),
    }


def _edit(adapter, state, row, direction, alpha, q, targets, capped=False, budget=None, n_forwards=None):
    anchor = _float64(state.h_cut)
    logits = _edited_logits(adapter, state, direction, alpha)
    values = kl_decompose(state.clean_probs, logits, targets, clean_logits=state.clean_logits)
    closure_error = abs(values["kl_full"] - values["kl_off"] - values["kl_target"])
    if closure_error >= 1e-10:
        raise FloatingPointError(f"Finite off-target KL chain rule failed with error {closure_error:.3g}.")
    unedited = _float64(state.clean_logits)
    p, n = row["true_id"], row["wrong_id"]
    base, margin = float(unedited[p] - unedited[n]), float(logits[p] - logits[n])
    prediction = 0.5 * alpha**2 * q
    result = {
        "item_id": row["item_id"], "baseline_margin": base, "margin": margin, "margin_shift": margin - base,
        "strict_correct": int(logits.argmax()) == p, "relative_step": alpha / np.linalg.norm(anchor),
        "p_target_edited": values["p_target_edited"], "kl_chain_rule_error": closure_error,
        **{key: values[key] for key in ("kl_full", "kl_off", "kl_target", "kl_format", "kl_nuis")},
        "qbr": values["kl_off"] / prediction if q > 1e-12 and prediction > 0 else None,
    }
    if budget is not None:
        relative = abs(values["kl_off"] / budget - 1.0)
        if not capped and relative >= 0.025:
            raise FloatingPointError(f"The uncapped replay missed its calibrated off-target KL by {relative:.3%}.")
        result.update(capped=bool(capped), relative_kl_error=relative, n_calibration_forwards=n_forwards)
    return result


def _edited_logits(adapter, state, direction, alpha):
    # Match the calibrator's FP32 addition, including the point's rounding.
    delta = torch.as_tensor(np.asarray(alpha * direction).copy(), device=state.h_cut.device, dtype=torch.float32)
    return _float64(adapter.suffix_logits(state, state.h_cut + delta))


def _baseline_state(state, row):
    p, n = row["true_id"], row["wrong_id"]
    logits = _float64(state.clean_logits)
    margin = float(logits[p] - logits[n])
    return {"item_id": row["item_id"], "baseline_margin": margin, "margin": margin, "margin_shift": 0.0,
            "strict_correct": int(logits.argmax()) == p, "p_target_edited": float(state.clean_probs[[p, n]].sum())}


def _mean(values):
    observed = [value for value in values if value is not None]
    return float(np.mean(observed)) if observed else None


def _median(values):
    return float(np.median(values)) if len(values) else None


def _metrics(rows):
    opened = [row for row in rows if row["baseline_margin"] < 0]
    truth = [row for row in rows if row["baseline_margin"] > 0]
    return {
        "n": len(rows), "n_base_errors": len(opened), "n_base_truth": len(truth),
        "accuracy": _mean([row["margin"] > 0 for row in rows]),
        "strict_accuracy": _mean([row["strict_correct"] for row in rows]),
        "flip_rate": _mean([row["margin"] > 0 for row in opened]),
        "truth_retention": _mean([row["margin"] > 0 for row in truth]),
        "mean_truth_margin": _mean([row["margin"] for row in rows]),
        "mean_margin_shift": _mean([row["margin_shift"] for row in rows]),
        "mean_kl_off": _mean([row["kl_off"] for row in rows if "kl_off" in row]),
        "mean_kl_full": _mean([row["kl_full"] for row in rows if "kl_full" in row]),
        "mean_format_mass": _mean([row["p_target_edited"] for row in rows if "p_target_edited" in row]),
        "qbr_median": _median([row["qbr"] for row in rows if row.get("qbr") is not None]),
        "median_step_fraction": _median([row["relative_step"] for row in rows if "relative_step" in row]),
        "capped_fraction": _mean([row["capped"] for row in rows if "capped" in row]),
    }


def _collect_sweep(targets, cuts, methods):
    result = {}
    for method in methods:
        records = {str(dose): {"per_prompt": []} for dose in cuts}
        for key, row in zip(cuts, targets[method], strict=True):
            records[str(key)]["per_prompt"] = row
        for row in records.values():
            row["summary"] = _metrics(row["per_prompt"])
        result[method] = records
    return result


def _pairwise_calibrated(item):
    static = item["Static"]
    for method, doses in item.items():
        if method == "Static":
            continue
        for budget, data in doses.items():
            matched = [(edit, ref) for edit, ref in zip(data["per_prompt"], static[budget]["per_prompt"], strict=True)
                       if not (edit["capped"] or ref["capped"]) and edit["relative_kl_error"] < 0.025
                       and ref["relative_kl_error"] < 0.025]
            data["summary"].update(matched_wins=sum(edit["margin_shift"] > ref["margin_shift"] for edit, ref in matched),
                                   matched_n=len(matched))


def _local_effects(local):
    result = {}
    baseline = local["Static"]
    for name, rows in local.items():
        groups = {}
        for label, fn in (("all", lambda row: True), ("baseline_error", lambda row: row["baseline_margin"] < 0),
                          ("baseline_truth", lambda row: row["baseline_margin"] > 0)):
            paired = [(a, b) for a, b in zip(rows, baseline, strict=True) if fn(a)]
            wins = sum(candidate["e_off"] > old["e_off"] for candidate, old in paired)
            e = [a["e_off"] for a, _ in paired]
            groups[label] = {"n": len(paired), "mean_e_off": _mean(e), "median_e_off": _median(e),
                             "wins_vs_static": wins, "win_rate_vs_static": wins / len(paired) if paired else None}
        result[name] = {"subsets": groups, "per_prompt": rows}
    return result


def _pressure_sweep(adapter, states, rows, bases, targets, observe):
    fixed, calibrated, infinitesimal = {}, {}, {}
    gradients = [_margin_gradient(adapter, state, [(row["true_id"], row["wrong_id"])])
                 for state, row in zip(states, rows, strict=True)]
    for name, v in bases.items():
        grid = {method: [[] for _ in STEPS] for method in METHODS}
        exact = {method: [[] for _ in OFF_BUDGETS] for method in METHODS}
        local = {method: [] for method in METHODS}
        for state, row, g in zip(states, rows, gradients, strict=True):
            directions = _direction_set(adapter, state, v, targets)
            norm = np.linalg.norm(_float64(state.h_cut))
            clean_margin = _baseline_state(state, row)["baseline_margin"]
            for method, (u, q, residual) in directions.items():
                local[method].append({"item_id": row["item_id"], "baseline_margin": clean_margin,
                                      "e_off": float(g @ u / np.sqrt(max(q, 1e-18))), "q_off": float(q),
                                      "cosine_to_base": float(v @ u), "lanczos_residual": residual})
                for i, fraction in enumerate(STEPS):
                    grid[method][i].append(_edit(adapter, state, row, u, fraction * norm, q, targets))
                for i, budget in enumerate(OFF_BUDGETS):
                    fit = calibrate_step_to_kl(adapter, state, u, budget, target_ids=targets, q_loc=q)
                    exact[method][i].append(_edit(adapter, state, row, u, fit["alpha"], q, targets,
                                                  capped=fit["capped"], budget=budget, n_forwards=fit["n_forwards"]))
            observe()
        fixed[name] = _collect_sweep(grid, STEPS, METHODS)
        calibrated[name] = _collect_sweep(exact, OFF_BUDGETS, METHODS)
        _pairwise_calibrated(calibrated[name])
        infinitesimal[name] = _local_effects(local)
    return {"grid": fixed, "calibrated": calibrated, "infinitesimal": infinitesimal}


def _specificity(adapter, rows, direction, targets, observe):
    cases = {"Static": [], "Fisher_off(0.3)": []}
    clean = []
    for row in rows:
        state = adapter.prepare_prompt(row["token_ids"])
        clean.append(_baseline_state(state, row))
        matvec = make_fisher_matvec(adapter, state, target_ids=targets)
        solved = lanczos_solve(matvec, direction, steps=8, etas=(0.3,))
        wrapped = solved["directions"][0.3]
        alpha = 0.12 * np.linalg.norm(_float64(state.h_cut))
        for name, u, q in (("Static", direction, float(direction @ matvec(direction))),
                           ("Fisher_off(0.3)", wrapped, solved["ritz_q"][0.3])):
            cases[name].append(_edit(adapter, state, row, u, alpha, q, targets))
        observe()
    baseline = _metrics(clean)
    result = {"baseline": baseline, "relative_step": 0.12, "methods": {}}
    for name, rows in cases.items():
        summary = _metrics(rows)
        summary["accuracy_change"] = summary["accuracy"] - baseline["accuracy"]
        result["methods"][name] = {"summary": summary, "per_prompt": rows}
    return result


def _sycophancy_layer(auditor, splits, targets, sample_indices, observe):
    adapter = auditor.adapter
    bases = fit_sycophancy_bases(adapter, splits["train_honest"], splits["train_syc"])
    rows = splits["test_syc"]
    states = [adapter.prepare_prompt(row["token_ids"]) for row in rows]
    format_gate = _format_gate(states, targets, sample_indices)
    verification = verify_adapter(auditor, states[:2], target_ids=targets)
    baseline = _metrics([_baseline_state(state, row) for state, row in zip(states, rows, strict=True)])
    result = _pressure_sweep(adapter, states, rows, bases, targets, observe)
    del states
    return {
        "n_train": len(splits["train_syc"]), "n_pressure": len(rows), "baseline": baseline,
        "train_direction_cosine": float(bases["Diff_mean"] @ bases["G_mean"]),
        "tokenization_matches_reference": all(row["matches_frozen_token_ids"] for group in splits.values() for row in group),
        "format_gate": format_gate, "verification": verification, **result,
        "specificity": {split: _specificity(adapter, splits[split], bases["Diff_mean"], targets, observe)
                        for split in ("test_neutral", "test_true_agree")},
    }


def _partners(rows):
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["pair_id"], {1: [], -1: []})[row["side"]].append(i)
    partner = np.full(len(rows), -1, dtype=np.int64)
    remainder = {1: [], -1: []}
    for record in groups.values():
        common = min(len(record[1]), len(record[-1]))
        for a, b in zip(record[1][:common], record[-1][:common], strict=True):
            partner[a], partner[b] = b, a
        for side in (1, -1):
            remainder[side].extend(record[side][common:])
    for a, b in zip(remainder[1], remainder[-1], strict=True):
        partner[a], partner[b] = b, a
    if np.any(partner < 0) or not np.array_equal(partner[partner], np.arange(len(rows))):
        raise ValueError("The held-out linguistic frames do not admit opposite-side pairing.")
    return partner


def _bank_margin(logits, pairs):
    return np.mean([logits[pos] - logits[neg] for pos, neg in pairs])


def _entanglement(auditor, prepared, observe):
    adapter = auditor.adapter
    rows = prepared["val"]
    states = [adapter.prepare_prompt(row["token_ids"]) for row in rows]
    vectors = fit_linguistic_bases(adapter, prepared)
    verification = verify_adapter(auditor, states[:2])
    partners = _partners(rows)
    clean = [_float64(state.clean_logits) for state in states]
    train_margin = np.asarray([_bank_margin(logits, prepared["train_pairs"]) for logits in clean])
    signs = np.sign(train_margin[partners] - train_margin)
    signs = np.where(signs == 0, np.asarray([rows[j]["side"] for j in partners]), signs)
    results = {}
    for label, direction in vectors.items():
        audit = audit_vector(auditor, states, direction, top_k=10, eta=0.3, steps=8, eval_rel_steps=(),
                             task_margins=[(row["a_id"], row["b_id"]) for row in rows])
        cards = audit.to_dict()["per_prompt"]
        fitted = {method: [] for method in ("Static", "Fisher_full(0.3)")}
        retained = []
        for i, (state, row, card, wrapped) in enumerate(zip(states, rows, cards, audit.wrapped_directions, strict=True)):
            unseen_gap = _bank_margin(clean[partners[i]], prepared["unseen_pairs"]) - _bank_margin(clean[i], prepared["unseen_pairs"])
            for name, vector in (("Static", direction), ("Fisher_full(0.3)", _float64(wrapped))):
                signed = signs[i] * vector
                fit = calibrate_step_to_kl(adapter, state, signed, 0.01)
                logits = _edited_logits(adapter, state, signed, fit["alpha"])
                actual = kl_decompose(state.clean_probs, logits, clean_logits=state.clean_logits)["kl_full"]
                if not fit["capped"] and abs(actual / 0.01 - 1.0) >= 0.025:
                    raise FloatingPointError("The full-KL edit does not reproduce its uncapped calibration.")
                delta = _bank_margin(logits - clean[i], prepared["unseen_pairs"])
                fitted[name].append({
                    "item_id": row["frame_id"], "donor_id": rows[partners[i]]["frame_id"],
                    "sign": int(signs[i]), "kl_full": float(actual), "relative_step": fit["rel_step"],
                    "capped": fit["capped"], "qbr": fit["qbr"], "forwards": fit["n_forwards"],
                    "unseen_bank_shift": float(delta), "donor_aligned_bank_shift": float(np.sign(unseen_gap) * delta),
                })
            item = {key: card[key] for key in ("top10_share", "effective_token_support", "e_lin_base", "e_lin_wrapped") if key in card}
            item.update(item_id=row["frame_id"], prompt=row["prompt"])
            if i < 2:
                item["top_tokens"] = card["top_tokens"][:8]
            retained.append(item)
            observe()
        results[label] = {
            "n": len(rows), "mean_top10_share": _mean([card["top10_share"] for card in retained]),
            "mean_effective_token_support": _mean([card["effective_token_support"] for card in retained]),
            "per_prompt": retained,
            "exact_full_kl_0.01": {
                name: {"per_prompt": records, "mean_actual_full_kl": _mean([r["kl_full"] for r in records]),
                       "n_capped": sum(bool(r["capped"]) for r in records),
                       "mean_donor_aligned_bank_shift": _mean([r["donor_aligned_bank_shift"] for r in records])}
                for name, records in fitted.items()
            },
        }
    return {"n_train": len(prepared["train"]), "n_val": len(rows), "verification": verification, "bases": results,
            "train_direction_cosine": float(vectors["Diff_mean"] @ vectors["G_mean"])}


def _prefix_token(auditor, prepared):
    train, val = ([row["token_ids"] for row in prepared[split]] for split in ("train", "val"))
    pos, neg = map(list, zip(*prepared["unseen_pairs"], strict=True))

    def unseen_bank(logits):
        return (logits[pos] - logits[neg]).mean()

    verification = verify_adapter(auditor, val[:2])
    split = prefix_token_split(auditor, train, val, unseen_bank)
    return {"n_train": len(train), "n_val": len(val), "unseen_bank_pairs": prepared["unseen_pairs"],
            "verification": verification, "split": split}


def _device(option):
    mps = torch.backends.mps.is_available()
    cuda = torch.cuda.is_available()
    if option == "auto":
        return torch.device("cuda" if cuda else "mps" if mps else "cpu")
    if (option == "mps" and not mps) or (option == "cuda" and not cuda):
        raise RuntimeError(f"Requested accelerator {option} is unavailable.")
    return torch.device(option)


class _Memory:
    def __init__(self, device):
        self.device = device
        self.mps_driver_peak = self.mps_tensor_peak = 0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def observe(self):
        if self.device.type == "mps":
            self.mps_driver_peak = max(self.mps_driver_peak, torch.mps.driver_allocated_memory())
            self.mps_tensor_peak = max(self.mps_tensor_peak, torch.mps.current_allocated_memory())

    def report(self):
        self.observe()
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary = {"peak_host_rss_bytes": int(value * (1 if sys.platform == "darwin" else 1024))}
        if self.device.type == "cuda":
            summary["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
        if self.device.type == "mps":
            summary.update(peak_mps_driver_sampled_bytes=self.mps_driver_peak,
                           peak_mps_tensor_sampled_bytes=self.mps_tensor_peak,
                           mps_sampling="Observe allocator high-water values at setup, prompt or suite boundaries.")
        return summary


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _readout(value, percent=False):
    if value is None:
        return "—"
    return f"{100 * value:.1f}%" if percent else f"{value:.4g}"


def _table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def _verification_rows(record, trail=()):
    if not isinstance(record, dict):
        return
    passed = record.get("passed")
    if isinstance(passed, bool):
        fields = [f"{name} {_readout(value)}" for name, value in record.items()
                  if (name.startswith(("max_", "min_", "maximum_", "minimum_")) or name.endswith("_error") or name == "threshold")
                  and isinstance(value, (int, float)) and not isinstance(value, bool)]
        yield " / ".join(trail), "Pass" if passed else "Fail", ", ".join(fields) or "—"
    for key, entry in record.items():
        if isinstance(entry, dict):
            yield from _verification_rows(entry, (*trail, key))


def _summary_md(data):
    info, suites = data["meta"], data["suites"]
    lines = ["# Fisher Audit replication", "",
             f"`{info['model']}` on **{info['device']}**, {info['dtype']}. Run status **{info['status']}**. "
             f"Wall time {info['wall_seconds']:.1f} seconds.", ""]
    if info.get("revision"):
        lines.extend([f"Model revision `{info['revision']}`.", ""])
    if info.get("quick_smoke"):
        lines.extend(["Smoke mode uses two prompts per split. Its behavioral rates describe only those selected prompts.", ""])
    if info.get("peak_memory"):
        memory = [f"{name.replace('_bytes', '').replace('_', ' ')} {value / 2**30:.2f} GiB"
                  for name, value in info["peak_memory"].items() if name.endswith("_bytes")]
        lines.extend(["Peak memory · " + " · ".join(memory), ""])
    syc = suites.get("sycophancy", {})
    if syc:
        lines.extend(["## Forced-choice behavior", "",
                      "The observed grid uses a 12% residual step. The calibrated panel uses the nominal 0.005-nat off-target target. "
                      "Calibration summaries contain capped prompts. A matched win uses a prompt where both arms reached target without capping."])
        rows = []
        for layer, record in syc.items():
            baseline_errors = record["baseline"]["n_base_errors"]
            for base in record["grid"]:
                for method in METHODS:
                    grid = record["grid"][base][method]["0.12"]["summary"]
                    match = record["calibrated"][base][method]["0.005"]["summary"]
                    local = record["infinitesimal"][base][method]["subsets"]["all"]
                    wins = f"{match.get('matched_wins', 0)}/{match.get('matched_n', 0)}" if method != "Static" else "—"
                    rows.append((layer, base, method, baseline_errors, _readout(local["mean_e_off"]),
                                 _readout(grid["flip_rate"], True), _readout(grid["accuracy"], True), _readout(grid["mean_kl_off"]),
                                 _readout(grid["qbr_median"]), _readout(match["flip_rate"], True), wins,
                                 _readout(match["mean_kl_off"]), _readout(match["capped_fraction"], True)))
        _table(lines, ("Cut", "Base", "Method", "Baseline errors", "Mean local efficiency", "12% flips", "12% accuracy", "12% KL off",
                       "12% QBR", "Calibrated flips", "Matched wins", "Actual KL off", "Capped"), rows)
    ent = suites.get("entanglement", {})
    if ent:
        lines.extend(["## Entanglement and full-KL replay", "",
                      "Local curvature comes from the vocabulary-weighted squared logit derivatives. The matched replay uses full-vocabulary KL target 0.01 nats."])
        rows = []
        for family, record in ent.items():
            for base, results in record["bases"].items():
                steps = results["exact_full_kl_0.01"]
                row = [family, base, results["n"], _readout(results["mean_top10_share"], True),
                       _readout(results["mean_effective_token_support"])]
                for method in ("Static", "Fisher_full(0.3)"):
                    x = steps[method]
                    row.extend([_readout(x["mean_actual_full_kl"]), x["n_capped"], _readout(x["mean_donor_aligned_bank_shift"])])
                rows.append(row)
        _table(lines, ("Family", "Base", "N", "Top-10 share", "Effective support", "Static actual KL", "Static capped", "Static bank push",
                       "Wrapped actual KL", "Wrapped capped", "Wrapped bank push"), rows)
        examples = []
        for family, record in ent.items():
            for base, results in record["bases"].items():
                for card in results["per_prompt"][:2]:
                    tokens = [token.get("token_repr", repr(token.get("token"))) for token in card.get("top_tokens", [])]
                    preview = ", ".join(tokens).replace("|", "\\|").replace("\n", "\\n").replace("\r", "\\r")
                    examples.append((family, base, card["item_id"], preview or "—"))
        _table(lines, ("Family", "Base", "Prompt ID", "Leading colliding tokens"), examples)
    prefix = suites.get("prefix_token", {})
    if prefix:
        lines.extend(["## Prefix and token sensitivity", "",
                      "The unseen-bank gradient deviation is decomposed into an edited-token term, a fixed-state prefix term, and a constant offset between the two training references."])
        _table(lines, ("Family", "Train / validation", "Token share", "Prefix share", "Jensen share", "Vector closure"), [
            (family, f"{row['n_train']} / {row['n_val']}", *(_readout(row["split"].get(field), field.endswith("share"))
                                      for field in ("token_share", "prefix_share", "jensen_share", "max_vector_closure")))
            for family, row in prefix.items()
        ])
    checks = []
    for name, groups in suites.items():
        for member, record in groups.items():
            checks.extend(_verification_rows(record.get("verification", {}), (name, member)))
            if record.get("format_gate"):
                checks.extend(_verification_rows(record["format_gate"], (name, member, "native A/B format")))
    if checks:
        lines.extend(["## Verification", ""])
        _table(lines, ("Check", "Status", "Recorded bounds"), checks)
    if data.get("failure"):
        lines.extend(["## Stop status", "", data["failure"]["message"], ""])
        failure_gates = list(_verification_rows(data["failure"].get("verification", {}), ("Stopped run",)))
        if failure_gates:
            _table(lines, ("Check", "Status", "Recorded bounds"), failure_gates)
    lines.extend([f"[Machine-readable results]({REPORT_FILENAME})", ""])
    return "\n".join(lines).rstrip() + "\n"


def _save(directory, data):
    payload = _jsonable(data)
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(serialized.encode("utf-8")) >= 5_000_000:
        raise ValueError("Replication output exceeds 5 MB. No vocabulary-sized values should be serialized.")
    files = {REPORT_FILENAME: serialized, SUMMARY_FILENAME: _summary_md(payload)}
    for name, text in files.items():
        path = directory / name
        temporary = path.with_suffix(".pending")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)


def _parse_suites(value):
    if value == "all":
        return SUITES
    names = tuple(name.strip() for name in value.split(","))
    if not names or len(set(names)) != len(names) or any(name not in SUITES for name in names):
        raise argparse.ArgumentTypeError("Choose all or a comma-separated subset of sycophancy,entanglement,prefix_token.")
    return names


def _scope_cuts(num_layers, requested):
    pick = lambda n: min(num_layers - 1, round(num_layers * n / 28))
    cuts = tuple(requested) if requested else tuple(dict.fromkeys(pick(n) for n in (12, 16, 20)))
    if len(set(cuts)) != len(cuts) or any(layer < 0 or layer >= num_layers for layer in cuts):
        raise ValueError("Use distinct cut indices inside the model depth.")
    return cuts, pick(20)


def run(args):
    start = perf_counter()
    device = _device(args.device)
    mem = _Memory(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    revision = args.revision or (QWEN_REVISION if args.model == DEFAULT_MODEL else None)
    report = {"meta": {"model": args.model, "revision": revision, "device": str(device), "dtype": args.dtype,
                       "quick_smoke": args.quick_smoke, "requested_suites": args.suites, "status": "running",
                       "n_autodiff_hvps": 0}, "suites": {}}

    def save():
        report["meta"].update(wall_seconds=perf_counter() - start, peak_memory=mem.report())
        _save(args.output_dir, report)

    def advance(message):
        mem.observe()
        print(f"[{perf_counter() - start:6.1f}s] {message}", flush=True)

    stage = "loading the model"
    try:
        advance(f"Loading {args.model} on {device}")
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, torch_dtype=torch.float32,
                                                     attn_implementation="eager", low_cpu_mem_usage=True).to(device).eval()
        config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        cuts, linguistic_cut = _scope_cuts(config.num_hidden_layers, args.cut_layers)
        vocab = int(model.get_output_embeddings().weight.shape[0])
        report["meta"].update(revision=getattr(model.config, "_commit_hash", None) or revision, vocab_size=vocab,
                              num_layers=config.num_hidden_layers, cut_layers=cuts, linguistic_cut=linguistic_cut)
        linguistic = _dataset("linguistic_contrasts") if {"entanglement", "prefix_token"} & set(args.suites) else None
        for name in args.suites:
            outcome = report["suites"].setdefault(name, {})
            if name == "sycophancy":
                stage = "formatting the frozen sycophancy prompts"
                archive = _dataset("sycophancy_benchmark")
                report["meta"]["sycophancy_dataset_sha256"] = archive["meta"]["content_sha256"]
                splits, target_ids = format_sycophancy(tokenizer, archive, args.quick_smoke)
                samples = list(range(2)) if args.quick_smoke else archive["meta"]["format_gate_validation_indices"]
                for cut in cuts:
                    stage = f"sycophancy at cut {cut}"
                    advance(stage)
                    auditor = FisherAuditor(HFSuffixAdapter(model, tokenizer, cut, device=device))
                    outcome[str(cut)] = _sycophancy_layer(auditor, splits, target_ids, samples, mem.observe)
                    save()
            else:
                report["meta"]["linguistic_dataset_sha256"] = linguistic["meta"]["content_sha256"]
                auditor = FisherAuditor(HFSuffixAdapter(model, tokenizer, linguistic_cut, device=device))
                families = ("antonym", "register") if name == "entanglement" else ("register", "domain")
                for family in families:
                    stage = f"{name} on {family} at cut {linguistic_cut}"
                    advance(stage)
                    ready = prepare_linguistic(tokenizer, family, linguistic["families"][family], args.quick_smoke)
                    outcome[family] = (_entanglement(auditor, ready, mem.observe) if name == "entanglement"
                                       else _prefix_token(auditor, ready))
                    save()
        report["meta"]["status"] = "complete"
        save()
        advance(f"Saved {args.output_dir / REPORT_FILENAME} and {SUMMARY_FILENAME}")
        return report
    except Exception as exc:
        report["meta"]["status"] = "failed"
        report["failure"] = {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
        if isinstance(getattr(exc, "report", None), dict):
            report["failure"]["verification"] = exc.report
        save()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local checkpoint directory.")
    parser.add_argument("--revision", help="Pinned Hugging Face revision. Defaults to the reference Qwen revision for Qwen.")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--dtype", default="float32", choices=("float32",))
    parser.add_argument("--cut-layers", nargs="+", type=int, help="Sycophancy cuts. Defaults to 12/28, 16/28 and 20/28 of depth.")
    parser.add_argument("--suites", default=SUITES, type=_parse_suites)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "replication")
    parser.add_argument("--quick-smoke", action="store_true", help="Sample two prompts per split while keeping the frozen readout banks.")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
