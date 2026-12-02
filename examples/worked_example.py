#!/usr/bin/env python3
"""End-to-end fisher-audit workflow: difference-of-means steering, audit, wrapping, and prefix/token split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fisher_audit import FisherAuditor, audit_vector, prefix_token_split, quiet_wrap


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "datasets" / "linguistic_contrasts.json"


def pick_device(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected {text!r} to encode as a single token, got {ids}.")
    return int(ids[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="Hugging Face model ID or local snapshot directory.")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--cut-layer", type=int, default=20,
                        help="Zero-indexed decoder block whose input residual stream is edited.")
    parser.add_argument("--eta", type=float, default=0.3, help="Relative Fisher damping.")
    parser.add_argument("--rel-step", type=float, default=0.08,
                        help="Edit norm as a fraction of the clean residual norm.")
    args = parser.parse_args()

    device = pick_device(args.device)

    # -------------------------------------------------------------------------
    # Step 1: Load the model (float32 + eager attention) and attach FisherAuditor
    # -------------------------------------------------------------------------
    print(f"Step 1: Loading {args.model} on {device} (cut_layer={args.cut_layer})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    ).to(device)
    auditor = FisherAuditor.from_model(model, tokenizer, cut_layer=args.cut_layer, device=device)

    # -------------------------------------------------------------------------
    # Step 2: Build a steering vector via Difference of Means (CAA)
    # -------------------------------------------------------------------------
    # We use the bundled 'domain' split: 16 science prompts vs. 16 law prompts.
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["families"]["domain"]
    science_prompts = [row["prompt"] for row in dataset["train"] if row["frame_condition"] == "science"]
    law_prompts = [row["prompt"] for row in dataset["train"] if row["frame_condition"] == "law"]

    science_states = [auditor.prepare_prompt(p) for p in science_prompts]
    law_states = [auditor.prepare_prompt(p) for p in law_prompts]

    h_science = np.mean([s.h_cut.detach().cpu().double().numpy() for s in science_states], axis=0)
    h_law = np.mean([s.h_cut.detach().cpu().double().numpy() for s in law_states], axis=0)
    v = h_science - h_law
    v = v / np.linalg.norm(v)
    print(f"\nStep 2: Built unit difference-of-means steering vector (science - law) "
          f"from {len(science_prompts)} vs. {len(law_prompts)} prompts (dim={v.shape[0]}).")

    # -------------------------------------------------------------------------
    # Step 3: Audit what v disturbs on a held-out test prompt
    # -------------------------------------------------------------------------
    # Held-out science prompt; intended readout contrast is ' charge' vs ' council'.
    test_prompt = dataset["val"][0]["prompt"]
    charge_id = single_token_id(tokenizer, " charge")
    council_id = single_token_id(tokenizer, " council")
    task_pair = (charge_id, council_id)

    report = audit_vector(
        auditor,
        [test_prompt],
        v,
        top_k=5,
        eta=args.eta,
        eval_rel_steps=(0.04, 0.08, 0.12, 0.18),
        task_margins=task_pair,
    )

    print("\nStep 3: Audit report")
    print(f"Test prompt: {test_prompt!r}")
    print(report.summary())

    row = report.per_prompt[0]
    print(f"\nCosine(raw, wrapped) = {row['cosine_to_base']:.4f}  |  "
          f"Steering efficiency (margin slope / sqrt(KL curvature)): "
          f"{row['e_lin_base']:+.2f} -> {row['e_lin_wrapped']:+.2f}")
    print("\nTop colliding tokens (words absorbing the most tiny-step KL change):")
    print(f"  {'Token':<14} {'Clean prob':>10} {'Share of KL':>12} {'Left after wrap':>16}")
    for item in row["top_tokens"]:
        print(f"  {item['token_repr']:<14} {item['probability']:>10.4f} "
              f"{item['base_kl_share']:>11.1%} {item['post_fisher_retention']:>15.1%}")

    print("\nFinite-step check (QBR ~ 1 means the local quadratic prediction still holds):")
    print(f"  {'Step':>6} {'Raw KL':>10} {'Wrap KL':>10} {'Raw dMargin':>13} {'Wrap dMargin':>14} {'Raw QBR':>9} {'Wrap QBR':>10}")
    for step_str, entry in row["qbr_profile"].items():
        b, w = entry["base"], entry["wrapped"]
        print(f"  {float(step_str):>5.0%} {b['kl_actual']:>10.5f} {w['kl_actual']:>10.5f} "
              f"{b['margin_shift']:>+13.4f} {w['margin_shift']:>+14.4f} "
              f"{b['qbr']:>9.2f} {w['qbr']:>10.2f}")

    # -------------------------------------------------------------------------
    # Step 4: Wrap v with quiet_wrap — fixed step size AND equal-KL budget
    # -------------------------------------------------------------------------
    state = auditor.prepare_prompt(test_prompt)

    # Mode A: fixed Euclidean step size (rel_step=8% of clean residual norm)
    wrapped = quiet_wrap(
        auditor,
        state,
        vector=v,
        eta=args.eta,
        rel_step=args.rel_step,
        # For sharp multiple-choice prompts, pass protect_tokens=["A", "B"]
        # so off-target Fisher regularization does not damp the target tokens.
    )

    # Apply raw vs. wrapped edits at the exact same Euclidean step size
    alpha = wrapped["alpha"]
    raw_edit = torch.as_tensor(alpha * v, device=state.h_cut.device, dtype=state.h_cut.dtype)
    wrap_edit = torch.as_tensor(wrapped["edit_vector"], device=state.h_cut.device, dtype=state.h_cut.dtype)

    with torch.no_grad():
        clean_probs = state.clean_probs
        raw_logits = auditor.adapter.suffix_logits(state, state.h_cut + raw_edit)
        wrap_logits = auditor.adapter.suffix_logits(state, state.h_cut + wrap_edit)
        raw_probs = torch.softmax(raw_logits.cpu().double(), dim=-1).numpy()
        wrap_probs = torch.softmax(wrap_logits.cpu().double(), dim=-1).numpy()

    base_entry = row["qbr_profile"][str(args.rel_step)]["base"]
    wrap_entry = row["qbr_profile"][str(args.rel_step)]["wrapped"]
    top_tok_id = row["top_tokens"][0]["token_id"]
    top_tok_repr = row["top_tokens"][0]["token_repr"]

    print(f"\nStep 4a: quiet_wrap at fixed rel_step={args.rel_step:.0%} (alpha={alpha:.3f})")
    print(f"  KL divergence:   raw = {base_entry['kl_actual']:.5f} nats"
          f"  ->  wrapped = {wrapped['kl_actual']:.5f} nats"
          f"  ({base_entry['kl_actual'] / wrapped['kl_actual']:.1f}x lower)")
    print(f"  Margin shift:    raw = {base_entry['margin_shift']:+.4f}"
          f"  ->  wrapped = {wrap_entry['margin_shift']:+.4f}")
    print(f"  Colliding token {top_tok_repr} prob: "
          f"clean = {clean_probs[top_tok_id]:.4f}, "
          f"raw = {raw_probs[top_tok_id]:.4f}, "
          f"wrapped = {wrap_probs[top_tok_id]:.4f}")
    print(f"  Warnings: {wrapped['warnings'] or 'none'}")

    # Mode B: match the raw 8% step's KL budget using kl_target
    kl_matched = quiet_wrap(
        auditor,
        state,
        vector=v,
        eta=args.eta,
        kl_target=base_entry["kl_actual"],
    )
    with torch.no_grad():
        matched_edit = torch.as_tensor(kl_matched["edit_vector"], device=state.h_cut.device, dtype=state.h_cut.dtype)
        matched_logits = auditor.adapter.suffix_logits(state, state.h_cut + matched_edit).cpu().double().numpy()
        clean_logits = state.clean_logits.cpu().double().numpy()
        matched_dmargin = float((matched_logits[charge_id] - matched_logits[council_id])
                                - (clean_logits[charge_id] - clean_logits[council_id]))

    print(f"\nStep 4b: quiet_wrap matched to raw KL budget ({base_entry['kl_actual']:.5f} nats)")
    print(f"  Calibrated step: rel_step = {kl_matched['rel_step']:.1%}, "
          f"actual KL = {kl_matched['kl_actual']:.5f} nats, QBR = {kl_matched['qbr']:.2f}")
    print(f"  Margin shift:    raw = {base_entry['margin_shift']:+.4f}"
          f"  ->  KL-matched wrapped = {matched_dmargin:+.4f}"
          f"  ({matched_dmargin / base_entry['margin_shift']:.2f}x at equal KL)")
    print(f"  Warnings: {kl_matched['warnings'] or 'none'}")

    # -------------------------------------------------------------------------
    # Step 5: Diagnose cross-prompt generalization (prefix_token_split)
    # -------------------------------------------------------------------------
    # Use the 4 held-out prompts sharing the (' charge', ' council') readout.
    val_states = [auditor.prepare_prompt(r["prompt"]) for r in dataset["val"][:4]]
    split = prefix_token_split(auditor, science_states + law_states, val_states, margin_fn=task_pair)
    print("\nStep 5: Cross-prompt task-gradient decomposition (prefix_token_split)")
    print(f"  Final-token share: {split['token_share']:+.1%}")
    print(f"  Prefix share:      {split['prefix_share']:+.1%}")
    print(f"  Jensen share:      {split['jensen_share']:+.1%}")


if __name__ == "__main__":
    main()
