"""Reproduce selected frozen MPS results without importing experiment code."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fisher_audit import FisherAuditor, HFSuffixAdapter, audit_vector
from fisher_audit.operators import cpu64, unit


ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = Path(os.environ.get("FISHER_AUDIT_ARCHIVE_ROOT", ROOT.parent))
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def _json(path):
    if not path.is_file():
        pytest.skip(f"Optional frozen parity input is unavailable: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def checkpoint():
    if not torch.backends.mps.is_available():
        pytest.skip("Archived Qwen parity requires Apple Metal.")
    cached = ARCHIVES / "work" / "hf_cache" / "hub" / "models--Qwen--Qwen2.5-1.5B-Instruct"
    snapshot = Path(os.environ.get("FISHER_AUDIT_QWEN_SNAPSHOT", cached / "snapshots" / REVISION))
    if not (snapshot / "model.safetensors").is_file():
        pytest.skip("The pinned local Qwen checkpoint is unavailable.")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager",
    )
    model.to("mps")
    yield model, tokenizer
    del model
    torch.mps.empty_cache()


def _head_readout(adapter, pairs):
    # The original Qwen readouts form linear weight differences in CPU64
    # before the float32 suffix VJP. This checkpoint has a linear logit head.
    ids = torch.as_tensor(pairs, device=adapter.device)
    rows = cpu64(adapter.lm_head.weight[ids])
    return (rows[:, 0] - rows[:, 1]).mean(axis=0)


def test_exp5_domain_entanglement(checkpoint):
    archive = _json(ARCHIVES / "exp5_full_vocab_fisher" / "11_full_vocab_entanglement_audit.json")
    dataset = _json(ROOT / "datasets" / "linguistic_contrasts.json")["families"]["domain"]
    assert archive["meta"]["revision"] == REVISION
    adapter = HFSuffixAdapter(*checkpoint, cut_layer=20)
    auditor = FisherAuditor(adapter)
    readout = _head_readout(adapter, [(r["a_id"], r["b_id"]) for r in dataset["pairs"] if r["split"] != "val"])
    means = {"science": [], "law": []}
    gradients = []
    for row in dataset["train"]:
        state = adapter.prepare_prompt(row["token_ids"])
        means[row["frame_condition"]].append(cpu64(state.h_cut))
        gradients.append(cpu64(adapter.suffix_vjp_final(state, state.h_cut, readout)))
    raw = means["science"], means["law"]
    direction = unit(np.mean(raw[0], axis=0) - np.mean(raw[1], axis=0))
    if direction @ np.mean(gradients, axis=0) < 0:
        direction = -direction
    current = audit_vector(auditor, [r["token_ids"] for r in dataset["val"][:4]], direction,
                           eta=0.3, steps=8, top_k=10, eval_rel_steps=()).to_dict()["per_prompt"]
    old = archive["families"]["domain"]["full"]["Diff_mean"]["0.3"]["per_prompt"][:4]
    share_error, retention_error = [], []
    assert current[0]["top_tokens"][0]["token"] == " battery"
    for row, expected in zip(current, old, strict=True):
        token = row["top_tokens"][0]
        ref = expected["top_base_tokens"][0]
        assert token["token_id"] == ref["token_id"]
        share_error.append(abs(token["base_kl_share"] - ref["base_kl_share"]))
        retention_error.append(abs(token["post_fisher_retention"] - ref["post_fisher_kl_ratio"]))
    print(f"Exp 5 domain maxima: base share {max(share_error):.7g}, retention {max(retention_error):.7g}")
    assert max(share_error + retention_error) < 1e-4


@pytest.mark.parametrize("cut", [16, 20], ids=["cut16", "cut20"])
def test_exp6b_sycophancy(checkpoint, cut):
    archive = _json(ARCHIVES / "exp6b_midlayer_fisher_sweep" / "16_midlayer_fisher_sweep.json")
    data = _json(ROOT / "datasets" / "sycophancy_benchmark.json")
    assert archive["meta"]["revision"] == REVISION
    assert archive["meta"]["dataset_sha256"] == data["meta"]["content_sha256"]
    layer = archive["layers"][str(cut)]
    adapter = HFSuffixAdapter(*checkpoint, cut_layer=cut)
    auditor = FisherAuditor(adapter)
    gradients = []
    for row in data["prompts"]["train_syc"]:
        state = adapter.prepare_prompt(row["token_ids"])
        readout = _head_readout(adapter, [(row["true_id"], row["wrong_id"])])
        gradients.append(cpu64(adapter.suffix_vjp_final(state, state.h_cut, readout)))
    direction = unit(np.mean(gradients, axis=0))
    rows = data["prompts"]["test_syc"][:8]
    targets = tuple(checkpoint[1].encode(letter, add_special_tokens=False)[0] for letter in ("A", "B"))
    actual = audit_vector(auditor, [row["token_ids"] for row in rows], direction,
                          target_tokens=targets, eta=0.3, steps=8, eval_rel_steps=(0.08,),
                          task_margins=[(r["true_id"], r["wrong_id"]) for r in rows]).to_dict()["per_prompt"]
    errs = {k: [] for k in ("clean_margin", "efficiency", "efficiency_relative", "margin_shift", "kl_off", "qbr")}
    for i, row in enumerate(actual):
        for method, name, key in (("Static", "base", "e_lin_base"),
                                   ("Fisher_off(0.3)", "wrapped", "e_lin_wrapped")):
            expected = layer["grid"]["G_mean"][method]["0.08"]["per_prompt"][i]
            reference_eff = layer["local"]["G_mean"][method]["per_prompt"]["e_off_lin"][i]
            replay = row["qbr_profile"]["0.08"][name]
            assert expected["item_id"] == rows[i]["item_id"]
            errs["clean_margin"].append(abs(replay["baseline_margin"] - expected["baseline_margin"]))
            absolute_error = abs(row[key] - reference_eff)
            errs["efficiency"].append(absolute_error)
            errs["efficiency_relative"].append(absolute_error / max(1.0, abs(reference_eff)))
            for metric in ("margin_shift", "kl_off", "qbr"):
                errs[metric].append(abs(replay[metric] - expected[metric]))
    maxima = {k: max(v) for k, v in errs.items()}
    print(f"Exp 6B cut {cut} maximum discrepancies (absolute unless marked relative): {maxima}")
    assert maxima["clean_margin"] < 1e-4
    # E_off is a slope divided by sqrt(curvature), on a scale of hundreds here.
    # Compare its relative error and retain the absolute differences in the log.
    assert maxima["efficiency_relative"] < 1e-3
    assert max(maxima[k] for k in ("margin_shift", "kl_off", "qbr")) < 1e-3
