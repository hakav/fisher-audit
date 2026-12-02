# fisher-audit

A diagnostic tool for inspecting and shaping activation-steering edits on HuggingFace causal language models.

Adding a steering vector to an intermediate hidden layer shifts the model's entire next-token probability distribution, often disturbing unrelated words in ways a single accuracy metric misses. `fisher-audit` uses exact first derivatives of the remaining layers to show which tokens an edit moves, rotate out unwanted side effects, and check how much of the target behavior depends on earlier prompt context.

## Features

- **`audit_vector(auditor, prompts, vector, ...)`** — Measures how adding a unit steering vector $u$ to the hidden state $h$ at `cut_layer` changes the next-token probability distribution $p(h) = \mathrm{softmax}(z(h))$.
  - *Per-token KL breakdown:* For a small step $\alpha u$, the KL divergence between $p(h)$ and $p(h + \alpha u)$ has second-order Taylor approximation $\frac{1}{2}\alpha^2 \sum_t p_t (a_t - \bar{a})^2$, where $a_t = \nabla_h z_t(h)^\top u$ is the directional derivative of token $t$'s logit along $u$ and $\bar{a} = \sum_t p_t a_t$. Each token's term $p_t (a_t - \bar{a})^2$ is nonnegative, so `audit_vector` ranks vocabulary tokens by their fraction of this sum, showing which specific words are most disturbed (for example, an unrelated word from the prompt, or multiple-choice answer letters like `'A'` and `'C'` leaking into open-ended answers).
  - *Task-gradient alignment:* If you pass `task_margins=(pos_id, neg_id)`, it computes $\nabla_h (z_{\mathrm{pos}}(h) - z_{\mathrm{neg}}(h))$, the steepest hidden-layer direction increasing that logit difference, and checks whether $u$ aligns with it.
  - *Finite-step accuracy (`QBR`):* At finite step sizes (`eval_rel_steps`, specified as fractions of $\|h\|$), it reports the quadratic breakdown ratio `QBR`. This is defined as the ratio of the actual measured KL divergence and its second-order Taylor approximation $\frac{1}{2}\alpha^2 \sum_t p_t (a_t - \bar{a})^2$. Values near `1` mean the second-order approximation holds at that step size, while values above `2` mean higher-order nonlinearities dominate.
- **`quiet_wrap(auditor, state, vector, ...)`:** Rotates a steering vector $v$ slightly to reduce unwanted next-token probability changes on a given prompt. Writing the second-order KL coefficient above as $u^\top F(h) u$ defines the Fisher information matrix $F(h)$ of the next-token distribution with respect to $h$. `quiet_wrap` computes the damped direction $(F(h) + \eta \lambda_{\max} I)^{-1} v$, where $\lambda_{\max}$ is the largest eigenvalue of $F(h)$ and damping $\eta > 0$ (typically `0.1`–`0.3`) trades off staying close to $v$ against reducing KL. It solves this system with 8 steps of the Lanczos algorithm using only matrix-vector products $F(h)w$ (each computed from one forward directional derivative and one backward gradient, without forming the full matrix). The resulting unit vector is scaled either to a fixed relative step size (`rel_step`) or to match a target measured KL (`kl_target`), emitting warnings if the step hits `max_rel_step` or `QBR > 2`. Passing `protect_tokens` (for example, `["A", "B"]` on a multiple-choice prompt) removes probability shifts *between* those tokens from $F(h)$, penalizing only probability leaking onto the rest of the vocabulary.
- **`prefix_token_split(auditor, train_prompts, val_prompts, margin_fn)`:** Measures why the task gradient $g(c, h)$ varies across prompts, where $c$ is the cached attention state of earlier prompt tokens and $h$ is the final token's hidden state at `cut_layer`. Letting $\bar{h}$ be the mean final-token state on `train_prompts`, it splits each validation prompt's deviation from the training mean gradient into three additive terms:
  1. *Final-token variation* (`token_share`): $g(c, h) - g(c, \bar{h})$, the change caused by the final token's state $h$ differing from $\bar{h}$.
  2. *Earlier-prefix variation* (`prefix_share`): $g(c, \bar{h}) - \mathrm{mean}_{c' \in \mathrm{train}} g(c', \bar{h})$, the change caused by earlier prompt tokens $c$ altering how downstream layers behave.
  3. *Averaging residual* (`jensen_share`): $\mathrm{mean}_{c' \in \mathrm{train}} g(c', \bar{h}) - \mathrm{mean}_{(c', h') \in \mathrm{train}} g(c', h')$, the difference between evaluating at the mean state $\bar{h}$ versus averaging the gradients (constant across prompts sharing the same readout, so its centered variance share is 0 for a single fixed readout).

  A large `prefix_share` means any static edit applied only at the final token misses much of the cross-prompt variation.

## Install

Requires Python 3.10+, PyTorch, and HuggingFace `transformers`.

```bash
git clone https://github.com/hakav/fisher-audit.git
cd fisher-audit
python -m pip install -e ".[dev]"
```

**Supported model families:** Qwen2 / Qwen2.5, Llama, Mistral, and Gemma2 (including logit softcapping).

**Tested environments:** CPU synthetic unit tests across all four model families, and Apple Metal (`mps`) on `Qwen/Qwen2.5-1.5B-Instruct`. CUDA (`--device cuda`) is supported in code for larger models on GPUs. Full CUDA runs have not yet been benchmarked here.

## Example

Pick a zero-indexed `cut_layer`. Edits are added to the input residual stream of that decoder block at the final prompt token. Load the model in `float32` with `attn_implementation="eager"` so exact forward directional derivatives (`torch.func.jvp`) work cleanly.

The snippet below builds a difference-of-means steering vector (`science - law`) from the bundled `datasets/linguistic_contrasts.json` split, audits it on a held-out prompt, wraps it with `quiet_wrap`, and checks prefix vs. final-token variance with `prefix_token_split`. See [`examples/worked_example.py`](examples/worked_example.py) for the complete runnable script.

```python
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from fisher_audit import FisherAuditor, audit_vector, prefix_token_split, quiet_wrap

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model_name = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.float32, attn_implementation="eager",
).to(device)
auditor = FisherAuditor.from_model(model, tokenizer, cut_layer=20, device=device)

# 1. Build a unit difference-of-means steering vector (science - law)
data = json.loads(Path("datasets/linguistic_contrasts.json").read_text())["families"]["domain"]
sci_states = [auditor.prepare_prompt(r["prompt"]) for r in data["train"] if r["frame_condition"] == "science"]
law_states = [auditor.prepare_prompt(r["prompt"]) for r in data["train"] if r["frame_condition"] == "law"]
v = np.mean([s.h_cut.cpu().double().numpy() for s in sci_states], axis=0) \
  - np.mean([s.h_cut.cpu().double().numpy() for s in law_states], axis=0)
v = v / np.linalg.norm(v)

# 2. Audit affected tokens, task-gradient alignment, and finite-step QBR
prompt = data["val"][0]["prompt"]
task_pair = (
    tokenizer.encode(" charge", add_special_tokens=False)[0],
    tokenizer.encode(" council", add_special_tokens=False)[0],
)
report = audit_vector(auditor, [prompt], v, top_k=5, eta=0.3, task_margins=task_pair)
print(report.summary())

# 3. Rotate v to reduce unwanted KL changes and apply a finite edit
state = auditor.prepare_prompt(prompt)
wrapped = quiet_wrap(auditor, state, vector=v, eta=0.3, rel_step=0.08)
edit = torch.as_tensor(wrapped["edit_vector"], device=state.h_cut.device, dtype=state.h_cut.dtype)
with torch.no_grad():
    edited_logits = auditor.adapter.suffix_logits(state, state.h_cut + edit)

# 4. Check how much task-gradient variation comes from earlier prompt tokens
val_states = [auditor.prepare_prompt(r["prompt"]) for r in data["val"][:4]]
split = prefix_token_split(auditor, sci_states + law_states, val_states, margin_fn=task_pair)
```

Running `python examples/worked_example.py` on `Qwen/Qwen2.5-1.5B-Instruct` produces:

```text
Fisher vector audit on 1 prompt
Cut 20 · full-vocabulary Fisher · damping 0.3
Mean top-10 curvature share 61.9%
Cosine with mean task gradient +0.146
Prompt 1 · colliding tokens ' battery', ' history', ' dangers' · wrapped/base curvature 0.235
```

- **`Mean top-10 curvature share 61.9%`:** 10 out of 151,936 vocabulary tokens account for 61.9% of the second-order KL sum $\sum_t p_t (a_t - \bar{a})^2$, with `' battery'` alone accounting for 40.9%.
- **`wrapped/base curvature 0.235`:** Rotating `v` by less than 8° (`cos = 0.991`) reduces that second-order KL sum to 23.5% of the raw vector's value and reduces `' battery'`'s term to 5.9% of its original value. At an 8% step (`rel_step=0.08`), measured KL drops 4.6x (`0.0226` -> `0.0049` nats); matching the raw 8% edit's KL budget with `kl_target` increases the `' charge' - ' council'` logit-margin shift by 1.30x (`+0.73` -> `+0.96`).
- **`prefix_token_split`:** Across the four held-out prompts sharing that readout, `token_share` is `+51.5%` and `prefix_share` is `+48.5%`.

## Scope (`v0.1.0`)

- Edits the residual stream at the **final prompt token** (`prompt_ids[:, -1]`). Earlier token positions and per-head interventions are not built into `HFSuffixAdapter`.
- Requires `torch.float32` and `attn_implementation="eager"` for exact suffix derivatives.
- `quiet_wrap` relies on the second-order Taylor approximation to KL; for large single-token edits where `QBR > 2`, higher-order nonlinearities dominate and `quiet_wrap` emits a warning.

## Tests & Benchmarks

Run the CPU unit tests (~3 seconds, zero model downloads):

```bash
python -m pytest -v tests/test_operators_synthetic.py
```

Run the frozen sycophancy, token-entanglement, and prefix-vs-token replication suites (`--device auto` selects CUDA, then Apple Metal, then CPU):

```bash
export HF_HOME=/tmp/hf_cache

# Fast 2-prompt smoke check
python scripts/run_replication.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device auto \
  --quick-smoke \
  --output-dir results/smoke

# Full replication (e.g. 7B model on a 48GB+ CUDA GPU)
python scripts/run_replication.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --device cuda \
  --dtype float32 \
  --output-dir results/qwen2.5_7b
```

Use `--suites sycophancy,entanglement,prefix_token` to run a subset. Optional regression checks against local archived 1.5B runs live in `tests/test_qwen15b_parity.py` (automatically skipped if local archives are absent).

## License

MIT
