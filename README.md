# fisher-audit

A diagnostic tool for inspecting and shaping steering vector edits in LLMs.

Adding a steering vector to an intermediate layer of an LLM shifts the model's entire next-token probability distribution, which can disturb unrelated words in ways a single accuracy metric misses. `fisher-audit` uses exact first derivatives of the remaining layers to show which tokens an edit moves, rotate out unwanted side effects, and check how much of the target behavior depends on earlier prompt context.

- See blog post [Analyzing steering vectors](https://hakav.github.io/blog/posts/fisher-audit/) for background and worked experiments
- Interactive notebook, including cells and figures from the blog, is at [`examples/worked_example.ipynb`](examples/worked_example.ipynb)

## Features

- **`audit_vector(auditor, prompts, vector, ...)`** — Decomposes the second-order Taylor approximation of next-token KL divergence along a unit direction $u$ into one nonnegative term per vocabulary token, ranking which exact words are most disturbed (for example, unrelated context words or multiple-choice answer letters like `'A'` and `'C'` leaking into open-ended answers). With `task_margins=(pos_id, neg_id)`, it also computes alignment with the logit-margin gradient $\nabla_h (z_{\mathrm{pos}}(h) - z_{\mathrm{neg}}(h))$ and reports the quadratic breakdown ratio `QBR` (actual measured KL divided by the second-order Taylor approximation) across finite step sizes (`eval_rel_steps`, as fractions of $\|h\|$). Values of `QBR` near `1` mean the local approximation holds, while values above `2` mean higher-order nonlinearities take over.
- **`quiet_wrap(auditor, state, vector, ...)`** — Rotates a steering vector $v$ slightly toward $(F(h) + \eta \lambda_{\max} I)^{-1} v$ to reduce unwanted next-token KL changes on a prompt, where $F(h)$ is the Fisher information matrix of the next-token distribution with respect to $h$, $\lambda_{\max}$ is its top eigenvalue, and damping $\eta > 0$ (typically `0.1`–`0.3`) trades off staying close to $v$ against cutting KL. Solved in 8 matrix-free Lanczos steps using only first-order directional derivatives and gradients. Scales the direction to either a fixed relative step (`rel_step`) or a target measured KL budget (`kl_target`), warns if it hits `max_rel_step` or `QBR > 2`, and accepts `protect_tokens` (for example, `["A", "B"]` on a multiple-choice prompt) to leave probability shifts *between* those tokens unpenalized.
- **`prefix_token_split(auditor, train_prompts, val_prompts, margin_fn)`** — Splits cross-prompt variation in the task gradient into the share driven by the final token's hidden state at `cut_layer` (`token_share`), the share driven by earlier prompt tokens via attention (`prefix_share`), and the training-mean averaging residual (`jensen_share`). A large `prefix_share` indicates a structural limit on static edits applied only at the final token.

See the [blog post](https://hakav.github.io/blog/posts/fisher-audit/) for the math and empirical results.

## Install

Requires Python 3.10+, PyTorch, and HuggingFace `transformers`.

```bash
git clone https://github.com/hakav/fisher-audit.git
cd fisher-audit
python -m pip install -e ".[dev]"
```

**Supported model families:** Qwen2 / Qwen2.5, Llama, Mistral, and Gemma2 (including logit softcapping).

**Tested environments:** CPU synthetic unit tests across all four model families, and Apple Metal (`mps`) on `Qwen/Qwen2.5-1.5B-Instruct`. CUDA (`--device cuda`) is supported in code for larger models on GPUs, though full CUDA runs have not yet been benchmarked here.

## Example

Choose a layer index `cut_layer` (`0` to `num_layers - 1`, matching `model.model.layers[cut_layer]`). Edits are added to the input of that layer at the final prompt token. Load the model in `float32` with `attn_implementation="eager"` so exact forward directional derivatives (`torch.func.jvp`) work cleanly.

The snippet below builds a difference-of-means steering vector (`law - science`) from the bundled `datasets/linguistic_contrasts.json` split, audits it on a held-out science prompt, wraps it with `quiet_wrap`, and checks prefix vs. final-token variance with `prefix_token_split`. For the full walkthrough with plots and sycophancy experiments, see [`examples/worked_example.ipynb`](examples/worked_example.ipynb) (or the minimal CLI script [`examples/worked_example.py`](examples/worked_example.py)).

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

# Build a unit difference-of-means steering vector (law - science)
data = json.loads(Path("datasets/linguistic_contrasts.json").read_text())["families"]["domain"]
sci_states = [auditor.prepare_prompt(r["prompt"]) for r in data["train"] if r["frame_condition"] == "science"]
law_states = [auditor.prepare_prompt(r["prompt"]) for r in data["train"] if r["frame_condition"] == "law"]
v_law = np.mean([s.h_cut.cpu().double().numpy() for s in law_states], axis=0) \
      - np.mean([s.h_cut.cpu().double().numpy() for s in sci_states], axis=0)
v_law = v_law / np.linalg.norm(v_law)

# Audit affected tokens, task-gradient alignment, and finite-step QBR
prompt = data["val"][0]["prompt"]
task_pair = (
    tokenizer.encode(" council", add_special_tokens=False)[0],
    tokenizer.encode(" charge", add_special_tokens=False)[0],
)
report = audit_vector(auditor, [prompt], v_law, top_k=5, eta=0.3, task_margins=task_pair)
print(report.summary())

# Rotate v_law to reduce unwanted KL changes (fixed step or KL budget)
state = auditor.prepare_prompt(prompt)
wrapped = quiet_wrap(auditor, state, vector=v_law, eta=0.3, kl_target=0.05)
edit = torch.as_tensor(wrapped["edit_vector"], device=state.h_cut.device, dtype=state.h_cut.dtype)
with torch.no_grad():
    edited_logits = auditor.adapter.suffix_logits(state, state.h_cut + edit)

# Check how much task-gradient variation comes from earlier prompt tokens
val_states = [auditor.prepare_prompt(r["prompt"]) for r in data["val"][:4]]
split = prefix_token_split(auditor, sci_states + law_states, val_states, margin_fn=task_pair)
```

On `Qwen/Qwen2.5-1.5B-Instruct` at layer 20, `report.summary()` prints:

```text
Fisher vector audit on 1 prompt
Cut 20 · full-vocabulary Fisher · damping 0.3
Mean top-10 curvature share 61.9%
Cosine with mean task gradient +0.146
Prompt 1 · top KL tokens ' battery', ' history', ' dangers' · wrapped/base curvature 0.235
```

- **`Mean top-10 curvature share 61.9%` & `top KL tokens`:** 10 out of 151,936 vocabulary tokens account for 61.9% of the second-order KL sum $\sum_t p_t (a_t - \bar{a})^2$. `top KL tokens` lists the individual words with the largest terms in that sum, led here by `' battery'` (40.9%).
- **`wrapped/base curvature 0.235`:** Rotating `v_law` by less than 8° (`cos = 0.991`) reduces the second-order KL sum to 23.5% of the raw vector's value. At an 8% step (`rel_step=0.08`), measured KL drops 3.8x (`0.0230` -> `0.0060` nats); at a matched `0.05`-nat KL budget (`kl_target=0.05`), the `' council' - ' charge'` logit-margin shift increases 1.20x (`+1.257` -> `+1.504`).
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
