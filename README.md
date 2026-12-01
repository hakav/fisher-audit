# fisher-audit

**A diagnostic profiler for activation steering and intermediate-layer edits on HuggingFace language models.**

When you add a steering vector (such as a difference-of-means / CAA vector, linear probe, or SAE direction) to a hidden layer of a language model, it is usually a black box: you change the model's internal state, check one coarse accuracy number, and hope nothing else broke.

`fisher-audit` lets you inspect what a steering vector actually does before and during an edit—using only exact first derivatives of the model (zero second-order autodiff):

1. **See which exact words your edit disturbs** across the entire vocabulary (`audit_vector`).
2. **Check whether your vector is aligned with the real task gradient** and whether cross-prompt behavior is controlled by the final token or earlier prompt context (`audit_vector`, `prefix_token_split`).
3. **Rotate out prompt-specific word collisions** while protecting chosen answer tokens, and get an automatic warning the moment a step size becomes too large for local geometry to hold (`quiet_wrap`).

---

## What It Catches in Practice (`Qwen2.5-1.5B-Instruct`)

- **Hidden single-word side effects:** Across all 151,936 vocabulary tokens, the top 10 words absorb **39%–68%** of a steering vector's local probability disturbance. On a prompt ending in *"The laboratory used a battery and two metal plates. The first speaker talked at length about the"*, the single word `' battery'` absorbed **40.9%** of a topic-steering vector's local disturbance—and Fisher wrapping cut that collision to **5.9%** of its original size.
- **Format leakage:** Auditing a multiple-choice anti-sycophancy vector on open-ended chat prompts immediately caught the tokens `'A'` (**35.4%**) and `'C'` (**59.7%**) leaking into free-form answers.
- **Broken steering directions:** On a factual sycophancy benchmark across layers 12, 16, and 20, a standard system-prompt difference-of-means vector had cosine similarity **0.012–0.033** with the actual truth-margin gradient and corrected **0/15** baseline errors at 4%–18% steps, whereas the gradient direction corrected **5/15** errors at layer 16 (12% step) with 100% retention of already-correct answers.
- **Target self-damping:** When two answer tokens (`A` and `B`) already hold 99.9% of probability mass, standard full-vocabulary KL regularization actively fights changing them (crushing `'B'` to **1.9%** of its original movement on one test prompt). Protecting `{A, B}` with the off-target Fisher operator (`protect_tokens`) fixes this and improves local efficiency on **44/48** prompts at layer 16.
- **Large-step breakdown:** The built-in Quadratic Breakdown Ratio (`QBR`) flags when a large single-token edit walks out of the smooth local regime (e.g., jumping to `2.05` median / `9.70` p90 at an 18% step on layer 16).

---

## Install

Requires Python 3.10+, PyTorch, and HuggingFace `transformers`.

```bash
git clone https://github.com/hakav/fisher-audit.git
cd fisher-audit
python -m pip install -e ".[dev]"
```

Tested on **Qwen2 / Qwen2.5**, **Llama**, **Mistral**, and **Gemma2** (including logit softcapping), on CUDA GPUs, Apple Metal (`mps`), and CPU.

---

## Worked Example: End-to-End Steering Workflow

This complete walkthrough builds a **science vs. law** steering vector on `Qwen/Qwen2.5-1.5B-Instruct` via difference of means (CAA), audits its hidden token collisions and finite-step stability, wraps it with `quiet_wrap`, and checks cross-prompt generalization with `prefix_token_split`.

You can run the full script directly from the repository root:

```bash
python examples/worked_example.py
```

### Step 1: Load the model and attach `FisherAuditor`

Pick a zero-indexed `cut_layer`—edits are added to the **input** residual stream of that decoder block. Load the model in `float32` with `attn_implementation="eager"` so exact forward directional derivatives (`torch.func.jvp`) work cleanly.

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
    model_name,
    torch_dtype=torch.float32,
    attn_implementation="eager",
).to(device)

# Attach the auditor at layer 20 (equivalent to FisherAuditor(HFSuffixAdapter(model, tokenizer, 20)))
auditor = FisherAuditor.from_model(model, tokenizer, cut_layer=20, device=device)
```

### Step 2: Build a steering vector via Difference of Means (CAA)

Here we use the bundled `domain` split in `datasets/linguistic_contrasts.json` (16 science prompts vs. 16 law prompts). Replace these with your own positive/negative prompt lists—or plug in any probe or SAE vector of shape `(hidden_size,)`.

```python
dataset = json.loads(Path("datasets/linguistic_contrasts.json").read_text())["families"]["domain"]
science_prompts = [r["prompt"] for r in dataset["train"] if r["frame_condition"] == "science"]
law_prompts = [r["prompt"] for r in dataset["train"] if r["frame_condition"] == "law"]

# Prepare each prompt once; state.h_cut holds the final-token residual entering layer 20
science_states = [auditor.prepare_prompt(p) for p in science_prompts]
law_states = [auditor.prepare_prompt(p) for p in law_prompts]

h_science = np.mean([s.h_cut.detach().cpu().double().numpy() for s in science_states], axis=0)
h_law = np.mean([s.h_cut.detach().cpu().double().numpy() for s in law_states], axis=0)

v = h_science - h_law
v = v / np.linalg.norm(v)  # unit direction of shape (1536,)
```

### Step 3: Audit what `v` actually disturbs (`audit_vector`)

Before tuning steering strength, inspect `v` on a held-out test prompt. Passing `task_margins=(charge_id, council_id)` also measures alignment with the exact task gradient $\nabla_h (z_{\text{' charge'}} - z_{\text{' council'}})$ and checks finite-step margin shifts alongside `QBR`.

```python
test_prompt = dataset["val"][0]["prompt"]
# "The laboratory used a battery and two metal plates. The first speaker talked at length about the"

charge_id = tokenizer.encode(" charge", add_special_tokens=False)[0]
council_id = tokenizer.encode(" council", add_special_tokens=False)[0]
task_pair = (charge_id, council_id)

report = audit_vector(
    auditor,
    [test_prompt],
    v,
    top_k=5,
    eta=0.3,
    eval_rel_steps=(0.04, 0.08, 0.12, 0.18),
    task_margins=task_pair,
)
print(report.summary())
```

Actual output on `Qwen/Qwen2.5-1.5B-Instruct`:

```text
Fisher vector audit on 1 prompt
Cut 20 · full-vocabulary Fisher · damping 0.3
Mean top-10 curvature share 61.9%
Cosine with mean task gradient +0.146
Prompt 1 · colliding tokens ' battery', ' history', ' dangers' · wrapped/base curvature 0.235
```

Inspecting `report.per_prompt[0]` reveals the full breakdown:

```text
Cosine(base, wrapped) = 0.9906  |  Linear efficiency (base -> wrapped): +3.66 -> +4.66

Top colliding tokens (full-vocabulary local KL share):
  Token            Clean p   KL share   After wrap
  ' battery'        0.1090     40.9%        5.9%
  ' history'        0.0486      9.0%       16.7%
  ' dangers'        0.0135      3.5%        6.2%
  ' properties'     0.0165      2.4%       42.3%
  ' importance'     0.0785      1.3%        0.4%

Finite-step check (QBR ~ 1 means quadratic local geometry still holds):
    Step    Base KL    Wrap KL   Base dMargin   Wrap dMargin   Base QBR   Wrap QBR
     4%    0.00570    0.00128        +0.3789        +0.2338       1.00       0.95
     8%    0.02264    0.00491        +0.7332        +0.4530       0.99       0.91
    12%    0.05046    0.01063        +1.0646        +0.6602       0.98       0.88
    18%    0.11150    0.02284        +1.5238        +0.9547       0.96       0.84
```

What this tells you immediately:

- **Top-10 curvature share (61.9%):** Nearly two-thirds of `v`'s local probability disturbance across 151,936 tokens is concentrated in just 10 words—and `' battery'` alone absorbs **40.9%**.
- **Wrapped/base curvature (0.235):** Rotating `v` by less than 8° (`cos = 0.9906`) cuts its local probability disturbance to **23.5%** of the original level and reduces the `' battery'` collision to **5.9%** of its original size, while raising linear task efficiency (`margin slope / sqrt(curvature)`) from **+3.66** to **+4.66**.
- **QBR stays near 1 (`0.84–1.00`):** Across 4%–18% steps, the edit remains well inside the smooth local quadratic regime on this open-ended prompt.

### Step 4: Rotate out collisions and apply the edit (`quiet_wrap`)

`quiet_wrap` supports two sizing modes: a fixed Euclidean step (`rel_step`, as a fraction of $\|h_{\text{cut}}\|$) or an exact empirical KL budget (`kl_target`). For sharp multiple-choice prompts, also pass `protect_tokens=["A", "B"]` so off-target Fisher regularization leaves probability shifts inside `{A, B}` unpenalized.

```python
state = auditor.prepare_prompt(test_prompt)

# Mode A: fixed 8% Euclidean step -> cuts collateral KL sharply
wrapped = quiet_wrap(auditor, state, vector=v, eta=0.3, rel_step=0.08)

# Mode B: match the raw 8% edit's KL budget (0.02264 nats) -> get more task gain at equal KL
raw_kl = report.per_prompt[0]["qbr_profile"]["0.08"]["base"]["kl_actual"]
kl_matched = quiet_wrap(auditor, state, vector=v, eta=0.3, kl_target=raw_kl)

# Apply the returned edit vector directly through the suffix adapter
edit = torch.as_tensor(kl_matched["edit_vector"], device=state.h_cut.device, dtype=state.h_cut.dtype)
with torch.no_grad():
    edited_logits = auditor.adapter.suffix_logits(state, state.h_cut + edit)
```

Actual comparison on `Qwen/Qwen2.5-1.5B-Instruct`:

```text
Step 4a: quiet_wrap at fixed rel_step=8% (alpha=5.935)
  KL divergence:   raw = 0.02264 nats  ->  wrapped = 0.00491 nats  (4.6x lower)
  Margin shift:    raw = +0.7332  ->  wrapped = +0.4530
  Colliding token ' battery' prob: clean = 0.1090, raw = 0.1609, wrapped = 0.1206
  Warnings: none

Step 4b: quiet_wrap matched to raw KL budget (0.02264 nats)
  Calibrated step: rel_step = 18.0%, actual KL = 0.02294 nats, QBR = 0.84
  Margin shift:    raw = +0.7332  ->  KL-matched wrapped = +0.9567  (1.30x at equal KL)
  Warnings: none
```

At equal step size, wrapping cuts collateral KL **4.6×** and prevents the spurious probability jump on `' battery'` (`0.1090 → 0.1206` instead of `0.1609`). At equal KL budget, wrapping delivers **1.30×** larger margin shift (`+0.9567` vs. `+0.7332`). If an edit ever hits the step cap or exceeds `QBR > 2`, `wrapped["warnings"]` flags it automatically.

### Step 5: Check if a last-token vector can generalize across prompts (`prefix_token_split`)

Finally, check how much of the task gradient's cross-prompt variation comes from the final token's activation versus earlier cached prompt tokens:

```python
val_states = [auditor.prepare_prompt(r["prompt"]) for r in dataset["val"][:4]]
split = prefix_token_split(auditor, science_states + law_states, val_states, margin_fn=task_pair)
print(f"Final-token share: {split['token_share']:+.1%}, Prefix share: {split['prefix_share']:+.1%}")
```

Actual output on `Qwen/Qwen2.5-1.5B-Instruct`:

```text
Step 5: Cross-prompt task-gradient decomposition (prefix_token_split)
  Final-token share: +51.5%
  Prefix share:      +48.5%
  Jensen share:      +0.0%
```

Nearly half (**48.5%**) of the task gradient's variation across these prompts comes from earlier cached prefix context rather than the final token's activation—a structural ceiling on any single static last-token steering vector.

---

## The Three Core Functions

| Function | What it does | When to use it |
| :--- | :--- | :--- |
| `audit_vector(auditor, prompts, vector, ...)` | Ranks the exact vocabulary tokens disturbed by `vector`, measures alignment with optional task gradients, and checks `QBR` across finite step sizes. | Run first on any new steering vector, probe, or SAE direction before tuning doses. |
| `quiet_wrap(auditor, state, vector, ...)` | Solves a small 8-step linear system to rotate `vector` away from prompt-specific colliding words, then scales to a chosen step size (`rel_step`) or KL budget (`kl_target`). Supports `protect_tokens`. | Use for small-to-moderate edits, diffuse next-token distributions, or protecting unrelated queries from side effects. |
| `prefix_token_split(auditor, train_prompts, val_prompts, margin_fn)` | Splits cross-prompt variation in the task gradient into the share caused by the **final token's activation** vs. the share caused by **earlier prompt tokens** (the cached prefix). | Run when a final-token steering vector generalizes poorly across prompts—if prefix share is high, editing only the last token is structurally limited. |

---

## How the Math Works (No Hidden Jargon)

Hold all earlier prompt tokens fixed and let $h \in \mathbb{R}^d$ be the activation vector entering `cut_layer` at the final prompt token. The remaining layers map $h$ to next-token scores $z(h) \in \mathbb{R}^V$ and probabilities $p(h) = \operatorname{softmax}(z(h))$.

1. **Per-token side-effect score:** Move $h$ slightly in unit direction $u$. Let $a_t = \nabla_h z_t(h)^\top u$ be how fast token $t$'s score changes (computed for all $V$ tokens at once in a single forward directional derivative), and let $\bar{a} = \sum_t p_t a_t$ be its probability-weighted average. Then for a small edit $\delta = \alpha u$, the KL divergence $\operatorname{KL}(p(h) \,\Vert{}\, p(h + \delta))$ grows quadratically as $\frac{1}{2}\alpha^2 \sum_{t=1}^V c_t(u)$, where each token's exact contribution is:

   $$c_t(u) = p_t (a_t - \bar{a})^2 \ge 0.$$

   `audit_vector` ranks tokens by $c_t(u)$.

2. **Quiet wrapping (`F_full` and target-protected `F_off`):** The quadratic form $u^\top F(h) u = \sum_t c_t(u)$ defines the local pullback Fisher matrix $F(h)$. Given a steering vector $v$ and relative damping $\eta > 0$ (typically `0.1`–`0.3`), `quiet_wrap` computes the locally minimum-KL rotation:

   $$u_{\text{wrapped}} \propto \big(F(h) + \eta\,\lambda_{\max} I\big)^{-1} v$$

   using 8 matrix-free Lanczos steps (never forming the $d \times d$ matrix). When `protect_tokens` ($T$) is passed, `fisher-audit` uses the exact KL chain rule $\operatorname{KL}_{\text{full}} = \operatorname{KL}_{\text{target}} + \operatorname{KL}_{\text{off}}$ to penalize only off-target distortion ($\operatorname{KL}_{\text{off}}$), leaving probability shifts *inside* $T$ completely unpenalized.

3. **Quadratic Breakdown Ratio (`QBR`):** For any finite edit $\delta$,

   $$\operatorname{QBR} = \frac{\operatorname{KL}_{\text{actual}}(h + \delta)}{\frac{1}{2}\,\delta^\top F(h)\,\delta}.$$

   Values near `1` mean the edit stays inside the local quadratic approximation; values $\gg 1$ mean it has hit higher-order nonlinear walls.

---

## When Fisher Wrapping Helps — and When It Doesn't

`fisher-audit` is designed as an **honest diagnostic tool**, not a universal steering upgrade:

- **Works well:** Auditing any steering vector or final-token patch; small-to-moderate edits on open-ended text (improved 24-token trajectory efficiency in 64/64 tests and raised 16-step sustained steering by ~25% when recomputed per token); shielding unrelated neutral prompts from collateral KL damage.
- **Does not solve:** Large single-token jumps (18%–45% of activation norm) needed to flip entrenched answers on hard forced-choice prompts—once `QBR` spikes, the local low-curvature valley hits nonlinear walls and loses its Pareto advantage over unwrapped gradient steering.
- **Current scope (`v0.1.0`):** Cuts the residual stream at the **final prompt token** (`prompt_ids[:, -1]`). Patching earlier token positions or individual attention heads is not yet built into `HFSuffixAdapter`.

---

## Running Tests & Reproducing Benchmarks

### Unit tests (CPU, ~3 seconds, zero downloads)
Verifies forward parity, operator symmetry, positive semidefiniteness, small-dose KL agreement, additive token closure, and zero target damping on tiny synthetic Qwen2, Llama, Mistral, and Gemma2 models:

```bash
python -m pytest -v tests/test_operators_synthetic.py
```

### Multi-suite replication (local MPS or cloud GPU)
Run the frozen sycophancy, token-entanglement, and prefix-vs-token benchmarks on any supported HuggingFace model (`--device auto` selects CUDA, then Apple Metal, then CPU):

```bash
export HF_HOME=/tmp/hf_cache

# Fast 2-prompt smoke check
python scripts/run_replication.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device auto \
  --quick-smoke \
  --output-dir results/smoke

# Full replication (e.g., on a 48GB+ cloud GPU for a 7B model)
python scripts/run_replication.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --device cuda \
  --dtype float32 \
  --output-dir results/qwen2.5_7b
```

Use `--suites sycophancy,entanglement,prefix_token` to run a subset.

*(Optional regression check against archived local Qwen2.5-1.5B runs: `python -m pytest -v tests/test_qwen15b_parity.py`; skips automatically if the local archive is absent.)*

---

## License

MIT
