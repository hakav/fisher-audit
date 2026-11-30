# fisher-audit

A steering vector changes a model's internal state. Fisher Audit shows which
next tokens that edit moves and whether a locally quieter direction still
works at the finite step you intend to use.

- `audit_vector` ranks tokens by their contribution to local distribution
  change and checks the prediction at several edit sizes.
- `quiet_wrap` rotates an edit to reduce local distribution change, then
  applies a chosen step or searches for a KL budget. You can protect
  redistribution within a set of answer tokens.
- `prefix_token_split` measures how much a task gradient varies with the
  earlier context and with the activation at the final prompt token.

## Quickstart

Install with `python -m pip install -e ".[dev]"`. This example uses a prompt
activation as a sample direction. Supply your own residual-width steering
vector for an audit.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from fisher_audit import FisherAuditor, HFSuffixAdapter, audit_vector
name = "Qwen/Qwen2.5-1.5B-Instruct"
auditor = FisherAuditor(HFSuffixAdapter(AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager"), AutoTokenizer.from_pretrained(name), 20))
print(audit_vector(auditor, ["The battery provides"], auditor.prepare_prompt("A battery stores").h_cut).summary())
```

For example, the frozen domain contrast at cut 20 gives a report like this.

```text
Fisher vector audit on 1 prompt
Cut 20 · full-vocabulary Fisher · damping 0.3
Mean top-10 curvature share 61.9%
Prompt 1 · colliding tokens ' battery', ' history', ' dangers' · wrapped/base curvature 0.235
```

The wrapped direction has about 24% of the original direction's local
curvature at equal norm. The detailed report also includes the ratio of
measured KL to predicted KL at each finite step. The wrapper flags ratios
above two and edits that reach the step ceiling.

## Replication

Run from the checkout. The command downloads the checkpoint to the configured
Hugging Face cache on first use and writes JSON and Markdown summaries.

```bash
export HF_HOME=/tmp/hf_cache
python scripts/run_replication.py --model Qwen/Qwen2.5-1.5B-Instruct --device cuda --quick-smoke --output-dir results/smoke
python scripts/run_replication.py --model Qwen/Qwen2.5-1.5B-Instruct --device cuda --output-dir results/qwen
```

Use `--device auto` to prefer CUDA, then Apple Metal, then CPU. CUDA jobs such
as an A100 or L40S use the same commands and the same frozen JSON datasets.
Choose a subset with `--suites sycophancy,entanglement`, or supply a readable
local model snapshot to `--model`. The chat and linguistic contrast suites
require single-token answer continuations in the chosen tokenizer.

## Tests

```bash
python -m pytest -v tests/test_operators_synthetic.py
python -m pytest -v tests/test_qwen15b_parity.py
```

The first command builds tiny Qwen2, Llama, Mistral, and Gemma2 checkpoints
locally. The second uses Apple Metal, the frozen Qwen checkpoint, and optional
reference archives. It skips if those inputs are unavailable. Set
`FISHER_AUDIT_QWEN_SNAPSHOT` to a local snapshot and
`FISHER_AUDIT_ARCHIVE_ROOT` to the directory holding the experiment archives
when using a separate checkout.

The archive comparison uses absolute error for logits, finite margin shifts,
KL, and quadratic ratios. It logs the absolute error for infinitesimal
efficiency as well and gates it on `abs(new - old) / max(1, abs(old))`.
The archive evaluated prompts in batches, while the adapter evaluates each
prompt separately. Small float32 differences in the task slope and curvature
can appear as larger absolute differences in their ratio.

The small-dose self-test averages KL at both signs of a 0.1% residual
edit to cancel the cubic term. It records both one-sided errors as well.

The adapter uses an eager, float32 decoder. Cache and derivative work stays
on the device, with CPU float64 accumulation for Fisher geometry and
distribution statistics. A cut index names the **input** to that
zero-indexed decoder block.
