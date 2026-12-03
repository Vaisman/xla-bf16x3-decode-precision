# BF16x3/x6 dot precision in one-token decoding on XLA:GPU

XLA:GPU's `DotStrengthReduction` rewrites small dots with a vector operand into multiply + reduce. Without
[openxla/xla#52822](https://github.com/openxla/xla/pull/52822) (open) it rounds each BF16 product to BF16 before the
F32 sum, so `BF16_BF16_F32_X3`/`_X6` lose their near-F32 accuracy. In greedy decoding of Qwen2.5-0.5B on an H100,
X3/X6 then have the mean logit error of single-pass BF16 and the generated text changes. With #52822, max |Δlogit|
drops ~300x (X3) and ~12,000x (X6). On Qwen2.5-7B, where the pass rewrites fewer dots, the error is as large and
#52822 removes it the same way (X3: 1.03 → 0.0044).

## Results
H100, JAX 0.12.1, batch-1 greedy decoding, 128 tokens x 4 prompts. Max |Δlogit| vs. an F32 reference; *stock* =
release wheels, *#52822* = XLA with the fix, *pass off* = stock with `dot-strength-reduction` disabled.

| model | algorithm | stock | **#52822** | pass off | stock greedy text |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | X3 | 0.855 | **0.0027** | 0.0020 | diverges |
| Qwen2.5-0.5B | X6 | 0.972 | **0.00008** | 0.00009 | diverges |
| Qwen2.5-7B | X3 | 1.03 | **0.0044** | 0.0018 | diverges |
| Qwen2.5-7B | X6 | 1.02 | **0.00010** | 0.00016 | diverges |
| GPT-2 | X3 | 21.0 | **0.21** | 0.11 | same |
| GPT-2 | X6 | 17.0 | **0.003** | 0.0025 | same |

With #52822 the X3/X6 greedy text of every model matches the reference. Full tables (mean error, perplexity, NLL, BF16,
timings) are under [Full results](#full-results).

Qwen2.5-0.5B, "The capital of France is", end of the greedy continuation:
- `ref` and X3 + #52822 (same tokens): "…It is also the capital of the Île-de-France region. Paris is the largest
  city in France, and the second largest city in the world"
- X3 stock: "…Paris is also the capital of the French department of the Île-de-France, and the second largest in the
  country. Paris is the capital of"

## Details

### Full results

#### Qwen2.5-0.5B
H100, JAX 0.12.1, batch-1 greedy decoding, 128 tokens x 4 prompts. *stock* = release wheels; *#52822* = XLA
with the fix; *pass off* = stock with `dot-strength-reduction` disabled. Errors are vs. an F32 reference.

| algorithm | variant | max / mean \|Δlogit\| | Δ ppl | mean \|ΔNLL\| | diverges (prompt: step) | ms/token |
|---|---|---|---|---|---|---|
| X3 | stock | 0.855 / 0.031 | +0.0171 | 0.0112 | 0: 94, 1: 64 | 2.60 |
| X3 | **#52822** | **0.0027 / 0.00008** | **+0.00002** | **0.000044** | **none** | 2.79 |
| X3 | pass off | 0.0020 / 0.00005 | +0.00005 | 0.000028 | none | 2.79 |
| X6 | stock | 0.972 / 0.031 | −0.0013 | 0.0117 | 0: 94, 1: 64 | 2.84 |
| X6 | **#52822** | **0.00008 / 0.0000026** | **−0.0000002** | **0.000002** | **none** | 2.90 |
| X6 | pass off | 0.00009 / 0.0000023 | −0.000005 | 0.000002 | none | 2.99 |
| BF16 | stock | 0.628 / 0.032 | +0.0223 | 0.0192 | 0: 94 | 2.40 |
| BF16 | #52822 | 0.588 / 0.023 | +0.0265 | 0.0124 | 0: 5 | 2.43 |
| BF16 | pass off | 0.522 / 0.027 | +0.0268 | 0.0140 | 1: 64 | 2.60 |

GPT-2: X3 max |Δlogit| 21.0 → 0.21 (pass off 0.11), X6 17.0 → 0.003; no greedy divergence for X3/X6 even on stock.

#### Qwen2.5-7B
Same setup, second H100 VM (same driver), `data/vm2/`.

| algorithm | variant | max / mean \|Δlogit\| | Δ ppl | mean \|ΔNLL\| | diverges (prompt: step) |
|---|---|---|---|---|---|
| X3 | stock | 1.03 / 0.058 | −0.0040 | 0.0079 | 0: 29 |
| X3 | **#52822** | **0.0044 / 0.00014** | **+0.00002** | **0.000022** | **none** |
| X3 | pass off | 0.0018 / 0.00007 | −0.00001 | 0.000015 | none |
| X6 | stock | 1.02 / 0.059 | −0.0048 | 0.0081 | 0: 29 |
| X6 | **#52822** | **0.00010 / 0.0000035** | **0.0000** | **0.0000012** | **none** |
| X6 | pass off | 0.00016 / 0.0000037 | 0.0000 | 0.0000013 | none |
| BF16 | stock | 1.44 / 0.066 | +0.00008 | 0.0108 | 0: 29 |
| BF16 | #52822 | 0.54 / 0.029 | +0.0029 | 0.0077 | 0: 29, 1: 67 |
| BF16 | pass off | 0.86 / 0.028 | +0.0064 | 0.0081 | 0: 29 |

With #52822 the X3 tokens of all four prompts are identical to the reference.

### What the pass rewrites
A dot with a vector operand (no non-contracting dims) is rewritten if both operands are vectors, if `(M+N)·K < 10M`
(batch dims excluded), or if Triton can't handle it.
In the Qwen decode step that is 216 of 217 dots; only `lm_head` ((151,936+1)·896 ≈ 136M) stays. After the pass the
step has 648 BF16 multiplies (216 X3 dots x 3), none before (`hlo/`, dumped at KV length 19; the measured runs use 513,
where the attention dots are still far under the threshold: (1+513)·64 ≈ 33k). With #52822 they are F32 (from the
patch and its tests; not re-dumped). In the Qwen2.5-7B decode step (dumped the same way on the second VM; the dump
files were not kept) the pass rewrites 112 of 253 dots: per layer the k and v projections ((512+1)·3584 ≈ 1.8M) and
the two attention dots. q/o ((3584+1)·3584 ≈ 12.8M), down ((18944+1)·3584 ≈ 68M), gate/up ((3584+1)·18944 ≈ 68M)
and `lm_head` stay dots; 336 BF16 multiplies (112 x 3). The attention dots keep a vector operand at any batch size when batch and heads
are dot batch dims, as here; linear layers have one only at batch 1.

### Setup
- H100 80GB (sm_90), driver 580.196.07, JAX 0.12.1 (`data/ENV-*.txt`).
- `dsron`: stock `jax[cuda12]` wheels. `dsrfix`: `jax-cuda12-pjrt` built with `--local_xla_path` from XLA
  `97b8433b3ed8` (pinned by JAX 0.12.1) + #52822; clang CUDA, sm_90 only, and without the XLA patch JAX applies to its
  own builds (WSL VMM allocations, openxla/xla#52820). `pr52822-on-97b8433.patch` = the changes of #52822 at
  `4080781` on 97b8433's file paths (since moved to `xla/backends/gpu/hlo/transforms/`). `dsroff`: stock with
  `--xla_disable_hlo_passes=dot-strength-reduction` (the GEMM path; not dumped). Control: `ref` (F32, which the patch
  does not touch) with the self-built wheel matches `ref` with the stock wheel within run-to-run noise (below).
- Plain-JAX GPT-2 small (F32 weights, HF revision `607a30d7`), Qwen2.5-0.5B (BF16 weights upcast to F32, HF
  revision `060db649`) and Qwen2.5-7B (BF16 weights upcast to F32, revision `d1497293`; weights passed to `jit` as
  arguments, not as constants), F32 compute. `ref` = F32
  (`HIGHEST`), `x3`/`x6`/`bf16_f32` = `DotAlgorithmPreset`. The reference runs with the pass on.
- Batch 1, KV cache, 4 prompts x 128 greedy tokens; NLL over 511 tokens (`scripts/nll_text.txt`).

### Metrics
- Metrics (`scripts/compare.py`): |Δlogit| vs. `ref` up to and including the first greedy divergence (max over
  prompts; mean = mean of the per-prompt means, over prefixes of different length); divergence step (0-based);
  Δ perplexity; mean |ΔNLL| = mean over the 511 tokens of |NLL − NLL_ref|. ms/token = median over prompts of each
  prompt's median wall time per one-token step after the first 5 (prompt steps included, as the prompt is also fed
  one token per step; includes copying the logits to the host). One run per configuration.
- Run-to-run noise (stock wheel, two `ref` runs on the second VM): max / mean |Δlogit| 2.4e-5 / 1.5e-6 (Qwen2.5-0.5B),
  3.0e-3 / 5.8e-5 (GPT-2); GPU runs are not bit-reproducible. The self-built wheel's `ref` is within that (2.4e-5,
  2.2e-3). On the second VM, the X3/X6 runs with #52822 reproduce the published tokens; perplexities agree to within 1e-4.

### Notes and limits
- X6 + #52822 has a logit error comparable to the pass-off path; X3 is within ~2-2.5x of it (a different summation
  order is a guess, not checked). For GPT-2, X6 + #52822 (max 0.003) is at the run-to-run noise level.
- Single-pass BF16: the fix lowers the mean logit error ~29% (0.032 → 0.023) and mean |ΔNLL| ~35%, but Δ perplexity
  does not improve and the greedy text is not closer; operand rounding dominates. The step-5 divergence is a near-tie
  (top-2 gap of the reference 0.014, of the BF16 runs ~0.005; from the raw logits, not included).
- `xla_allow_excess_precision` (default on) may let later passes drop the BF16 rounding of operands in the rewritten
  form. Whether operand rounding survives in the rewritten operations was not checked in the final HLO.
- Not a benchmark: Qwen X3 + #52822 is 2.79 vs. 2.60 ms/token, the same as pass off; GPT-2 X3 + #52822 is 1.71 vs.
  1.64 (stock) and 1.54 (pass off). Part may be the self-built wheel. 7B timings are in `data/vm2/table-qwen7b.txt`
  (12-14 ms/token); the 7B runs shared the VM with a build, so they are not compared.
- Limits: one GPU type, three models up to 7B, one run per configuration (plus the noise runs above), default flags. CPU (`data/cpu/`, jaxlib 0.12.1, Qwen, 16 tokens,
  X3 and BF16 with `--xla_allow_excess_precision=false`): X3 and BF16 matched the F32 reference bit for bit in these
  CPU runs (logits checked locally; `data/cpu/` has the tokens and NLL); X6 and TPU not tested.

### Data
- Raw logits (`*.npy`, ~78 MB per Qwen prompt) are not included; `data/dlogit-per-prompt.csv` has the per-prompt
  numbers, `data/runs/*.json` the tokens, NLL and timings, `data/table-*.txt` the `compare.py` output.
- `data/vm2/`: the second VM — Qwen2.5-7B runs and table, the noise runs (`*-ref-dsron-r1/r2`), the self-built `ref`
  control and the repeated #52822 runs; `vm2-dlogit-per-prompt.csv` has the per-prompt numbers for all of them.

### Reproduce
```bash
bash scripts/setup_gpu.sh ~/e2e-bf16                              # stock jax[cuda12]==0.12.1, models
bash ~/e2e-bf16/run_gpu.sh ~/e2e-bf16                             # stock: pass on/off, HLO dumps
bash scripts/build_plugin_with_fix.sh pr52822-on-97b8433.patch    # ~1-1.5 h on 16 cores, needs sudo; checks that
                                                                  # existing ~/jax, ~/xla-fix are the pinned revisions
# fresh venv (a copied venv still points at the old one)
cd ~/e2e-bf16 && python3 -m venv venv-fix && source venv-fix/bin/activate
pip install "jax[cuda12]==0.12.1" safetensors tokenizers
pip install --no-deps --force-reinstall ~/wheels-fix/jax_cuda12_pjrt-*.whl
# Qwen2.5-7B: WITH_7B=1 bash scripts/setup_gpu.sh ... downloads it (~15 GB); then add qwen7b to the model lists
for m in gpt2 qwen; do for md in x3 x6 bf16_f32; do
  HF_HOME=~/e2e-bf16/hf python decode_eval.py --model $m --mode $md --out out/$m-$md-dsrfix.json
done; python compare.py out/$m-ref-dsron.json $(ls out/$m-*-dsr*.json | grep -v -- "-ref-"); done
```

### License
Apache-2.0 (`LICENSE`). The patch is a change to XLA (Apache-2.0). `scripts/nll_text.txt`: the first 6000 characters
of llvm-project's `mlir/docs/Rationale/Rationale.md` (c3cf8a924e2a; Apache-2.0 WITH LLVM-exception), with link
targets and `#` removed. No model weights are included (GPT-2: MIT; Qwen2.5-0.5B, Qwen2.5-7B: Apache-2.0).
