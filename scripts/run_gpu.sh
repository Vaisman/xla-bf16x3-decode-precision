#!/usr/bin/env bash
# Runs the A/B on GPU with stock jax[cuda12]:
#   for each model and dot mode: DotStrengthReduction ON (default) vs OFF
#   (--xla_disable_hlo_passes=dot-strength-reduction). OFF leaves the dots to the GEMM path (cuBLAS/Triton);
#   ON shows what the pass emits (pre-#52822: BF16-rounded products).
# Also dumps the HLO around the pass once per model to show which dots it rewrites.
# usage: bash run_gpu.sh [WORKDIR] [quick]
set -euo pipefail
W="${1:-$HOME/e2e-bf16}"; QUICK="${2:-}"
cd "$W"; source venv/bin/activate
export HF_HOME="$W/hf" HF_HUB_DISABLE_TELEMETRY=1
N_NEW=128; NLL=512; MODES="ref x3 x6 bf16_f32"; MODELS="gpt2 qwen"
if [ "$QUICK" = quick ]; then N_NEW=16; NLL=64; MODES="ref x3"; fi
OFF="--xla_disable_hlo_passes=dot-strength-reduction"

for m in $MODELS; do
  # 1. which dots does the pass rewrite? (x3, DSR on, dump before/after the pass)
  rm -rf "dumps/$m"; mkdir -p "dumps/$m"
  XLA_FLAGS="--xla_dump_to=dumps/$m --xla_dump_hlo_pass_re=dot-strength-reduction --xla_dump_hlo_as_text" \
    python decode_eval.py --model $m --mode x3 --n-new 4 --nll-tokens 8 --out out/dump-$m.json > out/dump-$m.log 2>&1 \
    || { echo "FAILED: HLO dump run for $m (see out/dump-$m.log)"; exit 1; }
  python - "$m" <<'PY'
import glob, re, sys
m = sys.argv[1]
DOT = re.compile(r" dot\(")
BF16_MUL = re.compile(r"= bf16\[[^]]*\]\S* multiply\(")
files = sorted(glob.glob(f"dumps/{m}/*dot-strength-reduction*.txt"))
print(f"[{m}] dump files around dot-strength-reduction: {len(files)} (modules with dots or multiplies:)")
for f in files:
    s = open(f).read()
    dots, muls, bmuls = len(DOT.findall(s)), s.count(" multiply("), len(BF16_MUL.findall(s))
    if dots or muls:
        print(f"  {f.split('/')[-1][:90]}: dots={dots} multiplies={muls} (bf16: {bmuls})")
PY
  # 2. the runs
  for md in $MODES; do
    for dsr in on off; do
      flags=""; [ $dsr = off ] && flags="$OFF"
      [ $md = ref ] && [ $dsr = off ] && continue      # reference: F32 (HIGHEST) with the pass on; the pass result is F32 multiply+reduce, not exact
      XLA_FLAGS="$flags" python decode_eval.py --model $m --mode $md --n-new $N_NEW --nll-tokens $NLL \
        --out "out/$m-$md-dsr$dsr.json" > "out/$m-$md-dsr$dsr.log" 2>&1 \
        || { echo "FAILED: $m $md dsr=$dsr (see out/$m-$md-dsr$dsr.log)"; exit 1; }
      grep -E "ppl=" "out/$m-$md-dsr$dsr.log" || true
    done
  done
  python compare.py "out/$m-ref-dsron.json" $(ls out/$m-*-dsr*.json | grep -v -- "-ref-") | tee "out/summary-$m.txt"
done

tar czf "$W/results-$(date -u +%Y%m%dT%H%M%SZ).tar.gz" -C "$W" out dumps
echo "done: $W/results-*.tar.gz"
