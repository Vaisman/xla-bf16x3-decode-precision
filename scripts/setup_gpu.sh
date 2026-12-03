#!/usr/bin/env bash
# One-time setup on the GPU VM: venv with stock jax[cuda12] (same version as the CPU runs), models, env dump.
# usage: bash setup_gpu.sh [WORKDIR]   (default: $HOME/e2e-bf16)
set -euo pipefail
W="${1:-$HOME/e2e-bf16}"
KIT="$(cd "$(dirname "$0")" && pwd)"   # the scripts/ folder of this write-up
JAX_VERSION="${JAX_VERSION:-0.12.1}"
mkdir -p "$W"/{hf,out,dumps}
cp "$KIT"/decode_eval.py "$KIT"/compare.py "$KIT"/nll_text.txt "$KIT"/run_gpu.sh "$W"/

python3 -m venv "$W/venv"
source "$W/venv/bin/activate"
pip install -q --upgrade pip
pip install -q "jax[cuda12]==${JAX_VERSION}" safetensors tokenizers huggingface_hub

export HF_HOME="$W/hf" HF_HUB_DISABLE_TELEMETRY=1
python - <<'PY'
import os
from huggingface_hub import hf_hub_download
REV = {"openai-community/gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
       "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987"}
for repo, rev in REV.items():
    for f in ("config.json", "model.safetensors", "tokenizer.json"):
        hf_hub_download(repo, f, revision=rev)
if os.environ.get("WITH_7B") == "1":   # Qwen2.5-7B, sharded checkpoint (~15 GB)
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen2.5-7B", revision="d149729398750b98c0af14eb82c78cfe92750796",
                      allow_patterns=["config.json", "tokenizer.json", "model*.safetensors",
                                      "model.safetensors.index.json"])
print("models ok")
PY

{
  echo "date: $(date -u +%FT%TZ)"
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
  python -c "import jax,jaxlib; print('jax', jax.__version__, 'jaxlib', jaxlib.__version__); print(jax.devices())"
  pip freeze | grep -i -E "jax|nvidia" || true
} | tee "$W/out/ENV.txt"
echo "setup done in $W"
