#!/bin/bash
# Pod setup (run in background via the agent): vLLM in a venv (pinned), grader deps, base model. No secrets needed (public model + dataset).
set -x
mkdir -p /work && cd /work
python3 -m pip install -q uv 2>&1 | tail -1
uv venv /work/venv --python 3.11 2>&1 | tail -2 || uv venv /work/venv
uv pip install --python /work/venv/bin/python vllm==0.33.0 math-verify==0.9.0 latex2sympy2_extended datasets huggingface_hub numpy 2>&1 | tail -5
/work/venv/bin/python - <<"PY"
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3.5-0.8B", revision="2fc06364715b967f1860aea9cf38778875588b17", local_dir="/work/base")
print("base model at", p)
from datasets import load_dataset
ds = load_dataset("HuggingFaceH4/MATH-500", split="test"); print("MATH-500", len(ds))
ds.to_json("/work/math500.jsonl")
PY
# 2026-11-17: the repo ships the weights as model.safetensors-00001-of-00001.safetensors plus an index; our code and the local copy use model.safetensors (same bytes)
[ -f /work/base/model.safetensors ] || mv /work/base/model.safetensors-00001-of-00001.safetensors /work/base/model.safetensors; rm -f /work/base/model.safetensors.index.json
sha256sum /work/base/model.safetensors
ls -la /work/base; ls -la /work/base/model.safetensors || { echo SETUP_FAILED base model.safetensors missing; find /work/base -name "*.safetensors*" | head; exit 1; }
/work/venv/bin/python -c "import vllm, torch; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__, torch.cuda.get_device_name(0))"
echo SETUP_DONE
