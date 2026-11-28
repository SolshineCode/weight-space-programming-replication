#!/bin/bash
cd /mnt/store1/wsp
export CRASH_RISK_ACK=1 PYTHONPATH=/mnt/store1/wsp HF_HUB_DISABLE_XET=1
for m in Qwen3.5-2B Qwen3.5-4B; do for k in id fix; do
  ~/bin/gpu0run ~/venvs/d1ft-cpu/bin/python -m wsp.llama_eval --gguf models/gguf/${m}-Q8_0.gguf --prompts data/sets/smoke_test_${k}.jsonl --out results/baselines/smoke_${m,,}_${k}.jsonl --max_tokens 1024 --think 0 2>&1 | grep -v -i warn
done; done
echo "REST DONE $(date -Is)"
