#!/bin/bash
# Frontier open-weight comparison on the held-out set via OpenRouter. Needs OPENROUTER_API_KEY in the environment.
# usage: scripts/frontier_openrouter.sh [smoke|full] [models comma-sep]   default models: z-ai/glm-5.3,xiaomi/mimo-v2.6-flash
#   smoke: 2 prompts per (model, think, kind), max_cost $0.25 per run  -> read the replies before 'full'
#   full : whole set (52 ID + 43 FIX), max_cost $1.50 per run; resumable by id (re-run the same command to continue)
# Priced 2026-11-06 (OpenRouter list): glm-5.3 $0.07/M in $1.40/M out; mimo-v2.6-flash $0.14/$0.28.
# Estimated full set: glm-5.3 ~$0.3 no-think / ~$1.2 thinking; mimo-flash ~$0.2 / ~$0.4.
cd /mnt/store1/wsp; mode=${1:-smoke}; models=${2:-z-ai/glm-5.3,xiaomi/mimo-v2.6-flash}
[ -n "$OPENROUTER_API_KEY" ] || { echo "OPENROUTER_API_KEY not set"; exit 1; }
export PYTHONPATH=/mnt/store1/wsp CRASH_RISK_ACK=1
if [ "$mode" = smoke ]; then lim="--limit 2"; cap=0.25; else lim=""; cap=1.50; fi
for m in ${models//,/ }; do for think in 0 1; do for k in id fix; do
  mt=$([ $think = 1 ] && echo 16384 || echo 3072)
  tag=$(echo "$m" | tr '/.' '__')
  echo "== $(date -Is) $m think$think $k ($mode)"
  ~/venvs/d1ft-cpu/bin/python -m wsp.llama_eval --api_model "$m" --prompts data/sets/p16_heldout_${k}.jsonl \
     --out results/baselines/p16_heldout_${tag}_think${think}_${k}${mode:+_$mode}.jsonl --max_tokens $mt --think $think \
     --max_cost $cap $lim 2>&1 | grep -v -i warn
done; done; done
echo "FRONTIER $mode DONE $(date -Is)"
