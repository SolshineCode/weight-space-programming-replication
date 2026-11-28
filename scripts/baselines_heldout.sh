#!/bin/bash
# zero-shot baselines on a held-out set, one GPU at a time.
# usage: [MT0=1024] [LIM0=0] scripts/baselines_heldout.sh <pool> <split> <gpu 0|1> <models comma-sep> <think_limit>
#   MT0 = token budget for no-thinking runs, LIM0 = prompt limit for them (0 = whole set)
#   no-thinking runs use the full set; thinking runs use the first <think_limit> prompts (6144 token budget).
cd /mnt/store1/wsp; pool=$1; split=$2; gpu=$3; models=$4; tl=${5:-16}
export CRASH_RISK_ACK=1 PYTHONPATH=/mnt/store1/wsp HF_HUB_DISABLE_XET=1
port=$((8111 + gpu))
for think in 0 1; do for m in ${models//,/ }; do for k in id fix; do
  if [ $think = 1 ]; then mt=6144; lim="--limit $tl"; else mt=${MT0:-1024}; lim=$([ "${LIM0:-0}" = 0 ] && echo "" || echo "--limit $LIM0"); fi
  echo "== $(date -Is) gpu$gpu $m think$think $k"
  ~/bin/gpu${gpu}run ~/venvs/d1ft-cpu/bin/python -m wsp.llama_eval --gguf models/gguf/${m}-Q8_0.gguf \
     --prompts data/sets/${pool}_${split}_${k}.jsonl --out results/baselines/${pool}_${split}_${m,,}_think${think}_${k}.jsonl \
     --ctx 20480 --max_tokens $mt --think $think --port $port $lim 2>&1 | grep -v -i warn
done; done; done
echo "HELDOUT BASELINES DONE gpu$gpu $(date -Is)"
