#!/bin/bash
# retry a Kaggle kernel push every 10 min until the GPU session cap frees up
export KAGGLE_CONFIG_DIR=~/.kaggle KAGGLE_API_TOKEN="$(cat ~/.kaggle/kaggle_api_token)"
dir=$1
for i in $(seq 1 72); do
  out=$(~/.kaggle/cli-venv/bin/kaggle kernels push -p "$dir" 2>&1 | grep -v "outdated")
  echo "$(date -Is) try $i: $out"
  echo "$out" | grep -qi "error" || { echo "PUSHED"; exit 0; }
  sleep 600
done
echo "GAVE UP"
