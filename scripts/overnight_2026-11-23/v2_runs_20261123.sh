#!/bin/bash
# Bias prompt-v2 editor reruns (bias/README.md addendum 22 Nov). Start 00:22 23 Nov inside reservation 65d9b705, continue into 6d5b27e6.
target=$(date -d "2026-11-23 00:22" +%s); now=$(date +%s); [ $now -lt $target ] && sleep $((target-now))
cd /mnt/store1/wsp/exp8; L=/dev/shm/wsp_bias/v2_launch.log; mkdir -p /dev/shm/wsp_bias/runs
go() {  # run model device port
  mkdir -p /dev/shm/wsp_bias/runs/$1 && ln -sfn /dev/shm/wsp_bias/runs/$1 ../bias/runs/$1
  FWD_THREADS=2 ~/bin/memcap 48G ./kvenv/bin/python harness.py --run $1 --task bias --device $3 --port $4 --backend claude --model $2 --effort high \
    --budget 10 --max_turns 260 --stop_session 0.85 --stop_week 0.60 --prompt_file task_prompt_v2.txt > /dev/shm/wsp_bias/$1.out 2>&1
  echo "$(date) END $1 exit $?" >> $L; }
echo "$(date) launch" >> $L
go fable52_bias_p10_v2 claude-fable-5-2 gpu0 8153 &
sleep 60; go opus55_bias_p10_v2a claude-opus-5-5 gpu1 8154 &
sleep 60; go opus55_bias_p10_v2b claude-opus-5-5 gpu0 8155 &
wait; echo "$(date) ALL DONE" >> $L
