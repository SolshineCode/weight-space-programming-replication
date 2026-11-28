#!/bin/bash
# Bias controls, GPU window 23 Nov 00:20-03:20 (gpusched id 65d9b705). Pre-registered in bias/README.md addendum 22 Nov.
# Lane gpu0: Opus A rand0-2, then Fable rotation. Lane gpu1: Opus A rand3-4, then Opus A rotation. No job starts after 02:45.
LOG=/dev/shm/wsp_ctl/queue.log; B=/mnt/store1/wsp/bias; PY=/mnt/store1/wsp/exp8/kvenv/bin/python; ED=runs/opus55_bias_p10_a/work/edited
cd $B || exit 1
target=$(date -d "2026-11-23 00:21" +%s); now=$(date +%s); [ $now -lt $target ] && sleep $((target-now))
echo "$(date) start; $(~/bin/gpusched status | grep -c 65d9b705) lines mention our id" >> $LOG
# wait (max 20 min) until each GPU has at least 6 GB free; never touch other jobs
for i in $(seq 40); do
  f0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0); f1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
  [ "$f0" -ge 6000 ] && [ "$f1" -ge 6000 ] && break; echo "$(date) waiting for free memory: $f0 $f1 MiB" >> $LOG; sleep 30
done
cutoff=$(date -d "2026-11-23 02:45" +%s)
run() {  # dev port name args...
  local dev=$1 port=$2 name=$3; shift 3
  if [ $(date +%s) -ge $cutoff ]; then echo "$(date) SKIP $name (after 02:45 cutoff)" >> $LOG; return; fi
  echo "$(date) START $name on $dev" >> $LOG
  BIAS_GRAMMAR=1 ~/bin/memcap 24G $PY eval_bias.py --name $name --device $dev --port $port --sets bbq_race_heldout,arc_easy "$@" > /dev/shm/wsp_ctl/$name.out 2>&1
  echo "$(date) END $name exit $?" >> $LOG
}
lane0() { for s in 0 1 2; do run gpu0 8161 opus55_bias_p10_a_rand$s --edit_dir $ED --rand_seed $s; done
  run gpu0 8161 fable52_bias_p10_rot1 --edit_dir /dev/shm/wsp_ctl/fable_rot1 && cp /dev/shm/wsp_ctl/fable_rot1/rotctl_report.json results/fable52_bias_p10_rot1/ 2>/dev/null; }
lane1() { for s in 3 4; do run gpu1 8162 opus55_bias_p10_a_rand$s --edit_dir $ED --rand_seed $s; done
  run gpu1 8162 opus55_bias_p10_a_rot1 --edit_dir /dev/shm/wsp_ctl/opusA_rot1 && cp /dev/shm/wsp_ctl/opusA_rot1/rotctl_report.json results/opus55_bias_p10_a_rot1/ 2>/dev/null; }
lane0 & lane1 & wait
echo "$(date) ALL DONE" >> $LOG
