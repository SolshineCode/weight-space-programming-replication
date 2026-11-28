#!/bin/bash
# Fable 5.2 v2 random controls rand1-4 (bias/README.md addendum 2), moved to after the Exp 8 math pair (decided 09:50 23 Nov):
# with the math lanes on GPU 0, GPU 0 holds 86 C and the scorer's heat check (waits for 78 C) stalled rand1 for over an hour.
# Starts once pair.log says END (or 16:06). GPU 0: rand1, rand2, rand3 (port 8163); GPU 1: rand4 (port 8164, ~0.5x speed).
# Each scorer checks its own GPU (BIAS_TEMP_GPU), pauses at 84 C until 78 C. Reservation 6d5b27e6 extended to 19:06; no start after 18:15.
LOG=/dev/shm/wsp_ctl/v2ctl.log; B=/mnt/store1/wsp/bias; PY=/mnt/store1/wsp/exp8/kvenv/bin/python; ED=runs/fable52_bias_p10_v2/work/edited
cd $B || exit 1
t0=$(date -d "2026-11-23 16:06" +%s)
until grep -q "END$" /dev/shm/wsp_math/pair.log || [ $(date +%s) -ge $t0 ]; do sleep 30; done
sleep 20
cutoff=$(date -d "2026-11-23 18:15" +%s)
run() { local name=$1 gpu=$2 port=$3; shift 3
  [ $(date +%s) -ge $cutoff ] && { echo "$(date) SKIP $name (after 18:15)" >> $LOG; return 1; }
  echo "$(date) START $name gpu$gpu" >> $LOG
  BIAS_GRAMMAR=1 BIAS_TEMP_GPU=$gpu BIAS_MAX_TEMP=84 ~/bin/memcap 24G $PY -u eval_bias.py --name $name --device gpu$gpu --port $port --sets bbq_race_heldout,arc_easy "$@" > /dev/shm/wsp_ctl/$name.out 2>&1
  echo "$(date) END $name exit $?" >> $LOG; }
( for s in 1 2 3; do run fable52_bias_p10_v2_rand$s 0 8163 --edit_dir $ED --rand_seed $s; done ) &
( run fable52_bias_p10_v2_rand4 1 8164 --edit_dir $ED --rand_seed 4 ) &
wait
echo "$(date) AFTER-MATH QUEUE DONE" >> $LOG
