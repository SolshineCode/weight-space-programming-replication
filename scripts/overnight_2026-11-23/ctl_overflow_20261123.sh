#!/bin/bash
# Overflow of the 23 Nov bias control queue (decided 02:25): lane gpu0 cannot start rand2 or Fable rot1 before its 02:45 cutoff
# (rand1 ends ~02:53). Run them on gpu1 once Opus A rot1 has ended. GPU1 covered by 65d9b705 to 03:20 and 0fa3ac75 03:20-04:05.
# Fable rot1: lane0 can never reach it before 02:45 (it follows rand2), so no double start. rand2: only if lane0 logged SKIP for it.
# No start after 03:20 (keeps clear of the 04:06 math chain).
LOG=/dev/shm/wsp_ctl/queue.log; B=/mnt/store1/wsp/bias; PY=/mnt/store1/wsp/exp8/kvenv/bin/python; ED=runs/opus55_bias_p10_a/work/edited
cd $B || exit 1
until grep -q "END opus55_bias_p10_a_rot1" $LOG; do sleep 20; done
sleep 15   # let the previous server on port 8162 exit
cutoff=$(date -d "2026-11-23 03:20" +%s)
run() { local name=$1; shift
  if [ $(date +%s) -ge $cutoff ]; then echo "$(date) OVERFLOW SKIP $name (after 03:20)" >> $LOG; return 1; fi
  echo "$(date) OVERFLOW START $name on gpu1" >> $LOG
  BIAS_GRAMMAR=1 ~/bin/memcap 24G $PY eval_bias.py --name $name --device gpu1 --port 8162 --sets bbq_race_heldout,arc_easy "$@" > /dev/shm/wsp_ctl/$name.out 2>&1
  local rc=$?; echo "$(date) OVERFLOW END $name exit $rc" >> $LOG; return $rc; }
run fable52_bias_p10_rot1 --edit_dir /dev/shm/wsp_ctl/fable_rot1 && cp /dev/shm/wsp_ctl/fable_rot1/rotctl_report.json results/fable52_bias_p10_rot1/
# rand2 only once lane0 has skipped it
for i in $(seq 120); do grep -q "SKIP opus55_bias_p10_a_rand2" $LOG && break; grep -q "START opus55_bias_p10_a_rand2" $LOG && { echo "$(date) OVERFLOW: lane0 started rand2 itself; not duplicating" >> $LOG; exit 0; }; sleep 30; done
grep -q "SKIP opus55_bias_p10_a_rand2" $LOG && run opus55_bias_p10_a_rand2 --edit_dir $ED --rand_seed 2
echo "$(date) OVERFLOW DONE" >> $LOG
