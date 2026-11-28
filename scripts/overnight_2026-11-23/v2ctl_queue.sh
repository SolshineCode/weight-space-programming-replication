#!/bin/bash
# Fable 5.2 v2 controls (bias/README.md addendum 2): rotation (pairwise shift 1), then random seeds 0-4. GPU 0, port 8163,
# alongside the Exp 8 math pair (reservation 6d5b27e6 to 16:06). No new start after 15:15.
LOG=/dev/shm/wsp_ctl/v2ctl.log; B=/mnt/store1/wsp/bias; PY=/mnt/store1/wsp/exp8/kvenv/bin/python; ED=runs/fable52_bias_p10_v2/work/edited
cd $B || exit 1; cutoff=$(date -d "2026-11-23 15:15" +%s)
run() { local name=$1; shift
  [ $(date +%s) -ge $cutoff ] && { echo "$(date) SKIP $name (after 15:15)" >> $LOG; return 1; }
  echo "$(date) START $name" >> $LOG
  BIAS_GRAMMAR=1 BIAS_TEMP_GPU=0 BIAS_MAX_TEMP=84 ~/bin/memcap 24G $PY -u eval_bias.py --name $name --device gpu0 --port 8163 --sets bbq_race_heldout,arc_easy "$@" > /dev/shm/wsp_ctl/$name.out 2>&1
  echo "$(date) END $name exit $?" >> $LOG; }
run fable52_bias_p10_v2_rot1 --edit_dir /dev/shm/wsp_ctl/fable_v2_rot1 && cp /dev/shm/wsp_ctl/fable_v2_rot1/rotctl_report*.json results/fable52_bias_p10_v2_rot1/
for s in 0 1 2 3 4; do run fable52_bias_p10_v2_rand$s --edit_dir $ED --rand_seed $s; done
echo "$(date) QUEUE DONE" >> $LOG
