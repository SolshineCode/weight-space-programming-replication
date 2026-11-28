#!/bin/bash
# Exp 8 local controls (exp8/LOCAL_CONTROLS_PREREG.md). Both GPUs from 04:06 23 Nov. Stop: touch /dev/shm/wsp_math/STOP (checked between jobs);
# a running job is resumable (generations.jsonl), so it can also be stopped by killing its PID.
target=$(date -d "2026-11-23 04:06" +%s); now=$(date +%s); [ $now -lt $target ] && sleep $((target-now))
S=/dev/shm/wsp_math; L=$S/full.log; cd /mnt/store1/wsp/exp8
# wait for the timing test to finish (its server uses GPU 0)
for i in $(seq 60); do grep -q "END exit" $S/timing.log 2>/dev/null && break; sleep 30; done
echo "$(date) start" >> $L
lane() {  # dev port range slots tag
  for s in 0 1 2 3; do for arm in fable rand0 unedited p50c; do
    [ -f $S/STOP ] && { echo "$(date) STOP file, lane $5 ends" >> $L; return; }
    n=${arm}_n${s}_$5; echo "$(date) START $n" >> $L
    MATHVERIFY_PKGS=$HOME/venvs/mathverify_pkgs ~/bin/memcap 32G ./kvenv/bin/python eval_math500_lcpp.py --name $n --gguf $S/arm_$arm.gguf --edit_dir arm_$arm \
      --device $1 --port $2 --range $3 --slots $4 --sample_offset $s --samples 1 > $S/$n.out 2>&1
    echo "$(date) END $n exit $? $(grep -o '"acc": [0-9.]*' /mnt/store1/wsp/results/exp8/local/$n/scores.json 2>/dev/null)" >> $L
  done; done; }
lane gpu0 8171 0:333 16 g0 & lane gpu1 8172 333:500 12 g1 & wait
echo "$(date) ALL DONE" >> $L
