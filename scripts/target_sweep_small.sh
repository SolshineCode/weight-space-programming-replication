#!/bin/bash
# second sweep: smaller configs (fewer weights -> shorter prompts); waits for the first sweep to finish
cd /mnt/store1/wsp
until grep -q "SWEEP DONE" results/target_sweep/sweep.log; do sleep 30; done
run() { CRASH_RISK_ACK=1 OMP_NUM_THREADS=2 ~/venvs/d1ft-cpu/bin/python -c "
import json,sys,torch; torch.set_num_threads(2)
from wsp.targets import TargetSpec, train
task,hidden,inter,heads=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
m,rec=train(TargetSpec(task=task,layers=1,hidden=hidden,inter=inter,heads=heads,steps=1000))
print(json.dumps(rec))
" "$@" 2>/dev/null | tail -1 > results/target_sweep/small_${1}_h${2}_i${3}_H${4}.json; }
for cfg in "12 24 2" "16 16 1"; do
  ( for t in last first second_last max; do run $t $cfg; done ) &
  ( for t in min mode count_0 induction; do run $t $cfg; done ) &
done
wait; echo "SMALL SWEEP DONE $(date -Is)"
