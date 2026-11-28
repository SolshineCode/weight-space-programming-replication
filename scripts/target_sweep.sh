#!/bin/bash
# learnability sweep: which synthetic tasks a 1- or 2-layer tiny Qwen3.5 target learns (CPU, 2 threads per proc)
cd /mnt/store1/wsp
run() { CRASH_RISK_ACK=1 OMP_NUM_THREADS=2 ~/venvs/d1ft-cpu/bin/python -c "
import json,sys,torch; torch.set_num_threads(2)
from wsp.targets import TargetSpec, train, state_as_numpy
task,layers=sys.argv[1],int(sys.argv[2])
m,rec=train(TargetSpec(task=task,layers=layers,steps=1500))
print(json.dumps(rec))
" "$1" "$2" 2>/dev/null | tail -1 > results/target_sweep/${1}_L${2}.json; }
for L in 1 2; do
  ( run last $L; run first $L; run second_last $L; run max $L; run min $L ) &
  ( run mode $L; run sum_mod $L; run count_0 $L; run induction $L ) &
done
wait; echo "SWEEP DONE $(date -Is)"
