#!/bin/bash
# usage: POD_ID=<id> bash bringup.sh      Uploads everything the pod needs and starts setup in the background (log /work/logs/setup.log, marker SETUP_DONE).
set -e; cd /mnt/store1/wsp/exp8; R=/mnt/store1/untrusted/wsp-refs/lm_understand-logs/exp8_math
for i in $(seq 1 60); do python3 podctl.py sh "echo up" 2>/dev/null | grep -q up && break; sleep 10; done
python3 podctl.py sh "mkdir -p /work/authors /work/logs /work/results /work/edit_cur; echo ok"
for f in apply_edit.py st_numpy.py mathqa.py; do python3 podctl.py put $R/code/$f /work/authors/$f; done
python3 podctl.py put pod_mcqa_stub.py /work/authors/mcqa.py
for f in pod_forward.py pod_randctl.py setup_pod.sh build_ckpt_pod.sh; do python3 podctl.py put $f /work/$f; done
python3 podctl.py put eval_math500.py /work/eval_math500_v2.py
python3 podctl.py bg setup "bash /work/setup_pod.sh"
echo BRINGUP_SENT
