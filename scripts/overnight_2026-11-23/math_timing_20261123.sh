#!/bin/bash
# Exp 8 local llama.cpp timing test: 16 MATH-500 problems, unedited, GPU 0, reservation 51c10a5f (03:20-04:05 23 Nov).
target=$(date -d "2026-11-23 03:21" +%s); now=$(date +%s); [ $now -lt $target ] && sleep $((target-now))
L=/dev/shm/wsp_math/timing.log; echo "$(date) start; GPU0 free MiB $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" >> $L
for i in $(seq 20); do [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -ge 8000 ] && break; echo "$(date) waiting for GPU0 memory" >> $L; sleep 30; done
cd /mnt/store1/wsp/exp8 && MATHVERIFY_PKGS=$HOME/venvs/mathverify_pkgs timeout 2400 ~/bin/memcap 24G ./kvenv/bin/python eval_math500_lcpp.py --name unedited_timing16 --device gpu0 --port 8171 --slots 16 --limit 16 >> $L 2>&1
echo "$(date) END exit $?" >> $L
