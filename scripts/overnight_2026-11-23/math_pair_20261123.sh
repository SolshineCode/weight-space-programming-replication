#!/bin/bash
# Exp 8 local controls, amendment 1 (exp8/LOCAL_CONTROLS_PREREG.md): fable + rand0, sample 0, side by side, random order seed 0.
# GPU0: problems 0-332, two 8-slot servers (ports 8191 fable, 8192 rand0). GPU1: 333-499, two 6-slot servers (8193, 8194).
# Reservation 6d5b27e6 04:06-16:06. Hard stop 16:03 (or touch /dev/shm/wsp_math/STOP). GPU1 heat watchdog: SIGSTOP our GPU1
# servers at >=85 C, SIGCONT at <=80 C. Resumable: a later run with the same names continues where this one stopped.
L=/dev/shm/wsp_math/pair.log; E=/mnt/store1/wsp/exp8; OUT=/mnt/store1/wsp/results/exp8/local
cd $E || exit 1
target=$(date -d "2026-11-23 04:06" +%s); now=$(date +%s); [ $now -lt $target ] && sleep $((target-now))
deadline=$(date -d "2026-11-23 16:03" +%s)
echo "$(date) start; $(~/bin/gpusched status | grep -c 6d5b27e6) lines mention 6d5b27e6" >> $L
launch() {  # name gguf device port slots range
  MATHVERIFY_PKGS=~/venvs/mathverify_pkgs BIAS_MAX_TEMP=84 ~/bin/memcap 16G ./kvenv/bin/python eval_math500_lcpp.py --name $1 --gguf $2 --device $3 --port $4 --slots $5 --range $6 --order_seed 0 --out $OUT > /dev/shm/wsp_math/$1.out 2>&1 &
  echo "$(date) START $1 $3 port $4 slots $5 range $6 (wrapper pid $!)" >> $L; }
launch fable_n0_g0 /dev/shm/wsp_math/arm_fable.gguf gpu0 8191 8 0:333
launch rand0_n0_g0 /dev/shm/wsp_math/arm_rand0.gguf gpu0 8192 8 0:333
launch fable_n0_g1 /dev/shm/wsp_math/arm_fable.gguf gpu1 8193 6 333:500
launch rand0_n0_g1 /dev/shm/wsp_math/arm_rand0.gguf gpu1 8194 6 333:500
ourpids() {  # llama-server / python processes of this run, matched on the command name (never matches this shell)
  ps -eo pid,comm,args | awk -v pat="$1" '($2=="llama-server" || $2=="python") && $0 ~ pat {print $1}'; }
paused=0
while true; do
  sleep 30
  n=$(ourpids "--port 819[1-4]" | wc -l)
  [ "$n" -eq 0 ] && { echo "$(date) all four lanes ended" >> $L; break; }
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits -i 1)
  if [ $paused -eq 0 ] && [ "$t" -ge 85 ]; then kill -STOP $(ourpids "llama-server.*--port 819[34]") 2>/dev/null; paused=1; echo "$(date) GPU1 $t C: paused GPU1 servers" >> $L; fi
  if [ $paused -eq 1 ] && [ "$t" -le 80 ]; then kill -CONT $(ourpids "llama-server.*--port 819[34]") 2>/dev/null; paused=0; echo "$(date) GPU1 $t C: resumed" >> $L; fi
  if [ $(date +%s) -ge $deadline ] || [ -e /dev/shm/wsp_math/STOP ]; then
    echo "$(date) STOP (deadline or STOP file): killing this run's processes" >> $L
    [ $paused -eq 1 ] && kill -CONT $(ourpids "llama-server.*--port 819[34]") 2>/dev/null
    kill $(ourpids "eval_math500_lcpp.py.*--port 819[1-4]") 2>/dev/null; sleep 5; kill $(ourpids "llama-server.*--port 819[1-4]") 2>/dev/null; break
  fi
done
wait
for n in fable_n0_g0 rand0_n0_g0 fable_n0_g1 rand0_n0_g1; do echo "$(date) $n: $(wc -l < $OUT/$n/generations.jsonl 2>/dev/null) generations" >> $L; done
echo "$(date) END" >> $L
