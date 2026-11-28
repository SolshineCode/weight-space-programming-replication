#!/bin/bash
# Fast GPU1 heat guard for the Exp 8 math pair (added 04:35 23 Nov): the launcher's watchdog polls every 30 s and GPU1 overshoots
# to 87 C. This polls every 3 s: SIGSTOP this run's GPU1 servers (ports 8193/8194) at >=83 C, SIGCONT at <=80 C (same resume
# threshold as the launcher's watchdog, so they never disagree). Matches on the ps comm column. Ends when the servers are gone or 16:05.
L=/dev/shm/wsp_math/pair.log; end=$(date -d "2026-11-23 16:05" +%s); st=0; n=0
pids() { ps -eo pid,comm,args | awk '$2=="llama-server" && /--port 819[34]/ {print $1}'; }
echo "$(date) fastguard start" >> $L
while [ $(date +%s) -lt $end ]; do
  P=$(pids); [ -z "$P" ] && break
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits -i 1)
  if [ "$t" -ge 83 ] && [ $st -eq 0 ]; then kill -STOP $P; st=1; n=$((n+1)); fi
  if [ "$t" -le 80 ] && [ $st -eq 1 ]; then kill -CONT $P; st=0; fi
  [ $((n % 100)) -eq 1 ] && [ $st -eq 1 ] && echo "$(date) fastguard pause #$n at $t C" >> $L
  sleep 3
done
[ $st -eq 1 ] && kill -CONT $(pids) 2>/dev/null
echo "$(date) fastguard end after $n pauses" >> $L
