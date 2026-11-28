#!/bin/bash
# Fast GPU1 heat guard v2 (05:50 23 Nov). v1 kept its own paused/running state; when the launcher's 30 s watchdog sent SIGCONT
# at 80 C while v1 still believed the servers were stopped, v1 never re-stopped them and GPU1 reached 87 C (26 log events).
# v2 is stateless: every 2 s, SIGSTOP our GPU1 servers (ports 8193/8194) if >=82 C, SIGCONT if <=79 C. Re-sending is harmless.
# Matches on the ps comm column. Ends when the servers are gone or at 16:05.
L=/dev/shm/wsp_math/pair.log; end=$(date -d "2026-11-23 16:05" +%s); n=0; was=0
pids() { ps -eo pid,comm,args | awk '$2=="llama-server" && /--port 819[34]/ {print $1}'; }
echo "$(date) fastguard2 start" >> $L
while [ $(date +%s) -lt $end ]; do
  P=$(pids); [ -z "$P" ] && break
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits -i 1)
  if [ "$t" -ge 82 ]; then kill -STOP $P; [ $was -eq 0 ] && n=$((n+1)); was=1; [ "$t" -ge 86 ] && echo "$(date) fastguard2 WARNING $t C" >> $L; fi
  if [ "$t" -le 79 ]; then kill -CONT $P; was=0; fi
  sleep 2
done
P=$(pids); [ -n "$P" ] && kill -CONT $P
echo "$(date) fastguard2 end after $n pauses" >> $L
