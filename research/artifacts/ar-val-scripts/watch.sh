#!/bin/bash
# Every 10 minutes: cell states, 429 waits and quotas into runs/v1/status.log; exits when no cell is running.
A=/usr0/home/weiweis/marl-root/ar-val
while true; do
  s=$(python3 $A/status.py)
  { date -u +%H:%M; echo "$s" | awk '{print $4}' | sort | uniq -c | tr '\n' ' '; echo; echo "$s" | grep -oE "wait429=[0-9]+" | awk -F= '{t+=$2} END {print "wait429 total", t "s"}'; tail -1 /usr0/home/weiweis/marl-root/relay-evals-2026-11/monitor4.log; } >> $A/runs/v1/status.log
  echo "$s" | grep -q " running " || { pgrep -f "[r]un-harbor.py" >/dev/null || docker ps --format '{{.Names}}' | grep -q "^arval-cb-" || break; }
  sleep 600
done
echo finished >> $A/runs/v1/status.log
