#!/bin/sh
# set_aside.sh REASON QUEUE/SLICE/ARM/TASK ...: each cell (and its log) moved to <task>.failed-REASON, so the queue
# runs it again; nothing is deleted.
reason=$1; shift
cd /usr0/home/weiweis/marl-root/relay-evals-2026-11/test-v1 || exit 1
for cell in "$@"; do
  [ -d "$cell" ] || { echo "missing $cell"; continue; }
  [ -e "$cell.failed-$reason" ] && { echo "taken $cell.failed-$reason"; continue; }
  mv "$cell" "$cell.failed-$reason" && { [ -f "$cell.log" ] && mv "$cell.log" "$cell.failed-$reason.log"; echo "set aside $cell"; }
done
