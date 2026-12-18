#!/bin/bash
# Prints each queue log whose queue neither runs nor ended 'all done' (a queue that died). Run in test-v1.
for f in q-*-gpt-*.log; do
  h=$(echo "$f" | sed -E 's/^q-([a-z_]+)-gpt-.*/\1/'); m=$(echo "$f" | sed -E 's/^q-[a-z_]+-(gpt-[^ ]+)\.log$/\1/')
  pgrep -f "^python3 testq.py --harness $h --model $m " >/dev/null && continue
  tail -n 1 "$f" | grep -q "all done" && continue
  echo "$f"
done
