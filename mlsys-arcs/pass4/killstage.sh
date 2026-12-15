#!/bin/bash
for p in $(pgrep -f "run_stage.sh"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "xargs -P"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "aopt4/dev4.py"); do kill $p 2>/dev/null; done
sleep 2; echo "remaining: $(pgrep -f 'aopt4/dev4.py' | wc -l)"
