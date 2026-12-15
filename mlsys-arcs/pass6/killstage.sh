#!/bin/bash
# stops the replay stage runners and their jobs (all runners skip finished outputs, so stages can be relaunched)
for p in $(pgrep -f "run_stage.sh"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "xargs -P"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "aopt6/run6"); do kill $p 2>/dev/null; done
sleep 2; echo "remaining: $(pgrep -f 'aopt6/run6' | wc -l)"
