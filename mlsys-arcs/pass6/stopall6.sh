#!/bin/bash
# stops the post hoc replay chains and stages (all runners skip finished outputs)
for p in $(pgrep -f "chain[CDEFGJKLMNQRSTUV]\|loopstage"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "run_stage.sh"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "xargs -P"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "aopt6/run6"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "aopt6/replay_redraw"); do kill $p 2>/dev/null; done
sleep 3; echo "remaining: $(pgrep -f 'aopt6/run6|aopt6/replay_redraw|chain[CDEFGJKLMNQRSTUV]\|loopstage' | wc -l)"
