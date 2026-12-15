#!/bin/bash
# stops one stage (run_stage.sh <tag> ...): its xargs and the jobs xargs started
for p in $(pgrep -f "run_stage.sh $1 "); do for x in $(pgrep -P $p); do for j in $(pgrep -P $x); do pkill -P $j 2>/dev/null; kill $j 2>/dev/null; done; kill $x 2>/dev/null; done; kill $p 2>/dev/null; done
echo "stopped $1"
