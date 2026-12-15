#!/bin/bash
# pauses the lower-priority stages until both SELECT_v1 freezes are done (user decision, 2026-11-26): ResNet-18 held-out and development for now; PPO evaluation, stale admission, partial work and q-sweep arms (chainS2 is stopped so that it cannot start them)
for p in $(pgrep -f "chainS[2].sh"); do kill $p 2>/dev/null; done
for t in est5M seldevR; do
  for p in $(pgrep -f "loopstage.sh $t "); do kill $p 2>/dev/null; done
  for p in $(pgrep -f "run_stage.sh ${t}_"); do for x in $(pgrep -P $p); do for j in $(pgrep -P $x); do pkill -P $j 2>/dev/null; kill $j 2>/dev/null; done; kill $x 2>/dev/null; done; kill $p 2>/dev/null; done
done
sleep 2; ps aux | grep "[r]un_stage.sh\|[l]oopstage.sh\|[c]hainS" | awk '{print $12,$13,$14}' | tr '\n' ';'
