#!/bin/bash
# before the hardware runs: stop the chains that would use cores 2,3,6,7 or GPU 0 later (they are relaunched confined to cores 0,1,4,5 and GPU 1)
for p in $(pgrep -f "chainS[34].sh"); do kill $p 2>/dev/null; done
for t in seldev2R; do
  for p in $(pgrep -f "loopstage.sh $t "); do kill $p 2>/dev/null; done
  for p in $(pgrep -f "run_stage.sh ${t}_"); do for x in $(pgrep -P $p); do for j in $(pgrep -P $x); do pkill -P $j 2>/dev/null; kill $j 2>/dev/null; done; kill $x 2>/dev/null; done; kill $p 2>/dev/null; done
done
sleep 2; ps aux | grep "[r]un_stage.sh\|[l]oopstage.sh\|[c]hainS" | awk '{print $12,$13,$14}' | tr '\n' ';'
