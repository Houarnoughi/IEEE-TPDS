#!/bin/bash
# stops the chains launched before the selection rule was frozen (held-out runs at unconstrained settings other than the two estimator loops)
for p in $(pgrep -f "chainR[1].sh|chainL[2].sh"); do kill $p 2>/dev/null; done
for t in cfdev cfheld robsig carerun estextL skewdevL skewH; do
  for p in $(pgrep -f "loopstage.sh $t "); do kill $p 2>/dev/null; done
  for p in $(pgrep -f "run_stage.sh ${t}_"); do for x in $(pgrep -P $p); do for j in $(pgrep -P $x); do pkill -P $j 2>/dev/null; kill $j 2>/dev/null; done; kill $x 2>/dev/null; done; kill $p 2>/dev/null; done
done
sleep 2; ps aux | grep "[r]un_stage.sh\|[l]oopstage\|[c]hain[A-Z]" | awk '{print $12,$13,$14}' | tr '\n' ';'
