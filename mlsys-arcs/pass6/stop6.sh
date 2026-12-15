#!/bin/bash
# stops the duplicate ResNet-18 unconstrained stage est5N0 (chainS8; the same commands run in est5N on the other half of the machine) to free cores 2,3,6,7 for the confirmation run
for p in $(pgrep -f "chainS[8].sh"); do kill $p; done
for p in $(pgrep -f "loopstage.sh est5N[0] "); do kill $p; done
for p in $(pgrep -f "run_stage.sh est5N[0]_"); do for x in $(pgrep -P $p); do for j in $(pgrep -P $x); do pkill -P $j 2>/dev/null; kill $j 2>/dev/null; done; kill $x 2>/dev/null; done; kill $p 2>/dev/null; done
sleep 2; ps aux | grep "[r]un_stage.sh" | awk '{print $13,$14}' | tr '\n' ';'
