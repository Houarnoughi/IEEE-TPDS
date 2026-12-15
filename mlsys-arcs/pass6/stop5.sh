#!/bin/bash
# stops only the chain script chainS6 (its running loopstage selheldC continues); the rest of the queue is taken over by chainS7
for p in $(pgrep -f "chainS[6].sh"); do kill $p; done; sleep 1; ps aux | grep "[l]oopstage.sh\|[c]hainS" | awk '{print $12,$13}' | tr '\n' ';'
