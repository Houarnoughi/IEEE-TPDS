#!/bin/bash
# stops the two waiting hardware scripts (only used while they are still waiting for a freeze)
for p in $(pgrep -f "analysis6/hw_run[.]py"); do kill $p; done; sleep 1; echo "left: $(pgrep -fc 'analysis6/hw_run[.]py')"
