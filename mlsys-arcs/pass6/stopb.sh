#!/bin/bash
pkill -f "run_phys_idle_marg[i]n.sh"; sleep 1; echo "left: $(pgrep -f "run_phys_idle_marg[i]n.sh" | wc -l)"
