#!/bin/bash
# POST HOC: replay of the hardware-check pairs with busy carry-over (both arms + benchmark arm)
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
for ep in 0 1 2 3 4; do for a in proxy@nominal proxy proxy@bench20; do e=tight_cost; f=out/phys/replay_${e}_$(echo $a | sed 's/@/_at_/')_ep${ep}_busy.json; for k in 1 2 3 4 5; do [ -e $f ] && break; ARCS_BUSY=1 ARCS_SERVER_DEV=cuda:1 nice $P aopt6/phys6.py replay $e $a $ep > /dev/null 2>&1; [ -e $f ] || sleep 30; done; done; done
date -Is > logs/busy_check_done
