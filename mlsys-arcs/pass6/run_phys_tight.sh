#!/bin/bash
# Deadline-tight hardware check (manifests/PHYSICAL_tight_v1.json, frozen). At most one retry in the whole run.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python; L=logs/phys_tight.log; retries=0
alive() { for h in pi5 pi4 pi3; do ping -c 2 -W 3 $h > /dev/null 2>&1 || return 1; done; return 0; }
fname() { a=${1//+/-}; a=${a//:/_}; echo "${a//@/_at_}"; }
one() { f="out/phys/physical_tight_cost_$(fname $1)_ep$2.json"; [ -e "$f" ] && return 0
  echo "$(date -Is) start physical tight_cost $1 $2" >> $L; $P aopt6/phys6.py physical tight_cost $1 $2 2>&1 | tail -2 >> $L; [ -e "$f" ] && return 0
  echo "$(date -Is) FAILED: physical tight_cost $1 $2 (partial records in out/phys_partial/)" >> $L
  if [ $retries -ge 1 ]; then echo "$(date -Is) retry budget used: stop" >> $L; return 1; fi
  if ! alive; then echo "$(date -Is) a board does not answer ping: stop without retry" >> $L; return 1; fi
  retries=1; sleep 60; echo "$(date -Is) retry (the only one) physical tight_cost $1 $2" >> $L; $P aopt6/phys6.py physical tight_cost $1 $2 2>&1 | tail -2 >> $L; [ -e "$f" ] && return 0
  echo "$(date -Is) FAILED again: stop" >> $L; return 1; }
$P aopt6/board.py performance >> $L 2>&1; sleep 10; ok=1
for ep in 0 1 2 3 4; do if [ $((ep % 2)) = 0 ]; then o="proxy proxy@nominal"; else o="proxy@nominal proxy"; fi; for a in $o; do [ $ok = 1 ] && { one $a $ep || ok=0; }; done; done
echo "$(date -Is) queue ended (ok=$ok); stopping loads, restoring boards" >> $L
for h in pi5 pi4 pi3; do ssh -o BatchMode=yes -o ConnectTimeout=15 $h@$h '[ -e ~/arcsopt_pass6/hog.pid ] && kill -- -$(cat ~/arcsopt_pass6/hog.pid) 2>/dev/null; rm -f ~/arcsopt_pass6/hog.pid; echo "'$h' hog processes left: $(ps -eo args | grep -c "[a]rcsopt_hog.py")"' >> $L 2>&1; done
$P aopt6/restore_verify.py pi5 pi4 pi3 >> $L 2>&1
for h in pi5 pi4 pi3; do echo "$h $(timeout 15 ssh -o BatchMode=yes $h@$h '/usr/sbin/iw dev wlan0 get power_save' 2>&1)" >> $L; done
date -Is > logs/tight_phys_done
