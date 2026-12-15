#!/bin/bash
# Unloaded small-model margin check (manifests/PHYSICAL_addendum_C_idle_margin12.json, frozen). Starts after the benchmark arm of the tight check.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python; L=logs/phys_idle_margin12.log; retries=0
until [ -e logs/tight_bench_done ]; do sleep 60; done; sleep 120
alive() { for h in pi5 pi4 pi3; do ping -c 2 -W 3 $h > /dev/null 2>&1 || return 1; done; return 0; }
fname() { a=${1//+/-}; a=${a//:/_}; echo "${a//@/_at_}"; }
one() { f="out/phys/physical_idle_margin12_$(fname $1)_ep$2.json"; [ -e "$f" ] && return 0
  echo "$(date -Is) start physical idle_margin12 $1 $2" >> $L; $P aopt6/phys6.py physical idle_margin12 $1 $2 2>&1 | tail -2 >> $L; [ -e "$f" ] && return 0
  echo "$(date -Is) FAILED: physical idle_margin12 $1 $2" >> $L
  if [ $retries -ge 1 ]; then echo "$(date -Is) retry budget used: stop" >> $L; return 1; fi
  if ! alive; then echo "$(date -Is) a board does not answer ping: stop without retry" >> $L; return 1; fi
  retries=1; sleep 60; echo "$(date -Is) retry (the only one) physical idle_margin12 $1 $2" >> $L; $P aopt6/phys6.py physical idle_margin12 $1 $2 2>&1 | tail -2 >> $L; [ -e "$f" ] && return 0
  echo "$(date -Is) FAILED again: stop" >> $L; return 1; }
echo "$(date -Is) START unloaded small-model margin check (PHYSICAL_addendum_C_idle_margin12.json frozen): governor performance, per-round tbf shaping, 36 CNN episodes; no background load" >> board_changes.log
$P aopt6/board.py performance >> $L 2>&1; sleep 10; ok=1; A=(proxy proxy@bench20 est:meas:20)
for ep in 0 1 2 3 4 5 6 7 8 9 10 11; do for j in 0 1 2; do a=${A[$(( (j + ep) % 3 ))]}; [ $ok = 1 ] && { one $a $ep || ok=0; }; done; done
echo "$(date -Is) queue ended (ok=$ok); restoring boards" >> $L
$P aopt6/restore_verify.py pi5 pi4 pi3 >> $L 2>&1
for h in pi5 pi4 pi3; do echo "$h $(timeout 15 ssh -o BatchMode=yes $h@$h '/usr/sbin/iw dev wlan0 get power_save' 2>&1)" >> $L; done
echo "$(date -Is) END unloaded small-model margin check; boards restored and verified (logs/phys_idle_margin12.log)" >> board_changes.log
date -Is > logs/idle_margin12_done
