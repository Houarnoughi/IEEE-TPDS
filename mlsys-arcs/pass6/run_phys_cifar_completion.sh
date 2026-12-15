#!/bin/bash
# Completion of the preregistered ResNet-18 physical experiment (manifests/PHYSICAL_v1_completion.json). At most one retry in the whole run.
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python; L=logs/phys_cifar_completion.log; retries=0
alive() { for h in pi5 pi4 pi3; do ping -c 2 -W 3 $h > /dev/null 2>&1 || return 1; done; return 0; }
one() { f="out/phys/physical_cifar_cost_$2_ep$3.json"; [ -e "$f" ] && return 0
  echo "$(date -Is) start physical cifar_cost $1 $3" >> $L; $P aopt6/phys6.py physical cifar_cost $1 $3 2>&1 | tail -2 >> $L; [ -e "$f" ] && return 0
  echo "$(date -Is) FAILED: physical cifar_cost $1 $3 (partial records in out/phys_partial/)" >> $L
  if [ $retries -ge 1 ]; then echo "$(date -Is) retry budget used: stop" >> $L; return 1; fi
  if ! alive; then echo "$(date -Is) a board does not answer ping: stop without retry" >> $L; return 1; fi
  retries=1; sleep 60; echo "$(date -Is) retry (the only one) physical cifar_cost $1 $3" >> $L; $P aopt6/phys6.py physical cifar_cost $1 $3 2>&1 | tail -2 >> $L; [ -e "$f" ] && return 0
  echo "$(date -Is) FAILED again: stop" >> $L; return 1; }
$P aopt6/board.py performance >> $L 2>&1; sleep 10
one proxy@nominal proxy_at_nominal 2 && one proxy@nominal proxy_at_nominal 3 && one proxy proxy 3
echo "$(date -Is) queue ended; restoring boards" >> $L
$P aopt6/restore_verify.py pi5 pi4 pi3 >> $L 2>&1
for h in pi5 pi4 pi3; do echo "$h $(timeout 15 ssh -o BatchMode=yes $h@$h '/usr/sbin/iw dev wlan0 get power_save' 2>&1)" >> $L; done
date -Is > logs/cifar_phys_done
