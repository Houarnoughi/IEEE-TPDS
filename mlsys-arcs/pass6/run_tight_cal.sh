#!/bin/bash
cd ~/mlsys-arcs/pass6; P=~/research/arcs-opt/.venv/bin/python
$P aopt6/board.py performance > logs/tight_cal.log 2>&1; sleep 5
$P aopt6/tight_cal.py 2 >> logs/tight_cal.log 2>&1
$P aopt6/restore_verify.py pi5 pi4 pi3 >> logs/tight_cal.log 2>&1
date -Is > logs/tight_cal_done
