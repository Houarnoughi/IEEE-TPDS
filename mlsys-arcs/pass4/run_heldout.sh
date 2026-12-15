#!/bin/bash
cd ~/mlsys-arcs/pass4; P=~/research/arcs-opt/.venv/bin/python
printf "%s\n" skew noise30 quality80 classdep40 ordinary featperm skew_noise30 skew_classdep40 skew_quality80 skew_featperm | xargs -P 4 -I R bash -c "$P aopt4/heldout4.py R 1 >> logs/heldout.log 2>&1"
date -Is > logs/heldout_done
