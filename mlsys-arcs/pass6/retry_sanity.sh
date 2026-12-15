#!/bin/bash
# benchmark sanity check on GPU 1 only (GPU 0 belongs to the hardware check); retries while the GPU is full
cd ~/mlsys-arcs/pass6
for w in cnn fem n200k20 resnet; do for k in $(seq 1 60); do [ -e out/bench_sanity_$w.json ] && break; nice ~/research/arcs-opt/.venv/bin/python aopt6/bench_sanity.py $w 1 > logs/bench_sanity_$w.log 2>&1 && break; sleep 60; done; done
date -Is > logs/bench_sanity_done
