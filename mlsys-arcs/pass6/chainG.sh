#!/bin/bash
# stale admission / partial work and the q_INT4 arms of the non-greedy schedulers: after the hardware runs, on GPU 0 and cores 2,3,6,7; two passes (the second catches jobs that failed)
cd ~/mlsys-arcs/pass6
until [ -e logs/idle_margin12_done ]; do sleep 60; done
for pass in 1 2; do ./run_stage.sh late$pass 2 logs/late.cmds 2,3,6,7 "0"; ./run_stage.sh qarms$pass 2 logs/qarms.cmds 2,3,6,7 "0"; done
date -Is > logs/late_qarms_done
