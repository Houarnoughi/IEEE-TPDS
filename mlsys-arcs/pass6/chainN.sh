#!/bin/bash
# second worker set: starts when the physical run has ended, takes the command list from the other end, unconfined, GPU 0 mostly
cd ~/mlsys-arcs/pass6
until [ -e logs/cifar_phys_done ]; do sleep 60; done
./run_stage.sh allu 4 logs/all_rev.cmds 0-7 "0 0 1"
