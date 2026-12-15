#!/bin/bash
# catch-up for the post hoc cost-baseline factorial: reruns every cell after the redraw study has freed the GPUs (runners skip finished outputs)
cd ~/mlsys-arcs/pass6
until [ -e logs/redraw2_done ] && [ -e logs/redrawR_done ] && [ -e logs/bench20_done ] && [ -e logs/ladder_done ] && [ -e logs/fac1_done ] && [ -e logs/fac2_done ]; do sleep 60; done
./run_stage.sh facall 4 logs/facall.cmds 0-7 "1 0"
