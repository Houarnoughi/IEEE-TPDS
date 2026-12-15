#!/bin/bash
# reruns the run6.py commands of the redraw stage that crashed at start (broken line in run6.py, fixed 10:44); runners skip finished outputs
cd ~/mlsys-arcs/pass6
./run_stage.sh redraw2 5 logs/redraw2.cmds 0-7 "1 1 0"
