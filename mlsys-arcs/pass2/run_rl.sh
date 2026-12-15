#!/bin/bash
cd ~/mlsys-arcs/pass2; P=.venv/bin/python; CFG='{"model":"cnn","deadline_s":4.0,"time_budget_s":120.0,"byte_cap":12000000.0,"regime":"duty","K":3,"cooldown":4}'
[ -e out/rl/ppo_dutyA_long.zip ] || $P aopt2/rl2.py "$CFG" 0.99 30000 out/rl/ppo_dutyA_long 4 > logs/rl_long.log 2>&1
[ -e out/rl/ppo_dutyA_myopic.zip ] || $P aopt2/rl2.py "$CFG" 0.0 30000 out/rl/ppo_dutyA_myopic 4 > logs/rl_myopic.log 2>&1
date -Is > logs/rl_done
