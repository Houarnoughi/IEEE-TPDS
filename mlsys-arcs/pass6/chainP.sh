#!/bin/bash
cd ~/mlsys-arcs/pass6
(nice $HOME/research/arcs-opt/.venv/bin/python aopt6/profile_fixed.py cnn 1 500 507 > logs/profile_fixed_cnn.log 2>&1; nice $HOME/mlsys-arcs/pass2/.venv/bin/python aopt6/profiles_nongreedy.py cnn_ordinary 1 cpsat_1round,planner_H6,oracle_planner_H6,ppo_long,greedy_measured > logs/profiles_ng_a.log 2>&1; nice $HOME/mlsys-arcs/pass2/.venv/bin/python aopt6/profiles_nongreedy.py duty_A 1 cpsat_1round,planner_H6,oracle_planner_H6,ppo_long,greedy_measured > logs/profiles_ng_b.log 2>&1) &
nice $HOME/research/arcs-opt/.venv/bin/python aopt6/profile_fixed.py resnet 1 501 504 > logs/profile_fixed_resnet.log 2>&1
wait; date -Is > logs/profiles_done
