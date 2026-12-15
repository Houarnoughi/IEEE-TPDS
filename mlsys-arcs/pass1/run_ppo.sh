#!/bin/bash
cd ~/mlsys-arcs/pass1; P=~/research/arcs-opt/.venv/bin/python
ORD='{"deadline_s": 2.0, "time_budget_s": 60.0, "byte_cap": 25000000.0, "max_rounds": 60}'; COU='{"deadline_s": 2.0, "time_budget_s": 60.0, "byte_cap": 25000000.0, "max_rounds": 60, "tokens": true, "token_cap": 2, "token_regen": 5}'
[ -e out/ppo/ppo_coupled_long.pt.done ] || { $P aopt/ppo.py "$COU" 0.99 60 out/ppo/ppo_coupled_long.pt 0 3 > logs/ppo_coupled_long.log 2>&1 && touch out/ppo/ppo_coupled_long.pt.done; }
[ -e out/ppo/ppo_coupled_myopic.pt.done ] || { $P aopt/ppo.py "$COU" 0.0 60 out/ppo/ppo_coupled_myopic.pt 0 3 > logs/ppo_coupled_myopic.log 2>&1 && touch out/ppo/ppo_coupled_myopic.pt.done; }
[ -e out/ppo/ppo_ordinary_long.pt.done ] || { $P aopt/ppo.py "$ORD" 0.99 60 out/ppo/ppo_ordinary_long.pt 0 3 > logs/ppo_ordinary_long.log 2>&1 && touch out/ppo/ppo_ordinary_long.pt.done; }
[ -e out/ppo/ppo_ordinary_myopic.pt.done ] || { $P aopt/ppo.py "$ORD" 0.0 60 out/ppo/ppo_ordinary_myopic.pt 0 3 > logs/ppo_ordinary_myopic.log 2>&1 && touch out/ppo/ppo_ordinary_myopic.pt.done; }
date -Is > logs/ppo_done
