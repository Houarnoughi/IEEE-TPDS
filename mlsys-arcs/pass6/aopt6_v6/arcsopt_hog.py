#!/usr/bin/env python3
"""Background CPU load for the deadline-tight hardware check: N busy-loop processes in their own session. Usage: arcsopt_hog.py N PIDFILE
Stop with:  kill -- -$(cat PIDFILE)   (kills the whole process group). No memory is allocated; nothing is installed."""
import os, sys
n = int(sys.argv[1]); os.setsid(); open(sys.argv[2], "w").write(str(os.getpid()))
for _ in range(n - 1):
    if os.fork() == 0: break
while True: pass
