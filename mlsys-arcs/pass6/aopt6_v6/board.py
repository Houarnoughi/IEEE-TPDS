"""Board control for pass 6: the only privileged commands used are `sudo -n tc ...` on the interface that carries the traffic (wlan0 on all three
boards; eth0/end0 are down) and `sudo -n tee .../scaling_governor`. Every state change made outside an episode is appended to board_changes.log;
per-round shaping changes inside an episode are recorded in the episode file and summarised in the log by the runner."""
import subprocess, time, os, sys
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); HOST = {"pi5": "pi5@pi5", "pi4": "pi4@pi4", "pi3": "pi3@pi3"}; IFC = "wlan0"; SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
def log(msg):
    with open(f"{H}/board_changes.log", "a") as f: f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {msg}\n")
def sh(dev, cmd, timeout=40): r = subprocess.run(SSH + [HOST[dev], cmd], capture_output=True, text=True, timeout=timeout); return r.returncode, r.stdout.strip(), r.stderr.strip()
def tbf_cmd(rate_mbit): kbit = int(rate_mbit * 1000); return f"sudo -n /usr/sbin/tc qdisc replace dev {IFC} root tbf rate {kbit}kbit burst {max(3000, int(kbit * 1000 / 8 / 50))}b latency 500ms"
def shape(dev, rate_mbit, quiet=False):
    """rate None = remove the token bucket (the kernel restores the default qdisc)."""
    rc, o, e = sh(dev, f"sudo -n /usr/sbin/tc qdisc del dev {IFC} root 2>/dev/null; true" if rate_mbit is None else tbf_cmd(rate_mbit))
    if not quiet: log(f"{dev}: tc root qdisc on {IFC} -> {'default (tbf removed)' if rate_mbit is None else f'tbf {rate_mbit} Mbit/s'} rc={rc} {e[:80]}")
    return rc
def qdisc(dev): return sh(dev, f"/usr/sbin/tc qdisc show dev {IFC} | head -1")[1]
def governor(dev, gov=None):
    if gov is not None:
        rc, o, e = sh(dev, "for c in 0 1 2 3; do echo %s | sudo -n /usr/bin/tee /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor > /dev/null; done" % gov); log(f"{dev}: scaling_governor cpu0-3 -> {gov} rc={rc} {e[:80]}")
    return sh(dev, "cat /sys/devices/system/cpu/cpu[0-3]/cpufreq/scaling_governor | tr '\\n' ' '")[1]
def hog(dev, n):
    """Background CPU load on a board (post hoc 'deadline-tight hardware check'): stops any earlier load, then starts n busy-loop processes (n = 0: none).
    User-level only (no sudo); the load runs in its own process group and is stopped through its pid file."""
    stop = "[ -e ~/arcsopt_pass6/hog.pid ] && kill -- -$(cat ~/arcsopt_pass6/hog.pid) 2>/dev/null; rm -f ~/arcsopt_pass6/hog.pid"
    start = f"; nohup python3 ~/arcsopt_pass6/arcsopt_hog.py {n} ~/arcsopt_pass6/hog.pid > /dev/null 2>&1 < /dev/null & sleep 0.3" if n > 0 else ""
    return sh(dev, stop + start + "; true")[0]
def hog_count(dev): return int(sh(dev, "ps -eo args | grep -c '[a]rcsopt_hog.py'")[1] or 0)
def state(dev): return dict(qdisc=qdisc(dev), governor=governor(dev))
if __name__ == "__main__":
    a = sys.argv[1]
    if a == "state": [print(d, state(d)) for d in HOST]
    elif a == "performance": [print(d, governor(d, "performance")) for d in HOST]
    elif a == "ondemand": [print(d, governor(d, "ondemand")) for d in HOST]
    elif a == "restore":
        for d in HOST: shape(d, None); print(d, governor(d, "ondemand"), "|", qdisc(d))
