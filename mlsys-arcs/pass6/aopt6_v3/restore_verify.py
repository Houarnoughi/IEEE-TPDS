"""Restores a board (remove any tbf, governor ondemand) and verifies qdisc, governor and sysctl against board_state_orig/<board>.txt. Usage: restore_verify.py <board> [...]"""
import sys, re, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import board as B
for d in sys.argv[1:]:
    B.shape(d, None); B.governor(d, "ondemand"); time.sleep(1)
    orig = open(f"{B.H}/board_state_orig/{d}.txt").read(); oq = re.search(r"^(qdisc [^\n]*dev wlan0 root[^\n]*)", orig, flags=re.M).group(1).replace("dev wlan0 ", "").strip(); og = " ".join(re.findall(r"^cpu\d (\w+) ", orig, flags=re.M)); osys = re.search(r"sysctl: ([^\n]*)", orig).group(1).strip()
    rc, now, _ = B.sh(d, "/usr/sbin/tc qdisc show dev wlan0 | head -1; cat /sys/devices/system/cpu/cpu[0-3]/cpufreq/scaling_governor | tr '\\n' ' '; echo; /usr/sbin/sysctl -n net.core.default_qdisc net.ipv4.tcp_congestion_control | tr '\\n' ' '"); nq, ng, ns = [x.strip() for x in now.split("\n")[:3]]
    ok = (nq == oq, ng == og, ns == osys); print(d, "qdisc match", ok[0], "| governor match", ok[1], f"({ng})", "| sysctl match", ok[2], f"({ns})"); print("   now :", nq); print("   orig:", oq)
    B.log(f"{d}: RESTORED and VERIFIED against board_state_orig: qdisc match={ok[0]} ('{nq[:45]}...'); governor '{ng}' match={ok[1]}; sysctl '{ns}' match={ok[2]}")
