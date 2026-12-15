"""Link characterisation of each board's Wi-Fi link to the workstation, with and without the token-bucket shaper: ICMP round-trip jitter and loss
(idle and during an upload) and achieved upload goodput for a 400 kB payload. Usage: linkmeas.py <out.json>"""
import subprocess, time, json, re, sys, os, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import board as B
def ping(host, n=100, i=0.2):
    r = subprocess.run(["ping", "-c", str(n), "-i", str(i), "-q", host], capture_output=True, text=True, timeout=n * i + 30).stdout; loss = float(re.search(r"([\d.]+)% packet loss", r).group(1)); m = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", r)
    return dict(loss_pct=loss, rtt_min_ms=float(m.group(1)), rtt_avg_ms=float(m.group(2)), rtt_max_ms=float(m.group(3)), rtt_mdev_ms=float(m.group(4))) if m else dict(loss_pct=loss)
def upload(dev, nbytes=400000):
    t0 = time.perf_counter(); r = subprocess.run(B.SSH + [B.HOST[dev], f"head -c {nbytes} /dev/urandom"], capture_output=True, timeout=120); dt = time.perf_counter() - t0; return dt, len(r.stdout)
out = {}
for dev in B.HOST:
    out[dev] = {}
    for cond, rate in (("unshaped", None), ("tbf_1mbit", 1.0), ("tbf_4mbit", 4.0)):
        B.shape(dev, rate); time.sleep(1.0); idle = ping(dev); res = {}
        th = threading.Thread(target=lambda: res.update(load=ping(dev, 60, 0.2))); th.start(); ups = []
        for _ in range(4): dt, n = upload(dev); ups.append(8 * n / dt / 1e6)
        th.join(); base = upload(dev, 1)[0]                                   # ssh session set-up time, subtracted below
        dts = [8 * 400000 / u / 1e6 for u in ups]; good = [8 * 400000 / max(d - base, 1e-3) / 1e6 for d in dts]
        out[dev][cond] = dict(idle=idle, during_upload=res.get("load"), ssh_setup_s=base, goodput_mbps=[round(g, 2) for g in good], qdisc=B.qdisc(dev)); print(dev, cond, "idle", idle, "| load", res.get("load"), "| goodput Mbit/s", [round(g, 2) for g in good], flush=True)
    B.shape(dev, None); out[dev]["after"] = B.qdisc(dev)
json.dump(out, open(sys.argv[1], "w"), indent=1)
