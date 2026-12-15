"""Workstation side of pass-2 profiling, with optional egress shaping on the endpoint (token bucket, same parameters as fl-shape).
Usage: profile_hw2.py <endpoint> <rep_lo> <rep_hi> <out.json> <rates: comma list, 'none' = unshaped>
The shaper is always cleared at the end (also on error)."""
import sys, os, json, time, subprocess, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import codec
PY = os.path.expanduser("~/research/arcs-opt/.venv/bin/python"); HERE = os.path.dirname(os.path.abspath(__file__)); SSH = ["ssh", "-o", "BatchMode=yes"]
END = {"ws_gpu": ([PY, "-u", f"{HERE}/prof2.py", "cuda:0"], None), "ws_cpu": ([PY, "-u", f"{HERE}/prof2.py", "cpu"], None),
       "pi5": (SSH + ["pi5@pi5", "~/research/arcs-opt/.venv/bin/python -u ~/arcsopt_pass2/prof2.py cpu"], "pi5@pi5"), "pi4": (SSH + ["pi4@pi4", "~/research/arcs-opt/.venv/bin/python -u ~/arcsopt_pass2/prof2.py cpu"], "pi4@pi4"),
       "pi3": (SSH + ["pi3@pi3", "~/fl-client/.venv/bin/python -u ~/arcsopt_pass2/prof2.py cpu"], "pi3@pi3")}
def shape(name, rate):
    host = END[name][1]
    if host is None or name == "pi4": assert rate is None, "no shaping on this endpoint"; return "unshaped"
    if name == "pi3": cmd = "sudo -n /usr/local/sbin/fl-shape clear wlan0" if rate is None else f"sudo -n /usr/local/sbin/fl-shape set {rate} tbf wlan0"
    else:
        kbit = int(rate * 1000) if rate else 0; burst = max(3000, int(kbit * 1000 / 8 / 50)) if rate else 0
        cmd = "sudo -n /usr/sbin/tc qdisc del dev wlan0 root 2>/dev/null; true" if rate is None else f"sudo -n /usr/sbin/tc qdisc replace dev wlan0 root tbf rate {kbit}kbit burst {burst}b latency 500ms && /usr/sbin/tc qdisc show dev wlan0"
    r = subprocess.run(SSH + [host, cmd], capture_output=True, text=True, timeout=30); return (r.stdout + r.stderr).strip()[-160:]
def run(name, reps, out, rates):
    rows = []; notes = {}
    try:
        for rate in rates:
            notes[str(rate)] = shape(name, rate); time.sleep(1.0)
            p = subprocess.Popen(END[name][0], stdin=subprocess.PIPE, stdout=subprocess.PIPE); assert p.stdout.readline() == b"READY\n"
            order = [(m, pr, r) for r in reps for m in ("mlp", "cnn") for pr in codec.PROFILES if not (m == "mlp" and pr == "FP32" and rate is not None and rate < 1.0)]; random.Random(hash((name, str(rate), reps[0])) % 10 ** 6).shuffle(order)
            for m in ("mlp", "cnn"): p.stdin.write(f"{m} INT4 -1\n".encode()); p.stdin.flush(); codec.read_frame(p.stdout); p.stdout.readline()        # warm-up, discarded
            for m, pr, r in order:
                t0 = time.perf_counter(); p.stdin.write(f"{m} {pr} {r}\n".encode()); p.stdin.flush(); frame = codec.read_frame(p.stdout); t1 = time.perf_counter(); enc_s = float(p.stdout.readline()); head, upd = codec.decode(frame); t2 = time.perf_counter(); md = head["meta"]
                rows.append(dict(endpoint=name, rate_mbps=rate, model=m, profile=pr, rep=r, completion_s=t1 - t0, train_s=md["train_s"], encode_s=enc_s, decode_accept_s=t2 - t1, frame_bytes=len(frame), body_bytes=head["body_bytes"], rss_peak_mb=md["rss_peak_mb"], accepted=True))
            p.stdin.write(b"quit\n"); p.stdin.flush(); p.wait(timeout=30); json.dump(dict(rows=rows, shaper=notes), open(out, "w"))
    finally:
        if END[name][1] is not None and name != "pi4": notes["cleared"] = shape(name, None)
    json.dump(dict(rows=rows, shaper=notes), open(out, "w")); print(name, len(rows), "rows ->", out, notes.get("cleared", ""))
if __name__ == "__main__":
    name, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; rates = [None if x == "none" else float(x) for x in sys.argv[5].split(",")]; run(name, list(range(lo, hi)), out, rates)
