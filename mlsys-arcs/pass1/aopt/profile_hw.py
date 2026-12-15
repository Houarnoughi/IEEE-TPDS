"""Workstation side of physical profiling: drives prof.py on each endpoint over a persistent pipe/SSH channel and times, on the
workstation monotonic clock, go -> complete frame (end-to-end completion), then decode+checksum (server acceptance)."""
import sys, os, json, time, subprocess, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import codec
PY = os.path.expanduser("~/research/arcs-opt/.venv/bin/python"); HERE = os.path.dirname(os.path.abspath(__file__))
END = {"ws_gpu": [PY, "-u", f"{HERE}/prof.py", "cuda:0"], "ws_cpu": [PY, "-u", f"{HERE}/prof.py", "cpu"],
       "pi5": ["ssh", "-o", "BatchMode=yes", "pi5@pi5", "~/research/arcs-opt/.venv/bin/python -u ~/arcsopt_pass1/prof.py cpu"],
       "pi4": ["ssh", "-o", "BatchMode=yes", "pi4@pi4", "~/research/arcs-opt/.venv/bin/python -u ~/arcsopt_pass1/prof.py cpu"],
       "pi3": ["ssh", "-o", "BatchMode=yes", "pi3@pi3", "~/fl-client/.venv/bin/python -u ~/arcsopt_pass1/prof.py cpu"]}
def run(name, reps, out, seed):
    p = subprocess.Popen(END[name], stdin=subprocess.PIPE, stdout=subprocess.PIPE); assert p.stdout.readline() == b"READY\n"
    order = [(pr, r) for r in reps for pr in codec.PROFILES]; random.Random(seed).shuffle(order); rows = []
    for w in range(3): p.stdin.write(b"FP32 -1\n"); p.stdin.flush(); codec.read_frame(p.stdout); p.stdout.readline()        # warm-up, discarded
    for pr, r in order:
        t0 = time.perf_counter(); p.stdin.write(f"{pr} {r}\n".encode()); p.stdin.flush(); frame = codec.read_frame(p.stdout); t1 = time.perf_counter(); enc_s = float(p.stdout.readline())
        head, upd = codec.decode(frame); t2 = time.perf_counter(); m = head["meta"]
        rows.append(dict(endpoint=name, profile=pr, rep=r, completion_s=t1 - t0, train_s=m["train_s"], encode_s=enc_s, decode_accept_s=t2 - t1, frame_bytes=len(frame), body_bytes=head["body_bytes"],
                         rss_peak_mb=m["rss_peak_mb"], cuda_peak_mb=m["cuda_peak_mb"], threads=m["threads"], accepted=True))
    p.stdin.write(b"quit\n"); p.stdin.flush(); p.wait(timeout=30); json.dump(rows, open(out, "w"), indent=0); print(name, len(rows), "rows ->", out)
if __name__ == "__main__":
    name, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; run(name, list(range(lo, hi)), out, seed=lo)
