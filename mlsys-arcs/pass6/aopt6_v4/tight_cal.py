"""Calibration for the deadline-tight hardware check (post hoc design step; no FL episode): ResNet-18 INT4 jobs on the three boards STARTED TOGETHER
(the concurrency of a real round), unshaped, governor 'performance', under h = 0, 1, 2, 4, 6 background busy-loop processes per board.
Gives per board: training time per load level (hence the load factor of each level) and the non-training time under concurrency.
Writes out/tight_cal.json. Usage: tight_cal.py [jobs-per-level]"""
import sys, time, json, numpy as np
sys.path.insert(0, __import__("os").path.expanduser("~/") + "mlsys-arcs/pass6/aopt6"); import phys6 as P
B = P.B; NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 2; LEVELS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2, 4, 6]; OUTF = sys.argv[3] if len(sys.argv) > 3 else "tight_cal.json"; BO = ("pi5", "pi4", "pi3")
P.W.use_cifar(); S = P.M["setups"]["ctl_cifar"]; tab = P.W.cost_table(); env = P.make_env(S, 1, tab, "cifarp_ordinary"); frame = P.codec.encode({k: v.cpu() for k, v in env.P.items()}, "FP32"); devs = S["devices"]
assert all(set(B.governor(d).split()) == {"performance"} for d in BO); B.log(f"tight_cal: unshaped concurrent ResNet-18 jobs under background load levels {LEVELS} (busy-loop processes per board); loads are stopped at the end")
L = {d: P.Link(d, S, True) for d in BO}; rows = []; j = 0
for l in L.values(): l.init(env, devs)
cl = {d: [c for c in range(env.N) if c % len(devs) == devs.index(d)] for d in BO}
try:
    for h in LEVELS:
        for d in BO: B.hog(d, h)
        time.sleep(5); assert all(B.hog_count(d) == h for d in BO)
        for k in range(NJ):
            tele = {}; [P.telemetry(d, tele) for d in BO]; t0 = time.perf_counter()
            for d in BO: L[d].start(j, cl[d][j % 4], "INT4", 7, frame, t0)
            for d in BO: L[d].thread.join(); hd, _ = P.codec.decode(L[d].res["frame"]); rows.append(dict(device=d, hogs=h, job=k, completion_s=L[d].res["completion"], train_s=hd["meta"]["train_s"], rest_s=L[d].res["completion"] - hd["meta"]["train_s"], telemetry=tele.get(d)))
            j += 1; print(h, k, {r["device"]: (round(r["train_s"], 1), round(r["rest_s"], 1)) for r in rows[-3:]}, flush=True)
finally:
    for d in BO: B.hog(d, 0)
    for l in L.values(): l.close()
    B.log("tight_cal: background loads stopped; hog processes left: " + str({d: B.hog_count(d) for d in BO}))
out = dict(levels=LEVELS, jobs_per_level=NJ, rows=rows, train_s={}, factor={}, rest_s={})
for d in BO:
    out["train_s"][d] = {str(h): float(np.mean([r["train_s"] for r in rows if r["device"] == d and r["hogs"] == h])) for h in LEVELS}; out["factor"][d] = {h: v / out["train_s"][d]["0"] for h, v in out["train_s"][d].items()}
    out["rest_s"][d] = {str(h): float(np.mean([r["rest_s"] for r in rows if r["device"] == d and r["hogs"] == h])) for h in LEVELS}
json.dump(out, open(__import__("os").path.expanduser("~/") + "mlsys-arcs/pass6/out/" + OUTF, "w"), indent=1); print(json.dumps({k: out[k] for k in ("train_s", "factor", "rest_s")}, indent=1))
