"""Measured cost profile of a NEW model on the real devices, with the pass-6 physical client and runtime (not part of any episode).
Per device: real local-training jobs (first one discarded) with the profiles and shaping rates listed in the setup ('profile_jobs'); Pi links are shaped
at the stated rate, so the upload term of the cost model (link_ratio x 8 x frame bytes / rate) is known and the remaining fixed overhead (model download,
decode, protocol) can be separated. Jobs at the calibration rate fit the entry; jobs at other rates are held-out validation of the predicted completion.
Usage: profile6.py <setup> <dev,dev,...>     then     profile6.py <setup> build"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import phys6 as P
W, B, codec, H, M = P.W, P.B, P.codec, P.H, P.M
setup = sys.argv[1]; S = M["setups"][setup]; model = S["cfg"]["model"]; rows_f = f"{H}/out/profile_{setup}_rows.json"; LR = 1.045; CAL = S["profile_cal_rate_mbps"]
if sys.argv[2] != "build":
    W.use_cifar(); tab = W.cost_table(); tab[model] = dict(tiers={d: dict(train_s=1.0, encode_s={p: 0.0 for p in W.PROF}, fixed_s=0.0, link_ratio=1.0) for d in W.W2.TIERS}, frame_bytes={p: 1 for p in W.PROF}, body_bytes={p: 1 for p in W.PROF}, server_accept_s=0.0)
    env = P.make_env(S, 1, tab, M["calibration_regime"][S["workload"]]); frame = codec.encode({k: v.cpu() for k, v in env.P.items()}, "FP32"); devs = S["devices"]; rows = json.load(open(rows_f)) if os.path.exists(rows_f) else []
    if S["pinned"]: os.sched_setaffinity(0, {int(x) for x in P.PIN["server"].split(",")})
    for d in sys.argv[2].split(","):
        rows = [r for r in rows if r["device"] != d]; di = devs.index(d); L = P.Link(d, S, S["pinned"]); L.init(env, devs); cl = [c for c in range(env.N) if c % len(devs) == di]; gov = B.governor(d) if d in B.HOST else None
        for j, (p, rate) in enumerate(S["profile_jobs"].get(d, S["profile_jobs"]["default"])):
            if d in B.HOST: B.shape(d, rate, quiet=True)
            t0 = time.perf_counter(); L.start(j, cl[j % 4], p, 7, frame, t0); L.thread.join(); h, _ = codec.decode(L.res["frame"])
            if j >= 1: rows.append(dict(device=d, profile=p, rate_mbps=rate if d in B.HOST else None, completion_s=L.res["completion"], train_s=h["meta"]["train_s"], encode_s=L.res["encode_s"], frame_bytes=len(L.res["frame"]), governor=gov, loadavg=os.getloadavg()[0])); print(d, p, rate, "completion %.2f train %.2f encode %.3f" % (L.res["completion"], h["meta"]["train_s"], L.res["encode_s"]), flush=True)
        L.close()
        if d in B.HOST: B.shape(d, None, quiet=True); B.log(f"{d}: profiling jobs for {model} with tbf at the rates in setup {setup}; tbf removed at the end")
        json.dump(rows, open(rows_f, "w"), indent=1)
else:
    rows = json.load(open(rows_f)); tab = json.load(open(f"{H}/out/cost_table2.json")); fb = {p: int(np.mean([r["frame_bytes"] for r in rows if r["profile"] == p])) for p in W.PROF}; tiers = {}; val = []
    def up(r): return 0.0 if r["rate_mbps"] is None and r["device"].startswith("ws") else (LR * 8.0 * r["frame_bytes"] / (r["rate_mbps"] * 1e6) if r["rate_mbps"] else None)
    for d in sorted({r["device"] for r in rows}):
        R = [r for r in rows if r["device"] == d]; tr = float(np.mean([r["train_s"] for r in R])); enc = {p: float(np.mean([r["encode_s"] for r in R if r["profile"] == p])) for p in W.PROF if any(r["profile"] == p for r in R)}
        cal = [r for r in R if up(r) is not None and (r["rate_mbps"] in (None, CAL))]; fixed = float(np.mean([r["completion_s"] - r["train_s"] - r["encode_s"] - up(r) for r in cal])); tiers[d] = dict(train_s=tr, train_sd=float(np.std([r["train_s"] for r in R], ddof=1)), encode_s=enc, fixed_s=fixed, link_ratio=1.0 if d.startswith("ws") else LR, n_jobs=len(R), n_cal=len(cal))
        for r in R:
            if up(r) is not None and r not in cal: pred = tr + enc[r["profile"]] + fixed + up(r); val.append(dict(device=d, profile=r["profile"], rate_mbps=r["rate_mbps"], observed=r["completion_s"], predicted=pred, ratio=r["completion_s"] / pred))
    ref = max(tiers, key=lambda d: len(tiers[d]["encode_s"]))
    for d, T in tiers.items():
        for p in W.PROF: T["encode_s"].setdefault(p, tiers[ref]["encode_s"][p] * T["encode_s"]["INT4"] / tiers[ref]["encode_s"]["INT4"])
    P0 = W.nets6.init(model, 0, "cpu"); f4 = codec.encode(P0, "INT4"); t0 = time.perf_counter(); [codec.decode(f4) for _ in range(3)]; acc = (time.perf_counter() - t0) / 3
    tab[model] = dict(tiers=tiers, frame_bytes=fb, body_bytes={p: fb[p] - 4000 for p in W.PROF}, server_accept_s=acc, source=f"pass-6 profile, setup {setup}", validation=val); json.dump(tab, open(f"{H}/out/cost_table6.json", "w"), indent=1)
    json.dump(dict(setup=setup, extra_fixed_s={d: 0.0 for d in tiers}, train_s={d: tiers[d]["train_s"] for d in tiers}), open(f"{H}/out/phys_cal_{setup}.json", "w"), indent=1)
    for d, T in tiers.items(): print(d, "train %.2f s (sd %.2f) fixed %.2f s encode" % (T["train_s"], T["train_sd"], T["fixed_s"]), {p: round(v, 3) for p, v in T["encode_s"].items()}, "jobs", T["n_jobs"])
    print("frame bytes", fb, "server decode %.3f s" % acc); print("validation (other rates): n %d ratio mean %.3f min %.3f max %.3f" % (len(val), np.mean([v["ratio"] for v in val]), min(v["ratio"] for v in val), max(v["ratio"] for v in val)) if val else "no validation rows")
