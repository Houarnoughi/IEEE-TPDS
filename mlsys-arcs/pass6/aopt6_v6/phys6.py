"""Pass-6 physical end-to-end FL episodes under a controlled testbed, and the matching calibrated-replay prediction.
Controlled setup ('ctl'): token-bucket shaping on ALL THREE Pi links (wlan0; independent per-round schedules from one distribution), governor fixed to
'performance' on every Pi core (set once by board.py, checked at the start of each episode), the two server-host clients pinned to dedicated physical
cores with taskset and the server process pinned to the remaining cores; host load recorded every round.
Other conditions, selected per experiment in manifests/PHYSICAL_v1.json: 'contended' (server-host clients not pinned, background replay jobs running, as
in passes 3-5), and experiments without the Pi 4. Workloads: Fashion-MNIST CNN (20 logical clients, 4 per device) and CIFAR-10 ResNet-18.
Usage: phys6.py ship <fmnist|cifar> | calibrate <setup> | physical <experiment> <arm> <episode> | replay <experiment> <arm> <episode>   (episode -1 = smoke seed)"""
import sys, os, io, json, time, subprocess, threading, math, signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch, world6 as W, controllers6 as C, board as B
codec = W.codec; H = W.HERE; PY = os.path.expanduser("~/research/arcs-opt/.venv/bin/python"); SSH = B.SSH; M = json.load(open(f"{H}/manifests/PHYSICAL_v1.json")); REG = json.load(open(f"{H}/manifests/REGIMES_v1.json"))["regimes"]
if os.path.exists(f"{H}/manifests/PHYSICAL_tight_v1.json"):          # deadline-tight hardware check (separate manifest; adds new setups and experiments only)
    _MT = json.load(open(f"{H}/manifests/PHYSICAL_tight_v1.json")); assert not set(_MT["setups"]) & set(M["setups"]) and not set(_MT["experiments"]) & set(M["experiments"]); M["setups"].update(_MT["setups"]); M["experiments"].update(_MT["experiments"])
for _f in sorted(os.listdir(f"{H}/manifests")):          # frozen addenda (new experiments and setups only; names must not exist yet)
    if _f.startswith("PHYSICAL_addendum_") and _f.endswith(".json"):
        _MA = json.load(open(f"{H}/manifests/{_f}")); assert not set(_MA.get("setups", {})) & set(M["setups"]) and not set(_MA["experiments"]) & set(M["experiments"]), _f; M["setups"].update(_MA.get("setups", {})); M["experiments"].update(_MA["experiments"])
if os.path.exists(f"{H}/manifests/PHYSICAL_tight_dev.json"):         # development candidates of the deadline-tight check (replay only)
    _MD = json.load(open(f"{H}/manifests/PHYSICAL_tight_dev.json")); M["setups"].update({k: v for k, v in _MD["setups"].items() if k not in M["setups"]}); M["experiments"].update({k: v for k, v in _MD["experiments"].items() if k not in M["experiments"]})
RPY = {"pi5": "~/research/arcs-opt/.venv/bin/python", "pi4": "~/research/arcs-opt/.venv/bin/python", "pi3": "~/fl-client/.venv/bin/python"}; PIN = M["pinning"]
fname = lambda a: a.replace("+", "-").replace(":", "_").replace("@", "_at_")
def setup_of(exp): return M["setups"][M["experiments"][exp]["setup"]]
def base_cfg(S, regime):
    devs = S["devices"]; ncl = 4 * len(devs); r = {k: v for k, v in REG[regime].items() if k in ("partition", "defect", "defect_rate", "lr", "model")}
    return dict(r, **S["cfg"], n_clients=ncl, tier_counts={t: (4 if t in devs else 0) for t in W.W2.TIERS}, one_per_device=True, device_of=[i % len(devs) for i in range(ncl)], device_tiers=devs, K=len(devs))
def make_env(S, ep_seed, table, regime, extra=None):
    env = W.Env(dict(base_cfg(S, regime), **(extra or {})), ep_seed, ep_seed, "heldout", os.environ.get("ARCS_SERVER_DEV", "cuda:0"), table); return env          # ARCS_SERVER_DEV: only to spread replay-only runs over GPUs
def schedule(S, ep_seed, T=80):
    """Shaping schedule (Mbit/s per round) for every shaped device: log-AR(1) around the device's median, clipped."""
    rng = np.random.default_rng(940000 + ep_seed); out = {}
    for d, med in S["shaped_median_mbps"].items():
        x = np.zeros(T); x[0] = rng.normal(0, S["shape_sigma"])
        for t in range(1, T): x[t] = S["shape_rho"] * x[t - 1] + math.sqrt(1 - S["shape_rho"] ** 2) * rng.normal(0, S["shape_sigma"])
        out[d] = [float(np.clip(round(med * math.exp(v), 2), S["shape_clip"][0], S["shape_clip"][1])) for v in x]
    return out
def load_schedule(S, ep_seed, T=80):
    """Background-load schedule of the deadline-tight check: per board, the replay's load-factor process (1 + scale * |AR(1) normal|), mapped each
    round to the nearest calibrated load level (number of busy-loop processes). Returns {board: [level index per round]}, {board: [factor per level]}."""
    if "load" not in S: return None, None
    Lc = S["load"]; cal = json.load(open(f"{H}/out/tight_cal.json")); rng = np.random.default_rng(950000 + ep_seed); lev = {}; fac = {}
    for d in Lc["boards"]:
        f = [cal["factor"][d][str(h)] for h in Lc["levels"]]; z = np.zeros(T); z[0] = rng.normal(0, Lc["sigma"])
        for t in range(1, T): z[t] = Lc["rho"] * z[t - 1] + math.sqrt(1 - Lc["rho"] ** 2) * rng.normal(0, Lc["sigma"])
        lev[d] = [int(np.argmin([abs(x - (1.0 + Lc["scale"] * abs(v))) for x in f])) for v in z]; fac[d] = f
    return lev, fac
def patch_load(env, S, lev, fac):
    devs = S["devices"]
    for i in range(env.N):
        d = devs[i % len(devs)]
        if d in lev: env.tr["load"][:, i] = np.array([fac[d][k] for k in lev[d][: env.tr["load"].shape[0]]])
def phys_table(setup):
    tab = W.cost_table(); cal = json.load(open(f"{H}/out/phys_cal_{setup}.json")); model = M["setups"][setup]["cfg"]["model"]
    for d in cal["train_s"]: tab[model]["tiers"][d] = dict(tab[model]["tiers"][d], fixed_s=tab[model]["tiers"][d]["fixed_s"] + cal["extra_fixed_s"][d], train_s=cal["train_s"][d])
    return tab
def patch_traces(env, S, sched):
    T = env.tr["bw"].shape[0]; env.tr["avail"][:] = True; env.tr["load"][:] = 1.0; env.tr["cnoise"][:] = 1.0; env.tr["tnoise"][:] = 1.0; devs = S["devices"]
    for i in range(env.N):
        d = devs[i % len(devs)]; env.tr["bw"][:, i] = np.array(sched[d][:T]) if d in sched else S["unshaped_mbps"]; env.tr["logbw_mu"][i] = math.log(S["shaped_median_mbps"].get(d, S["unshaped_mbps"]))
def base_images(workload):
    if workload == "cifar": Z = W.cifar_arrays(); return Z["xtr"], Z["mu"], Z["sd"]
    raw = W.W1._idx(f"{W.W1.RAW}/train-images-idx3-ubyte", 16).reshape(-1, 784); Xu = raw[np.random.default_rng(12345).permutation(60000)[:50000]]; f = Xu.astype(np.float32) / 255; return Xu, float(f.mean()), float(f.std())
def cpu_busy():
    out = {}
    for l in open("/proc/stat"):
        if l.startswith("cpu") and l[3].isdigit(): v = [int(x) for x in l.split()[1:9]]; out[int(l.split()[0][3:])] = (sum(v) - v[3] - v[4], sum(v))
    return out
class Link:
    def __init__(self, dev, S, pinned):
        c = S["cfg"]; wl = S["workload"]; args = [c["model"], str(W.STEPS[c["model"]]), str(c["lr"])]; self.dev = dev
        if dev.startswith("ws"): cmd = (["taskset", "-c", PIN[dev]] if pinned else []) + [PY, "-u", f"{H}/aopt6/phys_client6.py", f"{H}/out/phys_base_{wl}.npz", "cuda:0" if dev == "ws_gpu" else "cpu"] + args
        else: cmd = SSH + [B.HOST[dev], f"{RPY[dev]} -u ~/arcsopt_pass6/phys_client6.py ~/arcsopt_pass6/phys_base_{wl}.npz cpu " + " ".join(args)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE); assert self.p.stdout.readline() == b"READY\n", dev; self.thread = None; self.res = None
    def init(self, env, devs):
        arr = {}
        for c in range(env.N):
            if devs[c % len(devs)] == self.dev: arr[f"idx_{c}"] = env.parts[c].cpu().numpy().astype(np.int32); arr[f"y_{c}"] = env.ylocal[c].cpu().numpy().astype(np.int16)
        b = io.BytesIO(); np.savez(b, **arr); b = b.getvalue(); self.p.stdin.write(f"init {len(b)}\n".encode() + b); self.p.stdin.flush(); assert self.p.stdout.readline() == b"OK\n"
    def start(self, rnd, cl, prof, seed, model_frame, t0):
        def work():
            self.p.stdin.write(f"job {rnd} {cl} {prof} {seed} {len(model_frame)}\n".encode() + model_frame); self.p.stdin.flush(); fr = codec.read_frame(self.p.stdout); t1 = time.perf_counter(); enc = float(self.p.stdout.readline()); self.res = dict(frame=fr, completion=t1 - t0, encode_s=enc)
        self.res = None; self.thread = threading.Thread(target=work, daemon=True); self.thread.start()
    def busy(self): return self.thread is not None and self.thread.is_alive()
    def close(self):
        try: self.p.stdin.write(b"quit\n"); self.p.stdin.flush(); self.p.wait(timeout=20)
        except Exception: self.p.kill()
def telemetry(dev, out):
    """Read-only board state for the per-round record: CPU temperature (C), ARM clock (Hz), throttle flags (hex), cpu0 frequency (kHz), load average and memory."""
    try:
        rc, o, e = B.sh(dev, "vcgencmd measure_temp; vcgencmd measure_clock arm; vcgencmd get_throttled; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq; cut -d' ' -f1-3 /proc/loadavg; grep -E '^(MemAvailable|SwapFree|SwapTotal):' /proc/meminfo | tr -s ' ' | cut -d' ' -f2 | tr '\\n' ' '", timeout=15); L = o.split("\n")
        out[dev] = dict(temp_c=float(L[0].split("=")[1].split("'")[0]), arm_clock_hz=int(L[1].split("=")[1]), throttled=L[2].split("=")[1], cpu0_khz=int(L[3]))
        try: la = [float(x) for x in L[4].split()]; mm = [int(x) for x in L[5].split()]; out[dev].update(loadavg_1m=la[0], loadavg_5m=la[1], mem_available_mb=mm[0] / 1024.0, swap_used_mb=(mm[1] - mm[2]) / 1024.0)          # CPU load and memory of the board (added for the upgraded loaded check)
        except Exception: pass
    except Exception as ex: out[dev] = dict(error=str(ex)[:80])
def ship(workload):
    Xu, mu, sd = base_images(workload); np.savez(f"{H}/out/phys_base_{workload}.npz", x=Xu, mu=mu, sd=sd)
    for d in B.HOST:
        subprocess.run(SSH + [B.HOST[d], "mkdir -p ~/arcsopt_pass6"], check=True); subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{H}/aopt6/phys_client6.py", f"{H}/aopt6/codec.py", f"{H}/aopt6/nets6.py", f"{H}/out/phys_base_{workload}.npz", f"{B.HOST[d]}:arcsopt_pass6/"], check=True); B.log(f"{d}: copied phys_client6.py, codec.py, nets6.py, phys_base_{workload}.npz to ~/arcsopt_pass6 (files only)"); print("shipped", d, flush=True)
def conditions(S, start=True, procs=None):
    """Applies or removes the host-side condition of a setup (server affinity, background load)."""
    if start:
        if S["pinned"]: os.sched_setaffinity(0, {int(x) for x in PIN["server"].split(",")})
        return [subprocess.Popen([PY, f"{H}/aopt6/bgload.py", str(j % 2)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for j in range(S.get("background_jobs", 0))]
    for p in procs or []: p.send_signal(signal.SIGTERM)
def calibrate(setup):
    """Unshaped calibration jobs under the setup's own host condition (not part of any episode): per device, jobs with the listed profiles; the first is
    discarded. Gives this runtime's train time and extra fixed overhead relative to the cost table (for a new model: the cost-table entry itself)."""
    S = M["setups"][setup]; tab = W.cost_table(); model = S["cfg"]["model"]; regime = M["calibration_regime"][S["workload"]]; new = model not in tab
    if S["workload"] == "cifar": W.use_cifar()
    if new: tab[model] = dict(tiers={d: dict(train_s=1.0, encode_s={p: 0.0 for p in W.PROF}, fixed_s=0.0, link_ratio=1.0) for d in W.W2.TIERS}, frame_bytes={p: 1 for p in W.PROF}, body_bytes={p: 1 for p in W.PROF}, server_accept_s=0.0)
    env = make_env(S, 1, tab, regime); frame = codec.encode({k: v.cpu() for k, v in env.P.items()}, "FP32"); out = dict(setup=setup, extra_fixed_s={}, train_s={}, encode_s={}, completion_s={}, rows=[], frame_bytes={}, governor={}, loadavg=[]); devs = S["devices"]; bg = conditions(S); time.sleep(20 if bg else 0)
    for d in B.HOST: B.shape(d, None, quiet=True)
    try:
        for di, d in enumerate(devs):
            if d in B.HOST: out["governor"][d] = B.governor(d)
            L = Link(d, S, S["pinned"]); L.init(env, devs); cl = [c for c in range(env.N) if c % len(devs) == di]; profs = S["calibration_profiles"].get(d, S["calibration_profiles"]["default"]); rows = []
            for j, p in enumerate(profs):
                t0 = time.perf_counter(); L.start(j, cl[j % 4], p, 7, frame, t0); L.thread.join(); h, _ = codec.decode(L.res["frame"]); out["frame_bytes"][p] = len(L.res["frame"])
                if j >= 1: rows.append(dict(device=d, profile=p, completion_s=L.res["completion"], train_s=h["meta"]["train_s"], encode_s=L.res["encode_s"], frame_bytes=len(L.res["frame"]))); out["loadavg"].append(os.getloadavg()[0])
            L.close(); out["rows"] += rows; T = tab[model]["tiers"][d]; out["train_s"][d] = float(np.mean([r["train_s"] for r in rows])); out["encode_s"][d] = {p: float(np.mean([r["encode_s"] for r in rows if r["profile"] == p])) for p in set(r["profile"] for r in rows)}
            i4 = [r for r in rows if r["profile"] == "INT4"]; out["completion_s"][d] = float(np.mean([r["completion_s"] for r in i4])); out["extra_fixed_s"][d] = float(np.mean([r["completion_s"] - r["train_s"] - r["encode_s"] for r in i4]) - (0.0 if new else T["fixed_s"] + 0.0))
            if not new: out["extra_fixed_s"][d] = float(np.mean([r["completion_s"] for r in i4]) - np.mean([r["train_s"] for r in i4]) - T["encode_s"]["INT4"] - T["fixed_s"])
            print(d, "completion %.3f train %.3f extra fixed %.3f" % (out["completion_s"][d], out["train_s"][d], out["extra_fixed_s"][d]), {p: round(v, 3) for p, v in out["encode_s"][d].items()}, flush=True)
    finally: conditions(S, False, bg)
    json.dump(out, open(f"{H}/out/phys_cal_{setup}.json", "w"), indent=1)
def run(kind, exp, arm, ep, rep=0):
    X = M["experiments"][exp]; S = setup_of(exp); regime = X["regime"]; ep_seed = M["smoke_seed"] if ep < 0 else X["episode_seeds"][ep]; BUSY = kind == "replay" and bool(os.environ.get("ARCS_BUSY")); out = f"{H}/out/phys/{kind}_{exp}_{fname(arm)}_ep{ep if ep >= 0 else 'smoke'}{'' if not rep else '_r%d' % rep}{'_busy' if BUSY else ''}.json"; devs = S["devices"]          # ARCS_BUSY=1 (replay only, post hoc): a late job keeps its device busy
    if os.path.exists(out): print("exists, skipped"); return
    if S["workload"] == "cifar": W.use_cifar()
    tab = phys_table(X["setup"]); ctl, extra = C.make(arm, ep_seed); env = make_env(S, ep_seed, tab, regime, dict(extra, busy_carry=True) if BUSY else extra); sched = schedule(S, ep_seed); patch_traces(env, S, sched); lev, fac = load_schedule(S, ep_seed)
    if lev: patch_load(env, S, lev, fac)
    ctl.reset(env.observe()); c = env.cfg
    if kind == "replay":
        if rep: env.seed = ep_seed + 100000 * rep                    # replicate: same partition, model and schedule, different local mini-batch draws
        while not env.done:
            obs = env.observe(); act, _ = W.check(obs, ctl.act(obs)); env.step(act)
        s = env.summary(); s.update(kind=kind, arm=arm, episode=ep, seed=ep_seed, rep=rep, sys=W.sysmetrics(env), curve=env.curve, log=env.log); json.dump(s, open(out, "w"), default=float); print(kind, exp, arm, ep, "AUC %.4f fail %d succ %d" % (s["auc"], s["failures"], s["successes"]), flush=True); return
    gov = {d: B.governor(d) for d in devs if d in B.HOST}; assert all(set(g.split()) == {S["governor"]} for g in gov.values()), gov
    bg = conditions(S); time.sleep(20 if bg else 0); links = {d: Link(d, S, S["pinned"]) for d in devs}; rate_now = {}; cb0 = cpu_busy(); loads = []; NCL = env.N; nshape = 0; hog_now = {}
    os.makedirs(f"{H}/out/phys_partial", exist_ok=True); part = f"{H}/out/phys_partial/{kind}_{exp}_{fname(arm)}_ep{ep}_{int(time.time())}.jsonl"
    try:
        for L in links.values(): L.init(env, devs)
        while not env.done:
            t = env.t
            for d in sched:
                if d in devs and rate_now.get(d) != sched[d][t]: B.shape(d, sched[d][t], quiet=True); rate_now[d] = sched[d][t]; nshape += 1
            for d in (lev or {}):                      # background load level of this round (deadline-tight check only)
                h = S["load"]["levels"][lev[d][t]]
                if hog_now.get(d) != h: B.hog(d, h); hog_now[d] = h
            obs = env.observe(); busy = {d for d in devs if links[d].busy()}
            tele = {}; tth = [threading.Thread(target=telemetry, args=(d, tele), daemon=True) for d in devs if d in B.HOST]; [x.start() for x in tth]          # board temperature, ARM clock, throttle flags (read-only; added 2026-11-25)
            for i in range(NCL):
                if devs[i % len(devs)] in busy: obs["avail"][i] = False
            td = time.perf_counter(); act, _ = W.check(obs, ctl.act(obs)); dms = 1e3 * (time.perf_counter() - td); frame = codec.encode({k: v.cpu() for k, v in env.P.items()}, "FP32"); t0 = time.perf_counter(); D = c["deadline_s"]
            for i, p in act: links[devs[i % len(devs)]].start(t, i, p, ep_seed, frame, t0)
            succ = []; fail = []; tmax = 0.0; rb = 0.0; ups = {}; losses = {}; okb = 0; apply_ms = None
            for i, p in act:
                L = links[devs[i % len(devs)]]; L.thread.join(timeout=max(0.0, D - (time.perf_counter() - t0)))
                if L.res is not None and L.res["completion"] <= D:
                    h, u = codec.decode(L.res["frame"]); assert h["meta"]["client"] == i and h["meta"]["round"] == t and h["profile"] == p; succ.append((i, p)); ups[i] = u; losses[i] = h["meta"]["loss"]; rb += len(L.res["frame"]); okb += len(L.res["frame"]); tmax = max(tmax, L.res["completion"])
                else: fail.append((i, p)); env.n_fail[i] += 1; tmax = D; rb += tab[env.model]["frame_bytes"][p]
            if succ:
                cl = [i for i, _ in succ]; q = {k: torch.stack([ups[i][k] for i in cl]).to(env.dev) for k in env.P}; torch.cuda.synchronize(); ta = time.perf_counter(); env.apply(cl, q); torch.cuda.synchronize(); apply_ms = 1e3 * (time.perf_counter() - ta)      # measurement only (added during the queue, see report): server aggregation + scoring wall time
                for i in cl: env.last_loss[i] = losses[i]; env.last_part[i] = t; env.n_part[i] += 1; env.last_dur[i] = links[devs[i % len(devs)]].res["completion"]
            for i, _ in fail: env.last_dur[i] = D * 1.5
            dt = (tmax if act else c["idle_tick_s"]); env.elapsed += dt; env.bytes += rb; env.t += 1; loads.append(os.getloadavg()[0])
            if act: env.dts.append(dt)
            acc = env.evaluate() if succ else env.curve[-1][2]; env.curve.append((env.elapsed, env.bytes, acc))
            env.log.append(dict(round=t, selected=[(int(i), p) for i, p in act], success=[(int(i), p) for i, p in succ], failed=[(int(i), p) for i, p in fail], dt=dt, bytes=rb, bytes_ok=okb, acc=acc, no_contributor=not succ, rates={d: sched[d][t] for d in sched if d in devs}, load_hogs=dict(hog_now), load_factor={d: fac[d][lev[d][t]] for d in (lev or {})}, busy=sorted(busy), decision_ms=dms, loadavg=loads[-1], server_apply_ms=apply_ms,
                                completions={int(i): (links[devs[i % len(devs)]].res or {}).get("completion") for i, _ in act}, predicted={int(i): float(env.completion(i, p, t)) for i, p in act}))
            [x.join(timeout=20) for x in tth]; env.log[-1]["telemetry"] = tele
            with open(part, "a") as fh: fh.write(json.dumps(dict(env.log[-1], elapsed=env.elapsed, wall=time.time()), default=float) + "\n")      # FIX (2026-11-25): per-round record written after every round, so a lost board keeps the partial episode
            env.done = env.elapsed >= c["time_budget_s"] or (c["byte_cap"] - env.bytes) < tab[env.model]["frame_bytes"]["INT4"] or env.t >= c["max_rounds"]
        for d in devs:
            if links[d].busy(): links[d].thread.join(timeout=max(30, 2 * c["deadline_s"]))
    finally:
        for d in sched:
            if d in devs: B.shape(d, None, quiet=True)
        for d in (lev or {}): B.hog(d, 0)
        for L in links.values(): L.close()
        conditions(S, False, bg); B.log(f"episode {kind}_{exp}_{fname(arm)}_ep{ep}: {nshape} per-round tbf changes on wlan0 of {[d for d in sched if d in devs]} (schedule seed {ep_seed}); tbf removed at the end; governors {gov}")
    cb1 = cpu_busy(); util = {k: round((cb1[k][0] - cb0[k][0]) / max(1, cb1[k][1] - cb0[k][1]), 3) for k in cb0}
    s = env.summary(); s.update(kind=kind, arm=arm, episode=ep, seed=ep_seed, curve=env.curve, log=env.log, host=dict(loadavg_mean=float(np.mean(loads)), loadavg_max=float(np.max(loads)), cpu_util=util, pinned=S["pinned"], background_jobs=S.get("background_jobs", 0)), governor=gov, devices=devs)
    json.dump(s, open(out, "w"), default=float); print(kind, exp, arm, ep, "AUC %.4f fail %d succ %d rounds %d load %.1f" % (s["auc"], s["failures"], s["successes"], s["rounds"], np.mean(loads)), flush=True)
if __name__ == "__main__":
    os.makedirs(f"{H}/out/phys", exist_ok=True)
    if sys.argv[1] == "ship": ship(sys.argv[2])
    elif sys.argv[1] == "calibrate": calibrate(sys.argv[2])
    else: run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 0)
