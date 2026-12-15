"""Pass-4 physical end-to-end FL episodes (workstation GPU + CPU processes, Pi 5, Pi 4, Pi 3) and the matching calibrated-replay prediction.
20 logical clients, 4 per device, at most one client per device per round; per-round egress shaping on the Pi 5 and Pi 3 from a preregistered
schedule; the Pi 4 is UNSHAPED. Unlike pass 3, the data partition and the set of defective clients change with every episode seed.
Usage: phys4.py ship | calibrate | physical <experiment> <arm> <episode> | replay <experiment> <arm> <episode>     (episode -1 = smoke seed)"""
import sys, os, io, json, time, subprocess, threading, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch, world4 as W, controllers4 as C
codec = W.codec; W2 = W.W2; H = W.HERE; PY = os.path.expanduser("~/research/arcs-opt/.venv/bin/python"); SSH = ["ssh", "-o", "BatchMode=yes"]; M = json.load(open(f"{H}/manifests/PHYSICAL_v1.json"))
DEVS = ["ws_gpu", "ws_cpu", "pi5", "pi4", "pi3"]; HOST = {"pi5": "pi5@pi5", "pi4": "pi4@pi4", "pi3": "pi3@pi3"}; RPY = {"pi5": "~/research/arcs-opt/.venv/bin/python", "pi4": "~/research/arcs-opt/.venv/bin/python", "pi3": "~/fl-client/.venv/bin/python"}
NCL = 20; DEVICE_OF = [i % 5 for i in range(NCL)]; REG = json.load(open(f"{H}/manifests/REGIMES_v2.json"))["regimes"]
def base_cfg(regime): return dict({k: REG[regime][k] for k in ("partition", "defect", "defect_rate") if k in REG[regime]}, **M["cfg"], n_clients=NCL, tier_counts=dict(ws_gpu=4, ws_cpu=4, pi5=4, pi4=4, pi3=4), one_per_device=True, device_of=DEVICE_OF, device_tiers=DEVS, K=5)
def make_env(ep_seed, table, regime):
    env = W.Env(base_cfg(regime), ep_seed, ep_seed, "heldout", "cuda:0"); env.tab = table["cnn"]; return env
def schedule(ep_seed, T=80):
    rng = np.random.default_rng(940000 + ep_seed); out = {}
    for d, med in M["shaped_median_mbps"].items():
        x = np.zeros(T); x[0] = rng.normal(0, M["shape_sigma"])
        for t in range(1, T): x[t] = M["shape_rho"] * x[t - 1] + math.sqrt(1 - M["shape_rho"] ** 2) * rng.normal(0, M["shape_sigma"])
        out[d] = [float(np.clip(round(med * math.exp(v), 2), 0.15, 8.0)) for v in x]
    return out
def shape(dev, rate):
    if dev == "pi3": cmd = "sudo -n /usr/local/sbin/fl-shape clear wlan0" if rate is None else f"sudo -n /usr/local/sbin/fl-shape set {rate} tbf wlan0"
    else:
        kbit = int(rate * 1000) if rate else 0; cmd = "sudo -n /usr/sbin/tc qdisc del dev wlan0 root 2>/dev/null; true" if rate is None else f"sudo -n /usr/sbin/tc qdisc replace dev wlan0 root tbf rate {kbit}kbit burst {max(3000, int(kbit * 1000 / 8 / 50))}b latency 500ms"
    return subprocess.run(SSH + [HOST[dev], cmd], capture_output=True, text=True, timeout=30).returncode
def phys_table():
    tab = W.cost_table(); cal = json.load(open(f"{H}/out/phys_calibration.json"))
    for d in DEVS: tab["cnn"]["tiers"][d] = dict(tab["cnn"]["tiers"][d], fixed_s=tab["cnn"]["tiers"][d]["fixed_s"] + cal["extra_fixed_s"][d], train_s=cal["train_s"][d])
    return tab
def patch_traces(env, sched):
    T = env.tr["bw"].shape[0]; env.tr["avail"][:] = True; env.tr["load"][:] = 1.0; env.tr["cnoise"][:] = 1.0; env.tr["tnoise"][:] = 1.0
    for i in range(NCL):
        d = DEVS[DEVICE_OF[i]]; env.tr["bw"][:, i] = np.array(sched[d][:T]) if d in sched else M["unshaped_mbps"]; env.tr["logbw_mu"][i] = math.log(M["shaped_median_mbps"].get(d, M["unshaped_mbps"]))
def controller(arm):
    if arm == "proxy_nominal": return C.Greedy("proxy", estimates="simple", name="greedy_proxy_nominal")
    return C.make(arm)
def base_images():
    raw = W2.W1._idx(f"{W2.W1.RAW}/train-images-idx3-ubyte", 16).reshape(-1, 784); Xu = raw[np.random.default_rng(12345).permutation(60000)[:50000]]; f = Xu.astype(np.float32) / 255; return Xu, float(f.mean()), float(f.std())
class Link:
    def __init__(self, dev):
        self.dev = dev; cmd = [PY, "-u", f"{H}/aopt4/phys_client4.py", f"{H}/out/phys_base.npz"] + (["cuda:0"] if dev == "ws_gpu" else ["cpu"]) if dev.startswith("ws") else SSH + [HOST[dev], f"{RPY[dev]} -u ~/arcsopt_pass4/phys_client4.py ~/arcsopt_pass4/phys_base.npz cpu"]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE); assert self.p.stdout.readline() == b"READY\n"; self.thread = None; self.res = None
    def init(self, env):
        arr = {}
        for c in range(NCL):
            if DEVS[DEVICE_OF[c]] == self.dev: arr[f"idx_{c}"] = env.parts[c].cpu().numpy().astype(np.int32); arr[f"y_{c}"] = env.ylocal[c].cpu().numpy().astype(np.int16)
        b = io.BytesIO(); np.savez(b, **arr); b = b.getvalue(); self.p.stdin.write(f"init {len(b)}\n".encode() + b); self.p.stdin.flush(); assert self.p.stdout.readline() == b"OK\n"
    def start(self, rnd, cl, prof, seed, model_frame, t0):
        def work():
            self.p.stdin.write(f"job {rnd} {cl} {prof} {seed} {len(model_frame)}\n".encode() + model_frame); self.p.stdin.flush(); fr = codec.read_frame(self.p.stdout); t1 = time.perf_counter(); enc = float(self.p.stdout.readline()); self.res = dict(frame=fr, completion=t1 - t0, encode_s=enc)
        self.res = None; self.thread = threading.Thread(target=work, daemon=True); self.thread.start()
    def busy(self): return self.thread is not None and self.thread.is_alive()
    def close(self):
        try: self.p.stdin.write(b"quit\n"); self.p.stdin.flush(); self.p.wait(timeout=20)
        except Exception: self.p.kill()
def ship():
    Xu, mu, sd = base_images(); D = W2.W1.data("cuda:0"); assert np.allclose((Xu[:50].astype(np.float32) / 255 - mu) / sd, D["Xtr"][:50].cpu().numpy(), atol=1e-5); np.savez(f"{H}/out/phys_base.npz", x=Xu, mu=mu, sd=sd)
    for d in HOST:
        subprocess.run(SSH + [HOST[d], "mkdir -p ~/arcsopt_pass4"], check=True); subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{H}/aopt4/phys_client4.py", os.path.expanduser("~/mlsys-arcs/pass3/aopt3/codec.py"), f"{H}/out/phys_base.npz", f"{HOST[d]}:arcsopt_pass4/"], check=True); print("shipped", d, flush=True)
def calibrate():
    """Unshaped calibration jobs (not part of any episode): 8 INT4 jobs per device, first 2 discarded -> this runtime's extra fixed overhead and train time."""
    tab = W.cost_table(); env = make_env(1, tab, "ordinary"); frame = codec.encode({k: v.cpu() for k, v in env.P.items()}, "FP32"); out = dict(extra_fixed_s={}, train_s={}, rows=[])
    for d in ("pi5", "pi3"): shape(d, None)
    for di, d in enumerate(DEVS):
        L = Link(d); L.init(env); cl = [c for c in range(NCL) if DEVICE_OF[c] == di]; comp = []; tr = []
        for j in range(8):
            t0 = time.perf_counter(); L.start(j, cl[j % 4], "INT4", 7, frame, t0); L.thread.join(); h, _ = codec.decode(L.res["frame"])
            if j >= 2: comp.append(L.res["completion"]); tr.append(h["meta"]["train_s"]); out["rows"].append(dict(device=d, completion_s=L.res["completion"], train_s=h["meta"]["train_s"], encode_s=L.res["encode_s"]))
        L.close(); T = tab["cnn"]["tiers"][d]; out["train_s"][d] = float(np.mean(tr)); out["extra_fixed_s"][d] = float(np.mean(comp) - np.mean(tr) - T["encode_s"]["INT4"] - T["fixed_s"]); print(d, "completion %.3f train %.3f extra fixed %.3f" % (np.mean(comp), np.mean(tr), out["extra_fixed_s"][d]), flush=True)
    json.dump(out, open(f"{H}/out/phys_calibration.json", "w"), indent=1)
def run(kind, exp, arm, ep):
    X = M["experiments"][exp]; regime = X["regime"]; ep_seed = M["smoke_seed"] if ep < 0 else X["episode_seeds"][ep]; out = f"{H}/out/phys/{kind}_{exp}_{arm.replace('+', '-')}_ep{ep if ep >= 0 else 'smoke'}.json"
    if os.path.exists(out): print("exists, skipped"); return
    tab = phys_table(); env = make_env(ep_seed, tab, regime); sched = schedule(ep_seed); patch_traces(env, sched); ctl = controller(arm); ctl.reset(None); c = env.cfg
    if kind == "replay":
        while not env.done:
            obs = env.observe(); act, rep = W.check(obs, ctl.act(obs)); env.step(act)
        s = env.summary(); s.update(kind=kind, arm=arm, episode=ep, seed=ep_seed, curve=env.curve, log=env.log); json.dump(s, open(out, "w")); print(kind, exp, arm, ep, "AUC %.4f fail %d succ %d" % (s["auc"], s["failures"], s["successes"]), flush=True); return
    links = {d: Link(d) for d in DEVS}; rate_now = {}
    try:
        for L in links.values(): L.init(env)
        while not env.done:
            t = env.t
            for d in sched:
                if rate_now.get(d) != sched[d][t]: shape(d, sched[d][t]); rate_now[d] = sched[d][t]
            obs = env.observe(); busy = {d for d in DEVS if links[d].busy()}
            for i in range(NCL):
                if DEVS[DEVICE_OF[i]] in busy: obs["avail"][i] = False
            act, rep = W.check(obs, ctl.act(obs)); frame = codec.encode({k: v.cpu() for k, v in env.P.items()}, "FP32"); t0 = time.perf_counter(); D = c["deadline_s"]
            for i, p in act: links[DEVS[DEVICE_OF[i]]].start(t, i, p, ep_seed, frame, t0)
            succ = []; fail = []; tmax = 0.0; rb = 0.0; ups = {}; losses = {}
            for i, p in act:
                L = links[DEVS[DEVICE_OF[i]]]; L.thread.join(timeout=max(0.0, D - (time.perf_counter() - t0)))
                if L.res is not None and L.res["completion"] <= D:
                    h, u = codec.decode(L.res["frame"]); assert h["meta"]["client"] == i and h["meta"]["round"] == t and h["profile"] == p; succ.append((i, p)); ups[i] = u; losses[i] = h["meta"]["loss"]; rb += len(L.res["frame"]); tmax = max(tmax, L.res["completion"])
                else: fail.append((i, p)); env.n_fail[i] += 1; tmax = D; rb += tab["cnn"]["frame_bytes"][p]
            if succ:
                cl = [i for i, _ in succ]; q = {k: torch.stack([ups[i][k] for i in cl]).to(env.dev) for k in env.P}; env.apply(cl, q)
                for i in cl: env.last_loss[i] = losses[i]; env.last_part[i] = t; env.n_part[i] += 1
            dt = (tmax if act else c["idle_tick_s"]); env.elapsed += dt; env.bytes += rb; env.t += 1
            if act: env.dts.append(dt)
            acc = env.evaluate() if succ else env.curve[-1][2]; env.curve.append((env.elapsed, env.bytes, acc))
            env.log.append(dict(round=t, selected=[(int(i), p) for i, p in act], success=[(int(i), p) for i, p in succ], failed=[(int(i), p) for i, p in fail], dt=dt, bytes=rb, acc=acc, no_contributor=not succ, rates={d: sched[d][t] for d in sched}, busy=sorted(busy),
                                completions={int(i): (links[DEVS[DEVICE_OF[i]]].res or {}).get("completion") for i, _ in act}, predicted={int(i): float(env.completion(i, p, t)) for i, p in act}))
            env.done = env.elapsed >= c["time_budget_s"] or (c["byte_cap"] - env.bytes) < tab["cnn"]["frame_bytes"]["INT4"] or env.t >= c["max_rounds"]
        for d in DEVS:
            if links[d].busy(): links[d].thread.join(timeout=30)
    finally:
        for d in sched: shape(d, None)
        for L in links.values(): L.close()
    s = env.summary(); s.update(kind=kind, arm=arm, episode=ep, seed=ep_seed, curve=env.curve, log=env.log); json.dump(s, open(out, "w")); print(kind, exp, arm, ep, "AUC %.4f fail %d succ %d rounds %d" % (s["auc"], s["failures"], s["successes"], s["rounds"]), flush=True)
if __name__ == "__main__":
    os.makedirs(f"{H}/out/phys", exist_ok=True)
    if sys.argv[1] == "ship": ship()
    elif sys.argv[1] == "calibrate": calibrate()
    else: run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
