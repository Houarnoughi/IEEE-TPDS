"""POST HOC check: is the smallest upload profile free? Replay on development seeds with a loose deadline (no late upload) and no byte limit; every
round the same rule picks the K available clients with the highest naive utility, and ALL of them upload with one fixed profile (FP32, INT8 or INT4).
Outputs per run: TAA under the regime's time budget (larger uploads make rounds longer), accuracy after each round (isolates the accuracy cost of
the quantisation itself), bytes. Usage: profile_fixed.py <cnn|resnet> <gpu> <seed0> <seed1>"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world6 as W, controllers6 as C
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]; wl = sys.argv[1]; dev = f"cuda:{sys.argv[2]}"; O = f"{W.HERE}/out/profile_fixed"; os.makedirs(O, exist_ok=True)
if wl == "resnet": W.use_cifar(); reg = "cifarp_ordinary"
else: reg = "ordinary"
cfg = dict(REG[reg]); cfg.pop("target", None)
class Fixed(C.C3.Base):
    def __init__(self, p): self.p = p; self.name = "fixed_" + p
    def act(self, obs):
        cl = [i for i in range(obs["N"]) if obs["avail"][i]]; u = C.C5.utility(obs, "proxy", cl); return [(i, self.p) for i in sorted(cl, key=lambda i: -u[i])[: obs["cfg"]["K"]]]
for s in range(int(sys.argv[3]), int(sys.argv[4]) + 1):
    for p in ("FP32", "INT8", "INT4"):
        out = f"{O}/{wl}_{p}_s{s}.json"
        if os.path.exists(out): continue
        env = W.Env(cfg, s, s, "dev", dev); T0 = env.cfg["time_budget_s"]; env.cfg.update(deadline_s=1e6, byte_cap=1e15, round_bytes=1e15, max_rounds=400); ctl = Fixed(p); ctl.reset(env.observe()); late = 0; n = 0
        while not env.done:
            obs = env.observe(); act = ctl.act(obs)
            if not act: env.step([]); continue
            rec = env.step(act); late += len(rec["failed"]); n += len(act)
        s_ = env.summary(); json.dump(dict(auc=s_["auc"], final_acc=s_["final_acc"], rounds=s_["rounds"], bytes=s_["bytes"], late=late, jobs=n, curve=[(float(a), float(b), float(c)) for a, b, c in env.curve], time_budget=T0, profile=p, seed=s), open(out, "w")); print(wl, p, s, "TAA %.4f rounds %d late %d" % (s_["auc"], s_["rounds"], late), flush=True)
