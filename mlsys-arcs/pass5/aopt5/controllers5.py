"""Pass-5 controllers. Arms are strings  <signal>[+div][@option]:
  signals  proxy | learned3 | lcval, lc, ... (frozen pass-4 value models) | m:<name> (pass-5 value model out/value_model_<name>.pt)
           rule:<kind>:<x>  SIMPLE RULE (rival explanation): base value sqrt(n) * staleness, down-ranked by recent local loss. z_i = robust z-score
                            of the client's last reported loss among clients seen so far (unseen: 0). kind 'excl': value x0.05 if z_i > x;
                            kind 'inv': value x exp(-x * clip(z_i, -3, 3)).
           fltrust          history trust score (EMA of ReLU cosine to the server's root-dataset update) used as the selection signal
  +div     class-coverage decode of pass 4 (uses the label distribution inferred from each client's output-bias update)
  @option  environment options: pool (pass-4 test-file V), mis25 (25% of V labels wrong), shift (V has classes 0-4 only),
           fltrust (FLTrust aggregation), clipfl:<p> (ClipFL-style ranked aggregation for 10 rounds, then pruning of share p), nominal (nominal cost estimates)
cpsat:<signal> is the one-round CP-SAT solver with the same values (no coverage step)."""
from __future__ import annotations
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world5 as W
import controllers4 as C4
C3 = C4.C3; C2 = C3.C2; PROF = W.PROF; DEFAULT_W = C4.DEFAULT_W; _M = {}
def p5model(name):
    import torch
    if name not in _M: _M[name] = torch.load(f"{W.HERE}/out/value_model_{name}.pt", weights_only=False)
    return _M[name]


def utility(obs, signal, clients):
    cl = list(clients); N = obs["N"]; n = obs["n"] / obs["n"].mean(); stale = 1 + 0.5 * obs["age"] / 10.0
    if signal.startswith("rule:"):
        _, kind, x = signal.split(":"); x = float(x); seen = obs["n_part"] > 0; z = np.zeros(N)
        if seen.sum() >= 3: ll = obs["last_loss"]; med = np.median(ll[seen]); mad = 1.4826 * np.median(np.abs(ll[seen] - med)) + 1e-6; z = np.where(seen, (ll - med) / mad, 0.0)
        u = np.sqrt(n) * stale * (np.where(z > x, 0.05, 1.0) if kind == "excl" else np.exp(-x * np.clip(z, -3, 3)))
    elif signal == "fltrust":
        a = obs["ts"]; seen = ~np.isnan(a); prior = float(np.mean(a[seen])) if seen.any() else 0.5; u = np.sqrt(n) * np.where(seen, a, prior) * stale
        if len(cl) > 1: lo, hi = min(u[i] for i in cl), max(u[i] for i in cl); u = u - lo + 0.05 * max(hi - lo, 1e-9)
    elif signal.startswith("m:"):
        import torch
        m = p5model(signal[2:]); X = torch.tensor([W.features(obs, i) for i in range(N)], dtype=torch.float32)[:, m["cols"]]
        with torch.no_grad(): u = m["net"]((X - m["mu"]) / m["sd"])[:, 0].numpy().astype(float)
        if len(cl) > 1: lo, hi = min(u[i] for i in cl), max(u[i] for i in cl); u = u - lo + 0.05 * max(hi - lo, 1e-9)
    else: return np.where(obs["pruned"], 0.0, C4.utility(obs, signal, cl))
    u = np.where(obs["pruned"], 0.0, u); pos = [u[i] for i in cl if u[i] > 0]; return u / (float(np.mean(pos)) if pos else 1.0)


def values(obs, w, signal, estimates="measured"):
    cl = [i for i in range(obs["N"]) if W.feasible(obs, i) and not obs["pruned"][i]]; u = utility(obs, signal, cl); q = {"FP32": 1.0, "INT8": w["q8"], "INT4": w["q4"]}; V = {}
    for i in cl:
        if u[i] <= 0: continue
        for p in PROF: P = C3.p_success(obs, i, p, estimates); V[(i, p)] = u[i] * q[p] * P - w["w_r"] * (1 - P)
    return V


def greedy_decode(obs, w, signal, estimates="measured", div=0.0):
    V = values(obs, w, signal, estimates); fb = obs["table"]["frame_bytes"]; cap = obs["round_budget"]; opd = obs.get("one_per_device"); used = set(); dev = set(); b = 0.0; sel = []
    if not div:
        for (i, p), v in sorted(V.items(), key=lambda kv: -kv[1] / fb[kv[0][1]]):
            if v <= 0 or i in used or len(sel) >= obs["cfg"]["K"] or b + fb[p] > cap or (opd and obs["device_of"][i] in dev): continue
            sel.append((i, p)); used.add(i); b += fb[p]; dev.add(obs["device_of"][i] if opd else None)
        return sel
    pi = np.where(np.isnan(obs["pi"]), 0.1, obs["pi"]); cover = np.zeros(10)
    while len(sel) < obs["cfg"]["K"]:
        best = None
        for (i, p), v in V.items():
            if v <= 0 or i in used or b + fb[p] > cap or (opd and obs["device_of"][i] in dev): continue
            s = v * float((pi[i] / (1.0 + cover)).sum()) ** div / fb[p]
            if best is None or s > best[0]: best = (s, i, p)
        if best is None: break
        _, i, p = best; sel.append((i, p)); used.add(i); b += fb[p]; cover += pi[i]; dev.add(obs["device_of"][i] if opd else None)
    return sel


class Greedy(C3.Base):
    def __init__(self, signal, estimates="measured", div=0.0, name=None): self.w = dict(DEFAULT_W); self.signal = signal; self.est = estimates; self.div = div; self.name = name or signal
    def act(self, obs): return greedy_decode(obs, self.w, self.signal, self.est, self.div)
class CPSAT(C2._Solver):
    def __init__(self, signal, time_limit=0.5, name=None): self.w = dict(DEFAULT_W); self.signal = signal; self.tl = time_limit; self.name = name or f"cpsat:{signal}"; self.info = []
    def act(self, obs):
        V = {k: v for k, v in values(obs, self.w, self.signal).items() if v > 0}
        if not V: return []
        m, x = C3._model(V, obs["table"]["frame_bytes"], obs["cfg"]["K"], obs["round_budget"], obs); m.Maximize(sum(int(round(C3.SCALE * V[k])) * x[k] for k in x)); sel, info = C2._solve(m, x, self.tl); self.info.append(info)
        if info["objective"] is None: return greedy_decode(obs, self.w, self.signal)
        return sorted(sel, key=lambda k: -V[k])
class RandomFeasible(C3.RandomFeasible): pass


def make(arm):
    """Returns (controller, environment-option dict) for an arm string."""
    body, _, opt = arm.partition("@"); cfg = {}; est = "measured"
    for o in ([x for x in opt.split(",") if x]):
        if o == "pool": cfg["val_source"] = "pool"
        elif o == "mis25": cfg["val_mislabel"] = 0.25
        elif o == "shift": cfg["val_shift"] = True
        elif o == "fltrust": cfg["agg"] = "fltrust"
        elif o.startswith("clipfl"): cfg["agg"] = "clipfl"; cfg["clip_p"] = float(o.split(":")[1])
        elif o == "nominal": est = "simple"
        else: raise ValueError(o)
    if body.startswith("cpsat:"): return CPSAT(body[6:], name=arm), cfg
    sig, _, d = body.partition("+")
    if sig == "fltrust": cfg["trust"] = True
    return Greedy(sig, estimates=est, div=1.0 if d == "div" else 0.0, name=arm), cfg
