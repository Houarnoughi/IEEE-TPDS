"""Pass-4 controllers: the pass-3 Greedy decode with pluggable value signals.
  proxy     pass-2 proxy (unchanged)                       learned3  the frozen pass-3 value model (unchanged file, 9 history features)
  l9r       the same 9 features refitted on pass-4 development episodes (control: new training data, old features)
  lc        + label-distribution-conditioned features (inferred label distribution, class-conditional agreement, class need); no validation set
  val       + scores on the server validation set (leave-one-out and solo), no label conditioning
  lcval     all 16 features (adds validation gain on the client's own classes and validation need of its classes)
Optional `div`: class-coverage decode. After each pick, a remaining client's value is multiplied by novelty^div, novelty = sum_c pi_ic / (1 + cover_c),
cover = summed inferred label distributions of the clients already picked this round (clients never seen count as uniform)."""
from __future__ import annotations
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world4 as W
import controllers3 as C3
PROF = W.PROF; DEFAULT_W = C3.DEFAULT_W; _M = {}
def model(name):
    import torch
    if name not in _M: _M[name] = torch.load(f"{W.HERE}/out/value_model_{name}.pt", weights_only=False)
    return _M[name]


def utility(obs, signal, clients):
    if signal == "proxy": return C3.utility(obs, "proxy", clients)
    if signal == "learned3": return C3.utility(obs, "learned", clients)
    import torch
    m = model(signal); X = torch.tensor([W.features(obs, i) for i in range(obs["N"])], dtype=torch.float32)[:, m["cols"]]
    with torch.no_grad(): u = m["net"]((X - m["mu"]) / m["sd"])[:, 0].numpy().astype(float)
    cl = list(clients)
    if len(cl) > 1: lo, hi = min(u[i] for i in cl), max(u[i] for i in cl); u = u - lo + 0.05 * max(hi - lo, 1e-9)
    pos = [u[i] for i in cl if u[i] > 0]; return u / (float(np.mean(pos)) if pos else 1.0)


def greedy_decode(obs, w, signal="proxy", estimates="measured", div=0.0):
    cl = [i for i in range(obs["N"]) if W.feasible(obs, i)]; u = utility(obs, signal, cl); q = {"FP32": 1.0, "INT8": w["q8"], "INT4": w["q4"]}; fb = obs["table"]["frame_bytes"]; cap = obs["round_budget"]; opd = obs.get("one_per_device"); V = {}
    for i in cl:
        if u[i] <= 0: continue
        for p in PROF: P = C3.p_success(obs, i, p, estimates); V[(i, p)] = u[i] * q[p] * P - w["w_r"] * (1 - P)
    if not div:
        used = set(); dev = set(); b = 0.0; sel = []
        for (i, p), v in sorted(V.items(), key=lambda kv: -kv[1] / fb[kv[0][1]]):
            if v <= 0 or i in used or len(sel) >= obs["cfg"]["K"] or b + fb[p] > cap or (opd and obs["device_of"][i] in dev): continue
            sel.append((i, p)); used.add(i); b += fb[p]; dev.add(obs["device_of"][i] if opd else None)
        return sel
    pi = np.where(np.isnan(obs["pi"]), 0.1, obs["pi"]); cover = np.zeros(10); used = set(); dev = set(); b = 0.0; sel = []
    while len(sel) < obs["cfg"]["K"]:
        best = None
        for (i, p), v in V.items():
            if v <= 0 or i in used or b + fb[p] > cap or (opd and obs["device_of"][i] in dev): continue
            s = v * float((pi[i] / (1.0 + cover)).sum()) ** div / fb[p]
            if best is None or s > best[0]: best = (s, i, p)
        if best is None: break
        _, i, p = best; sel.append((i, p)); used.add(i); b += fb[p]; cover += pi[i]; dev.add(obs["device_of"][i] if opd else None)
    return sel


class RandomFeasible(C3.RandomFeasible): pass
class Greedy(C3.Base):
    def __init__(self, signal="proxy", estimates="measured", div=0.0, name=None): self.w = dict(DEFAULT_W); self.signal = signal; self.est = estimates; self.div = div; self.name = name or f"greedy_{signal}" + (f"_div" if div else "") + ("" if estimates == "measured" else "_nominal")
    def act(self, obs): return greedy_decode(obs, self.w, self.signal, self.est, self.div)
def make(arm):
    """'proxy', 'learned3', 'lc', 'lcval', ... with optional suffix '+div'."""
    sig, _, d = arm.partition("+"); return Greedy(sig, div=1.0 if d == "div" else 0.0, name=f"greedy_{arm}")
