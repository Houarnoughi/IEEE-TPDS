"""Pass-3 controllers: the pass-2 shared objective and constraints with a pluggable learning-value signal u_i.
   v_ip = u_i * q_p * P_ip - w_r * (1 - P_ip)      (u_i already contains the signal's own staleness/size terms)
Signals (all use only information the server has at decision time):
  proxy   pass-2: sqrt(n_i / mean n) * last_loss_i / ln 10 * (1 + 0.5 * age_i / 10)
  oort    Oort-style statistical utility: (n_i / mean n) * last_loss_i / ln 10, plus exploration/staleness bonus sqrt(0.1 * ln(t + 2) / (1 + last participation round)) (clients never seen get the largest bonus)
  agree   agreement-aware: sqrt(n_i / mean n) * max(0, a_i) * (1 + 0.5 * age_i / 10), a_i = EMA cosine between the client's past decoded updates and the rest of those rounds' aggregate;
          clients never seen get the mean a of the seen clients (0.5 before anything is seen)
  learned small regression fitted on DEVELOPMENT episodes only: predicted solo loss reduction of the client's update from the 9 history features
Every signal is rescaled each round so that its positive part has mean 1 over feasible clients. 'agree' and 'learned' are used as rankings (min-shifted, so no feasible client is hard-excluded)."""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world3 as W
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass2/aopt2")); import controllers2 as C2
PROF = W.PROF; DEFAULT_W = dict(w_r=0.30, q8=0.97, q4=0.70); SCALE = C2.SCALE; SIGNALS = ("proxy", "oort", "agree", "learned"); _MODEL = {}
def p_success(obs, i, p, estimates="measured", steps_ahead=1): return C2.p_success(obs, i, p, estimates, json.load(open(f"{W.HERE}/out/margin.json"))["margin"] if "m" not in _MODEL else _MODEL["m"], steps_ahead)
_MODEL["m"] = json.load(open(f"{W.HERE}/out/margin.json"))["margin"]


def load_value_model(path=None):
    import torch
    path = path or f"{W.HERE}/out/value_model.pt"
    if path not in _MODEL: _MODEL[path] = torch.load(path, weights_only=False)
    return _MODEL[path]


def utility(obs, signal, clients=None):
    N = obs["N"]; cl = list(range(N)) if clients is None else list(clients); n = obs["n"] / obs["n"].mean(); ll = obs["last_loss"] / math.log(10.0); stale = 1 + 0.5 * obs["age"] / 10.0; u = np.zeros(N)
    if signal == "proxy": u = np.sqrt(n) * ll * stale
    elif signal == "oort": last = obs["round"] - obs["age"]; u = n * ll + np.where(obs["n_part"] == 0, math.sqrt(0.1 * math.log(obs["round"] + 2)), np.sqrt(0.1 * math.log(obs["round"] + 2) / (1.0 + np.maximum(last, 0))))
    elif signal == "agree":
        a = obs["agree"]; seen = ~np.isnan(a); prior = float(np.mean(a[seen])) if seen.any() else 0.5; u = np.sqrt(n) * np.maximum(0.0, np.where(seen, a, prior)) * stale
    elif signal == "learned":
        import torch
        m = load_value_model(); X = torch.tensor([W.features(obs, i) for i in range(N)], dtype=torch.float32)
        with torch.no_grad(): u = m["net"]((X - m["mu"]) / m["sd"])[:, 0].numpy().astype(float)
    else: raise ValueError(signal)
    if signal in ("agree", "learned") and len(cl) > 1:                 # ranking signals: shift so that every feasible client keeps a small positive value (slots are filled, worst clients last).
        lo, hi = min(u[i] for i in cl), max(u[i] for i in cl); u = u - lo + 0.05 * max(hi - lo, 1e-9)      # A hard "u <= 0 is excluded" rule was tried first and starved training under label skew.
    pos = [u[i] for i in cl if u[i] > 0]; return u / (float(np.mean(pos)) if pos else 1.0)


def values(obs, w, signal="proxy", estimates="measured", steps_ahead=1, clients=None):
    cl = [i for i in range(obs["N"]) if W.feasible(obs, i)] if clients is None else list(clients); u = utility(obs, signal, cl); q = {"FP32": 1.0, "INT8": w["q8"], "INT4": w["q4"]}; V = {}
    for i in cl:
        if u[i] <= 0: continue
        for p in PROF:
            P = p_success(obs, i, p, estimates, steps_ahead); V[(i, p)] = u[i] * q[p] * P - w["w_r"] * (1 - P)
    return V


def greedy_decode(obs, w, signal="proxy", estimates="measured"):
    V = values(obs, w, signal, estimates); fb = obs["table"]["frame_bytes"]; cap = obs["round_budget"]; used = set(); dev = set(); b = 0.0; sel = []; opd = obs.get("one_per_device")
    for (i, p), v in sorted(V.items(), key=lambda kv: -kv[1] / fb[kv[0][1]]):
        if v <= 0 or i in used or len(sel) >= obs["cfg"]["K"] or b + fb[p] > cap or (opd and obs["device_of"][i] in dev): continue
        sel.append((i, p)); used.add(i); b += fb[p]; dev.add(obs["device_of"][i] if opd else None)
    return sel


class Base(C2.Base): pass
class RandomFeasible(Base):
    name = "random_feasible"
    def __init__(self, seed=0, profile="INT4"): self.rng = np.random.default_rng(seed); self.p = profile
    def act(self, obs):
        cand = [i for i in range(obs["N"]) if W.feasible(obs, i)]; self.rng.shuffle(cand); fb = obs["table"]["frame_bytes"][self.p]; return [(int(i), self.p) for i in cand[: int(min(obs["cfg"]["K"], obs["round_budget"] // fb))]]


class Greedy(Base):
    def __init__(self, signal="proxy", w=None, estimates="measured", name=None): self.w = dict(DEFAULT_W); self.w.update(w or {}); self.signal = signal; self.est = estimates; self.name = name or f"greedy_{signal}" + ("" if estimates == "measured" else "_nominal")
    def act(self, obs): return greedy_decode(obs, self.w, self.signal, self.est)


def _model(V, fb, K, cap, obs, horizon=1):
    from ortools.sat.python import cp_model
    m = cp_model.CpModel(); x = {k: m.NewBoolVar(str(k)) for k in V}; g = (lambda k: k) if horizon > 1 else (lambda k: (0,) + k)
    for h in range(horizon):
        ks = [k for k in x if g(k)[0] == h]
        if not ks: continue
        m.Add(sum(x[k] for k in ks) <= K); m.Add(sum(int(fb[g(k)[2]]) * x[k] for k in ks) <= int(cap))
        for i in {g(k)[1] for k in ks}: m.Add(sum(x[k] for k in ks if g(k)[1] == i) <= 1)
        if obs.get("one_per_device"):
            for d in {obs["device_of"][g(k)[1]] for k in ks}: m.Add(sum(x[k] for k in ks if obs["device_of"][g(k)[1]] == d) <= 1)
    return m, x


class CPSAT(C2._Solver):
    def __init__(self, signal="proxy", w=None, time_limit=0.5, name=None): self.w = dict(DEFAULT_W); self.w.update(w or {}); self.signal = signal; self.tl = time_limit; self.name = name or f"cpsat_{signal}"; self.info = []
    def act(self, obs):
        V = {k: v for k, v in values(obs, self.w, self.signal).items() if v > 0}
        if not V: return []
        m, x = _model(V, obs["table"]["frame_bytes"], obs["cfg"]["K"], obs["round_budget"], obs); m.Maximize(sum(int(round(SCALE * V[k])) * x[k] for k in x)); sel, info = C2._solve(m, x, self.tl); self.info.append(info)
        if info["objective"] is None: info["fallback"] = "greedy"; return greedy_decode(obs, self.w, self.signal)
        return sorted(sel, key=lambda k: -V[k])


class Planner(C2._Solver):
    """Receding-horizon planner with the same signal; duty regime: declared calendar and cooldown as constraints. `oracle_env` (development probe only)
    replaces forecasts by the true future availability and completion outcomes."""
    def __init__(self, signal="proxy", w=None, horizon=6, discount=0.95, time_limit=1.0, name=None, oracle_env=None):
        self.w = dict(DEFAULT_W); self.w.update(w or {}); self.signal = signal; self.H = horizon; self.g = discount; self.tl = time_limit; self.env = oracle_env; self.name = name or (f"planner_H{horizon}_{signal}" if oracle_env is None else f"oracle_planner_H{horizon}_{signal}"); self.info = []
    def act(self, obs):
        c = obs["cfg"]; fb = obs["table"]["frame_bytes"]; duty = c["regime"] == "duty"; N = obs["N"]; V = {}; q = {"FP32": 1.0, "INT8": self.w["q8"], "INT4": self.w["q4"]}
        for h in range(self.H):
            if self.env is not None:
                t = self.env.t + h; cl = [i for i in range(N) if self.env.tr["avail"][t, i] and obs["cool"][i] <= h]; u = utility(obs, self.signal, cl)
                for i in cl:
                    for p in PROF:
                        v = u[i] * q[p] if self.env.completion(i, p, t) <= c["deadline_s"] else -self.w["w_r"]
                        if v > 0 and u[i] > 0: V[(h, i, p)] = (self.g ** h) * v
                continue
            if h == 0: cl = [i for i in range(N) if W.feasible(obs, i)]
            elif duty: cl = [i for i in range(N) if obs["calendar"][h, i] and obs["cool"][i] <= h]
            else: cl = [i for i in range(N) if obs["avail"][i]]
            for (i, p), v in values(obs, self.w, self.signal, "measured", h + 1, clients=cl).items():
                if v > 0: V[(h, i, p)] = (self.g ** h) * v
        if not any(k[0] == 0 for k in V): return []
        m, x = _model(V, fb, c["K"], obs["round_budget"], obs, self.H)
        for i in {k[1] for k in x}:
            ki = [k for k in x if k[1] == i]
            for h in range(self.H):
                win = [k for k in ki if h <= k[0] <= h + (c["cooldown"] if duty else 0)]
                if len(win) > 1 and duty: m.Add(sum(x[k] for k in win) <= 1)
        m.Maximize(sum(int(round(SCALE * V[k])) * x[k] for k in x)); sel, info = C2._solve(m, x, self.tl); self.info.append(info)
        if info["objective"] is None: info["fallback"] = "greedy"; return greedy_decode(obs, self.w, self.signal)
        return sorted([(i, p) for (h, i, p) in sel if h == 0], key=lambda k: -V[(0,) + k])
