"""Pass-2 online controllers. Greedy, one-round CP-SAT and the planner share ONE budget-aware immediate objective and ONE constraint set:
   maximise sum x_ip * v_ip   s.t. one profile per client, <= K clients, sum bytes <= obs['round_budget'] (paced episode cap), hard feasibility
   v_ip = u_i * q_p * P_ip * (1 + w_d * debt_i) * (1 + w_leave * leaving_i) - w_r * (1 - P_ip) - w_b * bytes_p / bytes_FP32
u_i = sqrt(n_i / mean n) * last_loss_i / ln 10; P_ip = predicted probability of completing before deadline / (1 + margin), margin frozen on
development physical data (out/margin.json). Greedy ranks by value per byte; CP-SAT solves the same problem exactly; the planner solves it over
H rounds with forecasts and the known calendar/cooldown, executes round 0 and replans."""
from __future__ import annotations
import json, math, os, time
import numpy as np
from world2 import PROF, HERE, feasible

DEFAULT_W = dict(w_b=0.0, w_r=0.30, w_d=0.50, q8=0.97, q4=0.70, w_leave=0.0)
SCALE = 10000
def frozen_margin():
    p = f"{HERE}/out/margin.json"; return json.load(open(p))["margin"] if os.path.exists(p) else 0.0
def _phi(z): return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def p_success(obs, i, p, estimates="measured", margin=None, steps_ahead=1):
    c = obs["cfg"]; tab = obs["table"]; tier = obs["tiers"][i]
    if estimates == "simple": return 1.0 if 8.0 * tab["body_bytes"][p] / (c["bw_median"][tier] * 1e6) <= c["deadline_s"] else 0.0
    m = frozen_margin() if margin is None else margin; D = c["deadline_s"] / (1.0 + m); T = tab["tiers"][tier]; rem = D - (T["train_s"] * obs["load_obs"][i] + T["encode_s"][p] + T["fixed_s"])
    if rem <= 0: return 0.0
    need = math.log(T["link_ratio"] * 8.0 * tab["frame_bytes"][p] / (rem * 1e6)); rho, sg = c["bw_rho"], c["bw_sigma"]; mu = obs["logbw_mu"][i]
    mean = mu + (rho ** steps_ahead) * (math.log(obs["bw_obs"][i]) - mu); s = math.sqrt(sg ** 2 * (1 - rho ** (2 * steps_ahead)) + c["telemetry_noise"] ** 2 * rho ** (2 * steps_ahead)); return _phi((mean - need) / s)


def values(obs, w, estimates="measured", steps_ahead=1, clients=None):
    fb = obs["table"]["frame_bytes"]; q = {"FP32": 1.0, "INT8": w["q8"], "INT4": w["q4"]}; u = np.sqrt(obs["n"] / obs["n"].mean()) * obs["last_loss"] / math.log(10.0); V = {}
    for i in (range(obs["N"]) if clients is None else clients):
        if clients is None and not feasible(obs, i): continue
        lv = 1.0 + w.get("w_leave", 0.0) * float(obs["window_left"][i] <= 1)
        for p in PROF:
            P = p_success(obs, i, p, estimates, None, steps_ahead); V[(i, p)] = u[i] * q[p] * P * (1 + w["w_d"] * obs["age"][i] / 10.0) * lv - w["w_r"] * (1 - P) - w["w_b"] * fb[p] / fb["FP32"]
    return V


def greedy_decode(obs, w, estimates="measured"):
    """THE common feasible decoder: every proposal it returns satisfies the hard constraints (so the checker has nothing to repair)."""
    V = values(obs, w, estimates); fb = obs["table"]["frame_bytes"]; cap = obs["round_budget"]; used = set(); b = 0.0; sel = []
    for (i, p), v in sorted(V.items(), key=lambda kv: -kv[1] / fb[kv[0][1]]):
        if v <= 0 or i in used or len(sel) >= obs["cfg"]["K"] or b + fb[p] > cap: continue
        sel.append((i, p)); used.add(i); b += fb[p]
    return sel


class Base:
    name = "base"
    def reset(self, obs): pass
    def stats(self): return {}


class StaticTier(Base):
    name = "static_tier"; MAP = dict(ws_gpu="FP32", ws_cpu="FP32", pi5="INT8", pi4="INT8", pi3="INT4")
    def reset(self, obs): self.ptr = 0
    def act(self, obs):
        N = obs["N"]; fb = obs["table"]["frame_bytes"]; b = 0.0; sel = []
        for i in [(self.ptr + j) % N for j in range(N)]:
            p = self.MAP[obs["tiers"][i]]
            if not feasible(obs, i) or len(sel) >= obs["cfg"]["K"] or b + fb[p] > obs["round_budget"]: continue
            sel.append((i, p)); b += fb[p]
        if sel: self.ptr = (sel[-1][0] + 1) % N
        return sel


class RandomFeasible(Base):
    name = "random_feasible"
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def act(self, obs):
        cand = [i for i in range(obs["N"]) if feasible(obs, i)]; self.rng.shuffle(cand); fb = obs["table"]["frame_bytes"]; b = 0.0; sel = []
        for i in cand:
            p = PROF[self.rng.integers(3)]
            if len(sel) >= obs["cfg"]["K"] or b + fb[p] > obs["round_budget"]: continue
            sel.append((int(i), p)); b += fb[p]
        return sel


class Greedy(Base):
    def __init__(self, w=None, estimates="measured", name=None): self.w = dict(DEFAULT_W); self.w.update(w or {}); self.est = estimates; self.name = name or f"greedy_{estimates}"
    def act(self, obs): return greedy_decode(obs, self.w, self.est)


def _solve(model, x, tl):
    from ortools.sat.python import cp_model
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = tl; s.parameters.num_workers = 1; t0 = time.perf_counter(); st = s.Solve(model); ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    return ([k for k in x if ok and s.Value(x[k])], dict(status=s.StatusName(st), wall_s=time.perf_counter() - t0, objective=(s.ObjectiveValue() / SCALE if ok else None), bound=(s.BestObjectiveBound() / SCALE if ok else None)))


def solve_round(V, fb, K, cap, tl=0.5):
    from ortools.sat.python import cp_model
    m = cp_model.CpModel(); x = {k: m.NewBoolVar(str(k)) for k in V}; m.Add(sum(x.values()) <= K); m.Add(sum(int(fb[k[1]]) * x[k] for k in x) <= int(cap))
    for i in {k[0] for k in x}: m.Add(sum(x[k] for k in x if k[0] == i) <= 1)
    m.Maximize(sum(int(round(SCALE * V[k])) * x[k] for k in x)); return _solve(m, x, tl)


class _Solver(Base):
    def reset(self, obs): self.info = []
    def stats(self):
        n = len(self.info); return dict(solves=n, optimal=sum(i["status"] == "OPTIMAL" for i in self.info), feasible_only=sum(i["status"] == "FEASIBLE" for i in self.info), fallbacks=sum("fallback" in i for i in self.info),
                                        max_gap=max([(i["bound"] - i["objective"]) for i in self.info if i["objective"] is not None] or [0.0]), mean_wall_ms=1e3 * float(np.mean([i["wall_s"] for i in self.info])) if n else 0.0,
                                        objective_sum=float(sum(i["objective"] or 0.0 for i in self.info)))


class CPSAT(_Solver):
    def __init__(self, w=None, time_limit=0.5, name="cpsat_1round"): self.w = dict(DEFAULT_W); self.w.update(w or {}); self.tl = time_limit; self.name = name; self.info = []
    def act(self, obs):
        V = {k: v for k, v in values(obs, self.w).items() if v > 0}
        if not V: return []
        sel, info = solve_round(V, obs["table"]["frame_bytes"], obs["cfg"]["K"], obs["round_budget"], self.tl); self.info.append(info)
        if info["objective"] is None: info["fallback"] = "greedy"; return greedy_decode(obs, self.w)
        return sorted(sel, key=lambda k: -V[k])


class Planner(_Solver):
    """Receding-horizon planner on the same value model. Uses only decision-time information: AR(1) forecasts of bandwidth, the declared
    duty calendar, cooldown state. In the duty regime a client can be used at most once in any cooldown+1 consecutive rounds and only in
    scheduled rounds; in the ordinary regime repeated use inside the plan is discounted by `repeat`."""
    def __init__(self, w=None, horizon=4, discount=0.95, repeat=0.5, time_limit=1.0, name=None): self.w = dict(DEFAULT_W); self.w.update(w or {}); self.H = horizon; self.g = discount; self.rep = repeat; self.tl = time_limit; self.name = name or f"planner_H{horizon}"; self.info = []
    def act(self, obs):
        from ortools.sat.python import cp_model
        c = obs["cfg"]; fb = obs["table"]["frame_bytes"]; duty = c["regime"] == "duty"; V = {}; N = obs["N"]
        for h in range(self.H):
            if h == 0: cl = [i for i in range(N) if feasible(obs, i)]
            elif duty: cl = [i for i in range(N) if obs["calendar"][h, i] and obs["cool"][i] <= h]
            else: cl = [i for i in range(N) if obs["avail"][i]]
            for (i, p), v in values(obs, self.w, "measured", h + 1, clients=cl).items():
                if v > 0: V[(h, i, p)] = (self.g ** h) * v
        if not any(k[0] == 0 for k in V): return []
        m = cp_model.CpModel(); x = {k: m.NewBoolVar(str(k)) for k in V}; cap = int(obs["round_budget"]); extra = []
        for h in range(self.H):
            ks = [k for k in x if k[0] == h]
            if ks: m.Add(sum(x[k] for k in ks) <= c["K"]); m.Add(sum(int(fb[k[2]]) * x[k] for k in ks) <= cap)
        for i in {k[1] for k in x}:
            ki = [k for k in x if k[1] == i]
            for h in range(self.H):
                kh = [k for k in ki if k[0] == h]
                if kh: m.Add(sum(x[k] for k in kh) <= 1)
            if duty:
                for h in range(self.H):
                    win = [k for k in ki if h <= k[0] <= h + c["cooldown"]]
                    if len(win) > 1: m.Add(sum(x[k] for k in win) <= 1)
            else:
                uses = m.NewIntVar(0, self.H, f"u{i}"); m.Add(uses == sum(x[k] for k in ki)); vmax = max(V[k] for k in ki)
                for j in range(1, self.H):
                    z = m.NewBoolVar(f"z{i}_{j}"); m.Add(uses >= j + 1).OnlyEnforceIf(z); m.Add(uses <= j).OnlyEnforceIf(z.Not()); extra.append(-int(round(SCALE * vmax * (1 - self.rep) * (self.rep ** (j - 1)))) * z)
        m.Maximize(sum(int(round(SCALE * V[k])) * x[k] for k in x) + sum(extra)); sel, info = _solve(m, x, self.tl); self.info.append(info)
        if info["objective"] is None: info["fallback"] = "greedy"; return greedy_decode(obs, self.w)
        return sorted([(i, p) for (h, i, p) in sel if h == 0], key=lambda k: -V[(0,) + k])


def brute_force(V, fb, K, cap):
    clients = sorted({i for i, _ in V}); best = (0.0, [])
    def rec(j, sel, val, b):
        nonlocal best
        if val > best[0] + 1e-12: best = (val, list(sel))
        if j == len(clients) or len(sel) == K: return
        rec(j + 1, sel, val, b)
        for p in PROF:
            k = (clients[j], p)
            if k in V and b + fb[p] <= cap: sel.append(k); rec(j + 1, sel, val + V[k], b + fb[p]); sel.pop()
    rec(0, [], 0.0, 0.0); return best
