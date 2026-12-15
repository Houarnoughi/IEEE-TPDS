"""Online controllers. All see the same observation, propose an ordered list [(client, profile)], and pass through world.check().
The immediate objective is shared by Greedy and the one-round CP-SAT solver:
   maximise  sum_{i,p} x_ip * v_ip   s.t.  one profile per client, at most K clients, sum bytes <= round byte budget, hard feasibility
   v_ip = u_i * q_p * P_ip * (1 + w_d * debt_i) - w_b * bytes_p / bytes_FP32 - w_r * (1 - P_ip)
u_i = sqrt(n_i / mean n) * last_loss_i / ln 10 (statistical utility from already-reported quantities), debt_i = rounds since last success / 10,
P_ip = predicted probability of finishing before the deadline."""
from __future__ import annotations
import math, time
import numpy as np
from .world import PROF, TIERS

DEFAULT_W = dict(w_b=0.10, w_r=0.30, w_d=0.50, q8=0.97, q4=0.70, margin=0.0)          # untuned anchor
SCALE = 10000


def _phi(z): return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def p_success(obs, i, p, estimates="measured", margin=0.0, steps_ahead=1):
    """Predicted probability that (client, profile) completes before the deadline.
    'simple': nominal tier bandwidth, payload-only time, no compute, no load, deterministic.
    'measured': cost table (train, encode, fixed), heartbeat load and bandwidth, AR(1) forecast of log-bandwidth (parameters fitted on development traces)."""
    c = obs["cfg"]; tab = obs["table"]; D = c["deadline_s"] * (1.0 - margin); tier = obs["tiers"][i]
    if estimates == "simple":
        return 1.0 if 8.0 * tab["body_bytes"][p] / (c["bw_median"][tier] * 1e6) <= D else 0.0
    T = tab["tiers"][tier]; tc = T["train_s"] * obs["load_obs"][i] + T["encode_s"][p] + T["fixed_s"]; rem = D - tc
    if rem <= 0: return 0.0
    need = math.log(c["overhead_ratio"] * 8.0 * tab["frame_bytes"][p] / (rem * 1e6)); rho, sg = c["bw_rho"], c["bw_sigma"]; mu = obs["logbw_mu"][i]
    m = mu + (rho ** steps_ahead) * (math.log(obs["bw_obs"][i]) - mu); s = math.sqrt(sg ** 2 * (1 - rho ** (2 * steps_ahead)) + c["telemetry_noise"] ** 2 * rho ** (2 * steps_ahead))
    return _phi((m - need) / s)


def values(obs, w, estimates="measured", steps_ahead=1):
    """Coefficient table v[i][p] and feasibility mask of the shared immediate objective."""
    N = obs["N"]; fb = obs["table"]["frame_bytes"]; q = {"FP32": 1.0, "INT8": w["q8"], "INT4": w["q4"]}; u = np.sqrt(obs["n"] / obs["n"].mean()) * obs["last_loss"] / math.log(10.0); V = {}
    for i in range(N):
        if not obs["avail"][i] or obs["tokens"][i] <= 0: continue
        for p in PROF:
            P = p_success(obs, i, p, estimates, w["margin"], steps_ahead); V[(i, p)] = (u[i] * q[p] * P * (1 + w["w_d"] * obs["age"][i] / 10.0) - w["w_b"] * fb[p] / fb["FP32"] - w["w_r"] * (1 - P), P, u[i])
    return V


class Base:
    name = "base"
    def reset(self, obs): pass
    def stats(self): return {}


class StaticTier(Base):
    """Static tier-aware rule: fixed profile per hardware tier (FP32 for workstation tiers, INT8 for Pi 5 / Pi 4, INT4 for Pi 3), round-robin over available clients."""
    name = "static_tier"; MAP = dict(ws_gpu="FP32", ws_cpu="FP32", pi5="INT8", pi4="INT8", pi3="INT4")
    def reset(self, obs): self.ptr = 0
    def act(self, obs):
        N = obs["N"]; order = [(self.ptr + j) % N for j in range(N)]; out = [(i, self.MAP[obs["tiers"][i]]) for i in order if obs["avail"][i] and obs["tokens"][i] > 0]
        b = 0.0; sel = []
        for i, p in out:
            if len(sel) >= obs["cfg"]["K"]: break
            if b + obs["table"]["frame_bytes"][p] > min(obs["cfg"]["round_bytes"], obs["bytes_left"]): continue
            sel.append((i, p)); b += obs["table"]["frame_bytes"][p]
        if sel: self.ptr = (sel[-1][0] + 1) % N
        return sel


class RandomFeasible(Base):
    name = "random_feasible"
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def act(self, obs):
        cand = [i for i in range(obs["N"]) if obs["avail"][i] and obs["tokens"][i] > 0]; self.rng.shuffle(cand); b = 0.0; sel = []
        for i in cand:
            p = PROF[self.rng.integers(3)]
            if len(sel) >= obs["cfg"]["K"]: break
            if b + obs["table"]["frame_bytes"][p] > min(obs["cfg"]["round_bytes"], obs["bytes_left"]): continue
            sel.append((int(i), p)); b += obs["table"]["frame_bytes"][p]
        return sel


class Greedy(Base):
    """Explicit immediate rule: rank (client, profile) pairs by value per byte, take them while positive, one profile per client, within K and the byte budget."""
    def __init__(self, w=None, estimates="measured", name=None): self.w = dict(DEFAULT_W); self.w.update(w or {}); self.est = estimates; self.name = name or f"greedy_{estimates}"
    def act(self, obs):
        V = values(obs, self.w, self.est); fb = obs["table"]["frame_bytes"]; cap = min(obs["cfg"]["round_bytes"], obs["bytes_left"]); used = set(); b = 0.0; sel = []
        for (i, p), (v, P, u) in sorted(V.items(), key=lambda kv: -kv[1][0] / fb[kv[0][1]]):
            if v <= 0 or i in used or len(sel) >= obs["cfg"]["K"] or b + fb[p] > cap: continue
            sel.append((i, p)); used.add(i); b += fb[p]
        return sel


def solve_assignment(V, fb, K, cap, time_limit=0.5, tokens=None, horizon=1, regen=None):
    """Exact CP-SAT model of the shared objective. V: dict (h, i, p) -> value for horizon > 1, or (i, p) -> value. Returns (selection, info)."""
    from ortools.sat.python import cp_model
    m = cp_model.CpModel(); keys = list(V); x = {k: m.NewBoolVar(str(k)) for k in keys}; H = range(horizon); get = (lambda k: k if horizon > 1 else (0,) + k)
    for h in H:
        ks = [k for k in keys if get(k)[0] == h]; m.Add(sum(x[k] for k in ks) <= K); m.Add(sum(int(fb[get(k)[2]]) * x[k] for k in ks) <= int(cap))
        for i in {get(k)[1] for k in ks}: m.Add(sum(x[k] for k in ks if get(k)[1] == i) <= 1)
    if tokens is not None:
        for i in {get(k)[1] for k in keys}:
            for h in H:                                                   # cumulative uses up to round h cannot exceed tokens now plus regenerated tokens
                m.Add(sum(x[k] for k in keys if get(k)[1] == i and get(k)[0] <= h) <= int(tokens[i]) + regen[h])
    m.Maximize(sum(int(round(SCALE * V[k])) * x[k] for k in keys)); s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = time_limit; s.parameters.num_workers = 1; t0 = time.perf_counter(); st = s.Solve(m)
    info = dict(status=s.StatusName(st), wall_s=time.perf_counter() - t0, objective=(s.ObjectiveValue() / SCALE if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None), bound=(s.BestObjectiveBound() / SCALE if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None))
    sel = [k for k in keys if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) and s.Value(x[k])]; return sel, info


class CPSAT(Base):
    """One-round exact solver of the same objective and constraints as Greedy. On timeout without an incumbent it falls back to Greedy (logged)."""
    def __init__(self, w=None, estimates="measured", time_limit=0.5, name="cpsat_1round"): self.w = dict(DEFAULT_W); self.w.update(w or {}); self.est = estimates; self.tl = time_limit; self.name = name; self.info = []
    def reset(self, obs): self.info = []
    def act(self, obs):
        V = {k: v[0] for k, v in values(obs, self.w, self.est).items() if v[0] > 0}; fb = obs["table"]["frame_bytes"]
        if not V: return []
        sel, info = solve_assignment(V, fb, obs["cfg"]["K"], min(obs["cfg"]["round_bytes"], obs["bytes_left"]), self.tl); self.info.append(info)
        if info["objective"] is None: info["fallback"] = "greedy"; return Greedy(self.w, self.est).act(obs)
        return sorted(sel, key=lambda k: -V[k])
    def stats(self):
        n = len(self.info); return dict(solves=n, optimal=sum(i["status"] == "OPTIMAL" for i in self.info), feasible_only=sum(i["status"] == "FEASIBLE" for i in self.info), fallbacks=sum("fallback" in i for i in self.info),
                                        max_gap=max([(i["bound"] - i["objective"]) for i in self.info if i["objective"] is not None] or [0.0]), mean_wall_ms=1e3 * float(np.mean([i["wall_s"] for i in self.info])) if n else 0.0)


class Planner(Base):
    """Short-horizon non-RL planner (receding horizon): plans H rounds with the same value model, forecasts only (AR(1) conditional forecasts of
    bandwidth; availability and load assumed to persist), token dynamics as constraints, and a repeat discount (a client's utility is multiplied by
    `repeat` for each earlier use inside the plan). Executes the first round and replans. H = 1 gives the one-round solver on the same model."""
    def __init__(self, w=None, horizon=4, discount=0.9, repeat=0.5, time_limit=1.0, name=None):
        self.w = dict(DEFAULT_W); self.w.update(w or {}); self.H = horizon; self.g = discount; self.rep = repeat; self.tl = time_limit; self.name = name or f"planner_H{horizon}"; self.info = []
    def reset(self, obs): self.info = []
    def act(self, obs):
        c = obs["cfg"]; fb = obs["table"]["frame_bytes"]; V = {}
        for h in range(self.H):
            for (i, p), (v, P, u) in values(obs, self.w, "measured", steps_ahead=h + 1).items():
                if v > 0: V[(h, i, p)] = (self.g ** h) * v
        if not V: return []
        regen = [((obs["round"] + h + 1) // c["token_regen"]) - (obs["round"] // c["token_regen"]) for h in range(-1, self.H - 1)] if c["tokens"] else None       # tokens regenerated before round h of the plan
        sel, info = self._solve(V, fb, c, obs, regen); self.info.append(info)
        if info["objective"] is None: info["fallback"] = "greedy"; return Greedy(self.w).act(obs)
        return sorted([(i, p) for (h, i, p) in sel if h == 0], key=lambda k: -V[(0,) + k])
    def _solve(self, V, fb, c, obs, regen):
        from ortools.sat.python import cp_model
        m = cp_model.CpModel(); keys = list(V); x = {k: m.NewBoolVar(str(k)) for k in keys}; cap = int(min(c["round_bytes"], obs["bytes_left"])); terms = []
        for h in range(self.H):
            ks = [k for k in keys if k[0] == h]; m.Add(sum(x[k] for k in ks) <= c["K"]); m.Add(sum(int(fb[k[2]]) * x[k] for k in ks) <= cap)
        clients = {k[1] for k in keys}
        for i in clients:
            ki = [k for k in keys if k[1] == i]
            for h in range(self.H):
                kh = [k for k in ki if k[0] == h]
                if kh: m.Add(sum(x[k] for k in kh) <= 1)
                if regen is not None: m.Add(sum(x[k] for k in ki if k[0] <= h) <= int(obs["tokens"][i]) + regen[h])
            # repeat discount: the j-th use of a client inside the plan is worth repeat**j of its value (linearised with an ordered-use penalty)
            uses = m.NewIntVar(0, self.H, f"u{i}"); m.Add(uses == sum(x[k] for k in ki)); vmax = max(V[k] for k in ki)
            for j in range(1, self.H):
                z = m.NewBoolVar(f"z{i}_{j}"); m.Add(uses >= j + 1).OnlyEnforceIf(z); m.Add(uses <= j).OnlyEnforceIf(z.Not()); terms.append(-int(round(SCALE * vmax * (1 - self.rep) * (self.rep ** (j - 1)))) * z)
        m.Maximize(sum(int(round(SCALE * V[k])) * x[k] for k in keys) + sum(terms)); s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = self.tl; s.parameters.num_workers = 1; t0 = time.perf_counter(); st = s.Solve(m)
        ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE); info = dict(status=s.StatusName(st), wall_s=time.perf_counter() - t0, objective=(s.ObjectiveValue() / SCALE if ok else None), bound=(s.BestObjectiveBound() / SCALE if ok else None))
        return ([k for k in keys if ok and s.Value(x[k])], info)
    stats = CPSAT.stats


def brute_force(V, fb, K, cap):
    """Exhaustive optimum of the one-round objective (small instances only; used to verify the solver)."""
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
