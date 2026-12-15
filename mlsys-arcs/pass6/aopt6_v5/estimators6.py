"""POST HOC (2026-11-25) completion-time estimators for the margin-fairness and online-baseline study. All use the naive loss-seeking signal and
the common greedy decoder (controllers5.greedy_decode); only the on-time verdict of a (client, profile) pair differs.
Arm string:  est:<kind>:<margin %>[:<option>...]          on time iff estimate <= deadline * (1 - margin)
  nom     payload over the tier's median bandwidth (the nominal estimator)
  bench   + compute from a one-time per-device benchmark scaled by the job's operation count
  prof    profiled cost table of the model (train, encode, fixed overhead, link ratio), median bandwidth; no run-time observation
  meas    profiled table + observed load factor + observed bandwidth with the AR(1) forecast: the paper's measured estimator; its
          probabilistic verdict is kept, with the deadline scaled by (1 - margin)
          options: lag1 (load observation one round old), noise<s> (load observation multiplied by exp(N(0, s))), nobw (median bandwidth)
  ewma    pure exponential average of the client's observed completion times (Oort / TiFL style; no profile); unseen clients are assumed on time
          option a<alpha> (weight of the newest observation; default 0.5)
  online kinds, option f<n>: forget a client's history when it has not been observed for more than n rounds (default: never), so that a client
          excluded after a late upload is tried again
  pewma   profiled estimate ('prof') times an exponential average of the client's observed / predicted ratio (starts at 1); option a<alpha>
  pp90    profiled estimate times a quantile of the client's last ratios (window 5; starts at 1); option q<quantile> (default 0.9)
Any kind, option sf<x>: hard speed filter: a (client, profile) pair is excluded when its benchmark-predicted time (one-time benchmark scaled by
          the operation count, median bandwidth; no profile, no observation) exceeds x * deadline. For kind 'bench' this is the same rule as the
          margin: est:bench:5:sf0.6 == est:bench:40.
Any kind, option dp<a>: Oort-style round-duration penalty in the decoder: the value of a pair whose predicted time t exceeds the preferred
          duration T (the median predicted time of this round's candidates) is multiplied by (T / t)^a; the on-time verdict is unchanged.
Any kind, option cf<n>: coverage floor: a client that has not been selected for n rounds (or never, after n rounds) is selected first, provided
          the estimator predicts it on time WITHOUT the margin; the remaining places are filled as usual.
Any kind, option pq<rho> (rho = 1 if omitted): proportional participation quota: a client whose number of selections so far is at least one below rho times its data share times
          the number of selections made so far is selected first (largest deficit first), provided the estimator predicts it on time WITHOUT the
          margin; the remaining places are filled as usual (with the duration penalty if dp is set). Combines with cf.
A late upload is observed as 1.5 x deadline (the server only knows it was late), as in the Oort port.
Suffix @mid on the arm (handled in controllers6.make): the world's load changes mid-round (the job runs half under this round's load, half under
the next round's); the estimators still see this round's load."""
from __future__ import annotations
import json, math, os, sys
import numpy as np
import controllers6 as C6
W = C6.W; C5 = C6.C5; C3 = C6.C3; _REG = {}

def _hook(obs, i, p, estimates):          # called from controllers6._p_success6 for estimates == "custom:<id>"
    return _REG[estimates](obs, i, p)

class Est(C3.Base):
    def __init__(self, arm, seed=0):
        f = arm.split(":"); self.kind = f[1]; self.m = float(f[2]) / 100.0; self.opt = f[3:]; self.name = arm; self.w = dict(C5.DEFAULT_W); self.id = f"custom:{id(self)}"; _REG[self.id] = self.verdict
        self.alpha = next((float(o[1:]) for o in self.opt if o[0] == "a" and o[1:2].isdigit()), 0.5); self.q = next((float(o[1:]) for o in self.opt if o[0] == "q"), 0.9); self.lag = "lag1" in self.opt; self.nobw = "nobw" in self.opt; self.forget = next((int(o[1:]) for o in self.opt if o[0] == "f" and o[1:].isdigit()), 0); self.sf = next((float(o[2:]) for o in self.opt if o.startswith("sf")), None); self.dp = next((float(o[2:]) for o in self.opt if o.startswith("dp")), None); self.cf = next((int(o[2:]) for o in self.opt if o.startswith("cf")), None); self.pq = next((float(o[2:] or 1.0) for o in self.opt if o.startswith("pq")), None)
        self.noise = next((float(o[5:]) for o in self.opt if o.startswith("noise")), 0.0); self.rng = np.random.default_rng(770000 + seed); self.reset(None)
    def reset(self, obs): self.ew = {}; self.ratio = {}; self.hist = {}; self.pending = {}; self.prev_load = None; self.load_now = None; self.k = 0; self.seen = {}; self.last_sel = {}; self.nsel = {}; self.tot = 0
    def prof(self, obs, i, p):
        c = obs["cfg"]; tab = obs["table"]; t = obs["tiers"][i]; T = tab["tiers"][t]; return T["train_s"] + T["encode_s"][p] + T["fixed_s"] + T["link_ratio"] * 8.0 * tab["frame_bytes"][p] / (c["bw_median"][t] * 1e6)
    def bench_time(self, obs, i, p):
        c = obs["cfg"]; model = c["model"]
        if model not in C6._BENCH: C6._p_success6(obs, i, p, "bench")
        ref, scale = C6._BENCH[model]; t = obs["tiers"][i]; return ref[t]["train_s"] * scale + 8.0 * obs["table"]["body_bytes"][p] / (c["bw_median"][t] * 1e6)
    def point(self, obs, i, p):
        """Predicted completion time used by the duration penalty: the estimator's own point estimate."""
        c = obs["cfg"]; k = self.kind; t = obs["tiers"][i]
        if k == "nom": return 8.0 * obs["table"]["body_bytes"][p] / (c["bw_median"][t] * 1e6)
        if k == "bench": return self.bench_time(obs, i, p)
        if k == "prof": return self.prof(obs, i, p)
        if k == "meas":
            T = obs["table"]["tiers"][t]; ld = (self.load_now if self.load_now is not None else obs["load_obs"])[i]; mu = obs["logbw_mu"][i]; bw = math.exp(mu + c["bw_rho"] * (math.log(obs["bw_obs"][i]) - mu)) if not self.nobw else c["bw_median"][t]
            return T["train_s"] * ld + T["encode_s"][p] + T["fixed_s"] + T["link_ratio"] * 8.0 * obs["table"]["frame_bytes"][p] / (bw * 1e6)
        if k == "ewma": return self.ew.get(i, 0.0)
        if k == "pewma": return self.prof(obs, i, p) * self.ratio.get(i, 1.0)
        h = self.hist.get(i); return self.prof(obs, i, p) * (float(np.quantile(h, self.q)) if h else 1.0)
    def verdict(self, obs, i, p):
        c = obs["cfg"]; D = c["deadline_s"] * (1.0 - self.m); k = self.kind
        if self.sf is not None and self.bench_time(obs, i, p) > self.sf * c["deadline_s"]: return 0.0
        if k == "nom": est = 8.0 * obs["table"]["body_bytes"][p] / (c["bw_median"][obs["tiers"][i]] * 1e6)
        elif k == "bench": return C6._p_success6(obs, i, p, "bench" + str(int(round(100 * self.m))))
        elif k == "prof": est = self.prof(obs, i, p)
        elif k == "meas":
            o = obs
            if self.load_now is not None or self.nobw:
                o = dict(obs)
                if self.load_now is not None: o["load_obs"] = self.load_now
                if self.nobw: o["bw_obs"] = np.array([c["bw_median"][t] for t in obs["tiers"]], float)
            return C6._P2(o, i, p, "measured", 1.0 / max(1.0 - self.m, 1e-6) - 1.0, 1)
        elif k == "ewma": est = self.ew.get(i, 0.0)
        elif k == "pewma": est = self.prof(obs, i, p) * self.ratio.get(i, 1.0)
        elif k == "pp90": h = self.hist.get(i); est = self.prof(obs, i, p) * (float(np.quantile(h, self.q)) if h else 1.0)
        else: raise ValueError(k)
        return 1.0 if est <= D else 0.0
    def act(self, obs):
        for i, pred in self.pending.items():          # observations of the jobs selected in the previous round
            d = float(obs["last_dur"][i])
            if not np.isfinite(d): continue
            self.seen[i] = self.k; self.ew[i] = d if i not in self.ew else self.alpha * d + (1 - self.alpha) * self.ew[i]; r = d / max(pred, 1e-9); self.ratio[i] = self.alpha * r + (1 - self.alpha) * self.ratio.get(i, 1.0); self.hist.setdefault(i, []).append(r); self.hist[i] = self.hist[i][-5:]
        self.k += 1
        if self.forget:
            for i in [i for i, k0 in self.seen.items() if self.k - k0 > self.forget]: self.seen.pop(i); self.ew.pop(i, None); self.ratio.pop(i, None); self.hist.pop(i, None)
        self.load_now = None
        if self.kind == "meas" and (self.lag or self.noise):
            lo = np.array(obs["load_obs"], float); cur = lo if not self.lag else (self.prev_load if self.prev_load is not None else np.ones_like(lo)); self.load_now = cur * (np.exp(self.rng.normal(0, self.noise, len(lo))) if self.noise else 1.0); self.prev_load = lo
        fb = obs["table"]["frame_bytes"]; cap = obs["round_budget"]; opd = obs.get("one_per_device"); K = obs["cfg"]["K"]; pre = []; b = 0.0
        if self.cf is not None or self.pq is not None:             # clients that must be served first: overdue (coverage floor) and under their data-share quota
            due = []
            if self.cf is not None: due += [(1e9 - self.last_sel.get(i, 0), i) for i in range(obs["N"]) if W.feasible(obs, i) and self.k - self.last_sel.get(i, 0) >= self.cf]
            if self.pq:                                # pq<rho>: quota = rho x data share (rho = 1: every share is fixed and the base rule no longer matters)
                n = np.asarray(obs["n"], float); sh = self.pq * n / n.sum(); due += [(sh[i] * self.tot - self.nsel.get(i, 0), i) for i in range(obs["N"]) if W.feasible(obs, i) and sh[i] * self.tot - self.nsel.get(i, 0) >= 1.0]
            m0 = self.m; sf0 = self.sf; self.m = 0.0; self.sf = None; seen_ = set()
            for _, i in sorted(due, reverse=True):
                if i in seen_ or len(pre) >= K or b + fb["INT4"] > cap: continue
                seen_.add(i)
                if self.verdict(obs, i, "INT4") >= 0.5: pre.append((i, "INT4")); b += fb["INT4"]
            self.m = m0; self.sf = sf0
        if not pre and self.dp is None: sel = C5.greedy_decode(obs, self.w, "proxy", self.id)
        else:
            V = C5.values(obs, self.w, "proxy", self.id)
            if self.dp is not None:                    # Oort-style duration penalty on the values
                tt = {k_: self.point(obs, *k_) for k_ in V}; pos = [tt[k_] for k_ in V if V[k_] > 0]; T0 = float(np.median(pos)) if pos else 0.0
                for k_ in V:
                    if V[k_] > 0 and tt[k_] > T0 > 0: V[k_] *= (T0 / tt[k_]) ** self.dp
            used = {i for i, _ in pre}; dev = {obs["device_of"][i] for i in used} if opd else set(); sel = list(pre)
            for (i, p), v in sorted(V.items(), key=lambda kv: -kv[1] / fb[kv[0][1]]):
                if v <= 0 or i in used or len(sel) >= K or b + fb[p] > cap or (opd and obs["device_of"][i] in dev): continue
                sel.append((i, p)); used.add(i); b += fb[p]; dev.add(obs["device_of"][i] if opd else None)
        for i, _ in sel: self.nsel[i] = self.nsel.get(i, 0) + 1
        self.tot += len(sel)
        for i, _ in sel: self.last_sel[i] = self.k
        self.pending = {i: self.prof(obs, i, p) for i, p in sel}; return sel
