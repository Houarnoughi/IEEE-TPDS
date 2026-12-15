"""Shared helpers for the pass-6 tables: loading per-seed run files, paired intervals, Holm correction."""
import json, os, numpy as np
from math import sqrt
from scipy.stats import t as tdist
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_").replace(",", "_")
def load(split, reg, arm, seeds, key="auc"):
    out = {}
    for s in seeds:
        f = f"{H}/out/runs/{split}/{reg}__{fn(arm)}__s{s}.json"
        if os.path.exists(f): out[s] = json.load(open(f))[key]
    return out
def diff(split, reg, a, b, seeds, scale=100.0):
    x, y = load(split, reg, a, seeds), load(split, reg, b, seeds); return np.array([scale * (x[s] - y[s]) for s in seeds if s in x and s in y])
def ci(d):
    d = np.asarray(d, float); n = len(d)
    if n < 2: return (float(d.mean()) if n else float("nan"), float("nan"), float("nan"), float("nan"), n, 1.0)
    sd = d.std(ddof=1); se = sd / sqrt(n); hw = tdist.ppf(0.975, n - 1) * se; p = 2 * tdist.sf(abs(d.mean() / se), n - 1) if se > 0 else 1.0; return d.mean(), d.mean() - hw, d.mean() + hw, sd, n, p
def fmt(d): m, lo, hi, sd, n, p = ci(d); return f"{m:+6.2f} [{lo:+6.2f},{hi:+6.2f}] n{n}"
def holm(ps):
    """Holm step-down adjusted p-values."""
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj
