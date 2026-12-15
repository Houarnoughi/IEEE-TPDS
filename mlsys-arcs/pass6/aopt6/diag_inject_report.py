"""POST HOC: failure-injection check of the pass-4 label-skew disagreement. Per arm (pass-3 signal, naive) and for the contrast:
device TAA, normal replay (frozen draw 0 and redraws 1-4 from out/redraw_phys), forced-schedule replay (devices' schedule, replay training;
redraws 0-3). Intervals: paired 95% t over the 16 episodes, on the per-episode mean over redraws. Writes out/diag_inject.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
P4 = os.path.expanduser("~/mlsys-arcs/pass4/out/phys"); OUT = {}; E = range(16)
def dev(arm): return np.array([100 * json.load(open(f"{P4}/physical_skew_{arm}_ep{e}.json"))["auc"] for e in E])
def normal(arm):
    R = [[100 * json.load(open(f"{P4}/replay_skew_{arm}_ep{e}.json"))["auc"] for e in E]]
    for r in (1, 2, 3, 4):
        fs = [f"{H}/out/redraw_phys/p4_skew_{arm}_ep{e}_r{r}.json" for e in E]
        if all(os.path.exists(f) for f in fs): R.append([100 * json.load(open(f))["auc"] for f in fs])
    return np.array(R)
def forced(arm):
    R = []
    for r in (0, 1, 2, 3):
        fs = [f"{H}/out/diag_inject/forced_skew_{arm}_ep{e}_r{r}.json" for e in E]
        if all(os.path.exists(f) for f in fs): R.append([100 * json.load(open(f))["auc"] for f in fs])
    return np.array(R)
D = {a: dev(a) for a in ("learned3", "proxy")}; N = {a: normal(a) for a in D}; F = {a: forced(a) for a in D}
def rec(k, d): m, lo, hi, sd, n, p = ci(d); OUT[k] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n)); return f"{m:+7.2f} [{lo:+6.2f},{hi:+6.2f}]"
print(f"draws available: normal replay {N['proxy'].shape[0]} (frozen + redraws), forced replay {F['proxy'].shape[0] if F['proxy'].size else 0}")
for a, nm in (("learned3", "pass-3 signal"), ("proxy", "naive")):
    print(f"--- {nm}: TAA (%)"); print("   devices                     " + rec(f"{a}|device", D[a])); print("   normal replay (mean of draws) " + rec(f"{a}|normal", N[a].mean(0)))
    if F[a].size: print("   forced-schedule replay        " + rec(f"{a}|forced", F[a].mean(0))); print("   devices - forced replay       " + rec(f"{a}|device-forced", D[a] - F[a].mean(0))); print("   forced - normal replay        " + rec(f"{a}|forced-normal", F[a].mean(0) - N[a].mean(0))); OUT[f"{a}|forced_sd_redraw"] = float(np.std(F[a].mean(1), ddof=1)) if F[a].shape[0] > 1 else None
    print("   devices - normal replay       " + rec(f"{a}|device-normal", D[a] - N[a].mean(0)))
print("--- contrast pass-3 signal minus naive (pp)"); print("   devices                " + rec("contrast|device", D["learned3"] - D["proxy"])); print("   normal replay          " + rec("contrast|normal", (N["learned3"] - N["proxy"]).mean(0)) + "  per draw: " + " ".join(f"{x:+.2f}" for x in (N["learned3"] - N["proxy"]).mean(1)))
if F["proxy"].size and F["learned3"].size: c = F["learned3"] - F["proxy"]; print("   forced-schedule replay " + rec("contrast|forced", c.mean(0)) + "  per draw: " + " ".join(f"{x:+.2f}" for x in c.mean(1))); print("   devices - forced       " + rec("contrast|device-forced", D["learned3"] - D["proxy"] - c.mean(0))); OUT["contrast|forced_draws"] = [float(x) for x in c.mean(1)]
OUT["draws"] = dict(normal=int(N["proxy"].shape[0]), forced=int(F["proxy"].shape[0]) if F["proxy"].size else 0); json.dump(OUT, open(f"{H}/out/diag_inject.json", "w"), indent=1)
