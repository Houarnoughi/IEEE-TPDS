"""Value models fitted on DEVELOPMENT episodes only (seeds 300-309; none is a dev-evaluation or held-out seed). Same network, target and optimiser as pass 3:
target = leave-one-out loss reduction on A inside the round's candidate set, times the number of candidates. Training seeds 300-303 (+306-309 when
second-round policy episodes are included), validation seeds 304-305. Usage: fit4.py <tag> [records-suffix ...]   (tag '' = first round)"""
import sys, os, json, glob, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world4 as W
REG = list(json.load(open(f"{W.HERE}/manifests/REGIMES_v2.json"))["regimes"]); tag = sys.argv[1] if len(sys.argv) > 1 else ""; suff = sys.argv[2:]; rec = []
for reg in REG:
    for s in [""] + ["_" + x for x in suff]:
        f = f"{W.HERE}/out/records/{reg}{s}.json"
        if os.path.exists(f): rec += [dict(r, regime=reg) for r in json.load(open(f))]
n0 = len(rec); rec = [r for r in rec if np.isfinite(r["loo_gain"]) and abs(r["loo_gain"] * r["n_cand"]) < 50 and np.all(np.isfinite(r["feat"]))]; print("records", n0, "kept", len(rec))
Xall = torch.tensor([r["feat"] for r in rec], dtype=torch.float32); y = torch.tensor([r["loo_gain"] * r["n_cand"] for r in rec], dtype=torch.float32); seeds = np.array([r["seed"] for r in rec]); va = torch.tensor((seeds == 304) | (seeds == 305)); tr = ~va
regs = np.array([r["regime"] for r in rec]); bad = np.array([r["bad"] for r in rec]); seen = Xall[:, 3].numpy() > 0
def spear(a, b): ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
def auc(score, pos):                      # probability that a good candidate outranks a defective one
    from scipy.stats import rankdata
    r = rankdata(score); n1 = pos.sum(); n0 = (~pos).sum(); return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
summary = dict(n_train=int(tr.sum()), n_val=int(va.sum()), records=len(rec), models={})
for name, cols in W.FSETS.items():
    X = Xall[:, cols]; mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6); ys = float(y[tr].std()); torch.manual_seed(0); net = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)); opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-4)
    for ep in range(600):
        p = net((X[tr] - mu) / sd)[:, 0]; loss = nn.functional.huber_loss(p, y[tr] / ys, delta=1.0); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): pa = net((X - mu) / sd)[:, 0].numpy()
    v = va.numpy(); info = dict(cols=cols, features=[W.FEAT_NAMES[c] for c in cols], spearman_train=spear(pa[~v], y.numpy()[~v]), spearman_val=spear(pa[v], y.numpy()[v]), by_regime_val={}, good_over_bad_auc_val={})
    for reg in REG:
        m = v & (regs == reg)
        if m.sum() > 20: info["by_regime_val"][reg] = spear(pa[m], y.numpy()[m]); info["good_over_bad_auc_val"][reg] = auc(pa[m & seen], ~bad[m & seen]) if bad[m].any() else None
    summary["models"][name] = info; torch.save(dict(net=net, mu=mu, sd=sd, cols=cols, info=info), f"{W.HERE}/out/value_model_{name}{tag}.pt")
summary["feature_good_over_bad_auc_seen_clients"] = {reg: {W.FEAT_NAMES[j]: auc(Xall[:, j].numpy()[(regs == reg) & seen], ~bad[(regs == reg) & seen]) for j in range(16)} for reg in REG if bad[regs == reg].any()}
summary["feature_spearman_with_target"] = {reg: {W.FEAT_NAMES[j]: spear(Xall[:, j].numpy()[regs == reg], y.numpy()[regs == reg]) for j in range(16)} for reg in REG if (regs == reg).any()}
summary["mean_target"] = {reg: dict(good=float(y.numpy()[(regs == reg) & ~bad].mean()), bad=float(y.numpy()[(regs == reg) & bad].mean()) if bad[regs == reg].any() else None) for reg in REG if (regs == reg).any()}
json.dump(summary, open(f"{W.HERE}/out/value_fit{tag}.json", "w"), indent=1)
for name, info in summary["models"].items(): print(name, "val Spearman %.3f |" % info["spearman_val"], " ".join(f"{r}:{s:.2f}" + (f"/{info['good_over_bad_auc_val'][r]:.2f}" if info['good_over_bad_auc_val'].get(r) is not None else "") for r, s in info["by_regime_val"].items()))
