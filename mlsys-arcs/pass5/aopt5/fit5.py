"""Value models of pass 5, fitted on DEVELOPMENT fitting episodes only, with exactly the pass-4 first-round procedure (lcval feature set, same network,
target, optimiser, training seeds 300-303, validation seeds 304-305). Usage: fit5.py <name> <regime,regime,...>
Records: pass-4 regimes from ~/mlsys-arcs/pass4/out/records (read-only), new regimes from out/records."""
import sys, os, json, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world5 as W
name, regs = sys.argv[1], sys.argv[2].split(","); rec = []
for r in regs:
    f = f"{W.HERE}/out/records/{r}.json"; f = f if os.path.exists(f) else os.path.expanduser(f"~/mlsys-arcs/pass4/out/records/{r}.json"); rec += [dict(x, regime=r) for x in json.load(open(f))]
rec = [r for r in rec if np.isfinite(r["loo_gain"]) and abs(r["loo_gain"] * r["n_cand"]) < 50 and np.all(np.isfinite(r["feat"]))]; cols = W.FSETS["lcval"]
X = torch.tensor([r["feat"] for r in rec], dtype=torch.float32)[:, cols]; y = torch.tensor([r["loo_gain"] * r["n_cand"] for r in rec], dtype=torch.float32); seeds = np.array([r["seed"] for r in rec]); tr = torch.tensor(seeds <= 303); va = ~tr
mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6); ys = float(y[tr].std()); torch.manual_seed(0); net = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)); opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-4)
for ep in range(600): p = net((X[tr] - mu) / sd)[:, 0]; loss = nn.functional.huber_loss(p, y[tr] / ys, delta=1.0); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): pv = net((X[va] - mu) / sd)[:, 0].numpy()
def spear(a, b): ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
info = dict(name=name, regimes=regs, records=len(rec), n_train=int(tr.sum()), spearman_val=spear(pv, y[va].numpy())); torch.save(dict(net=net, mu=mu, sd=sd, cols=cols, info=info), f"{W.HERE}/out/value_model_{name}.pt"); print(json.dumps(info))
