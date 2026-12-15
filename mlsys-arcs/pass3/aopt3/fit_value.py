"""Lightweight learned value model, fitted on DEVELOPMENT episodes only (fitting seeds 300-305, disjoint from the dev-evaluation seeds 100-119 and from all
held-out seeds). Target: realised LEAVE-ONE-OUT loss reduction of a candidate's update within the round's candidate set (solo gains were tried first and rank noisy-label clients too favourably) (measured on evaluation half A of the development set). Inputs: the 9
history features in world3.FEAT_NAMES. Usage: fit_value.py collect <regime> <gpu> | fit"""
import sys, os, json, glob, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world3 as W
if sys.argv[1] == "collect":
    reg = sys.argv[2]; cfg = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"][reg]; rec = []
    for s in (300, 301, 302, 303): W.run_oracle(cfg, s, s, "dev", f"cuda:{sys.argv[3]}", mode="random", record=rec)
    for s in (304, 305): W.run_oracle(cfg, s, s, "dev", f"cuda:{sys.argv[3]}", mode="value", record=rec)
    json.dump(rec, open(f"{W.HERE}/out/value_records_{reg}.json", "w")); print(reg, len(rec), "records")
else:
    rec = []
    for f in sorted(glob.glob(f"{W.HERE}/out/value_records_*.json")): rec += [dict(r, regime=os.path.basename(f)[14:-5]) for r in json.load(open(f))]
    X = torch.tensor([r["feat"] for r in rec], dtype=torch.float32); y = torch.tensor([r["loo_gain"] * r["n_cand"] for r in rec], dtype=torch.float32); seeds = np.array([r["seed"] for r in rec]); tr = torch.tensor(seeds <= 303); va = ~tr
    mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6); ys = float(y[tr].std()); torch.manual_seed(0); net = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)); opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-4)
    for ep in range(600):
        p = net((X[tr] - mu) / sd)[:, 0]; loss = nn.functional.huber_loss(p, y[tr] / ys, delta=1.0); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): pv = net((X[va] - mu) / sd)[:, 0].numpy(); pt = net((X[tr] - mu) / sd)[:, 0].numpy()
    def spear(a, b): ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
    info = dict(n_train=int(tr.sum()), n_val=int(va.sum()), train_seeds=[300, 301, 302, 303], val_seeds=[304, 305], spearman_train=spear(pt, y[tr].numpy()), spearman_val=spear(pv, y[va].numpy()),
                baseline_spearman_val={n: spear(X[va][:, j].numpy(), y[va].numpy()) for j, n in enumerate(W.FEAT_NAMES)}, by_regime_val={})
    for reg in sorted({r["regime"] for r in rec}):
        m = np.array([r["regime"] == reg for r in rec])[va.numpy()]; info["by_regime_val"][reg] = spear(pv[m], y[va].numpy()[m]) if m.sum() > 5 else None
    bad = np.array([r["bad"] for r in rec]); info["mean_target_good"] = float(y[torch.tensor(~bad)].mean()); info["mean_target_bad"] = float(y[torch.tensor(bad)].mean()) if bad.any() else None; info["mean_solo_gain_good"] = float(np.mean([r["solo_gain"] for r in rec if not r["bad"]])); info["mean_solo_gain_bad"] = float(np.mean([r["solo_gain"] for r in rec if r["bad"]]))
    torch.save(dict(net=net, mu=mu, sd=sd, info=info, feat=W.FEAT_NAMES), f"{W.HERE}/out/value_model.pt"); json.dump(info, open(f"{W.HERE}/out/value_model_info.json", "w"), indent=1); print(json.dumps(info, indent=0)[:1500])
