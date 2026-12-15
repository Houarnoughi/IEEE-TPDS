"""POST HOC analyses requested after the pass-4 freeze (development seeds only; nothing here touches held-out pairs or physical episodes).
  posthoc4.py arms <regime> <gpu> <arm> [val_n]   Greedy with a signal arm on dev seeds 100-109, optionally with a smaller server validation set
  posthoc4.py collect <regime> <gpu> <val_n>      value-model episodes (seeds 300-305, as in the first fitting round) with a validation set of val_n images
  posthoc4.py fit <val_n>                         lcval model refitted on those episodes -> out/value_model_lcval_v<val_n>.pt (same procedure as fit4.py)
The validation set is always the LAST val_n images before position 5000 of the pool, so smaller sets are subsets of the 200-image set."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world4 as W, controllers4 as C
REGS = json.load(open(f"{W.HERE}/manifests/REGIMES_v2.json"))["regimes"]; O = f"{W.HERE}/out/posthoc"; os.makedirs(f"{O}/dev", exist_ok=True); mode = sys.argv[1]
keep = lambda r: {k: r[k] for k in ("auc", "final_acc", "successes", "failures", "bytes", "rounds", "bad_share_of_successes", "distinct_clients", "seed")}
if mode == "arms":
    reg, dev, arm = sys.argv[2], f"cuda:{sys.argv[3]}", sys.argv[4]; vn = int(sys.argv[5]) if len(sys.argv) > 5 else 200; cfg = dict(REGS[reg], val_n=vn); out = f"{O}/dev/{reg}__greedy_{arm.replace('+', '-')}@{vn}.json"
    if not os.path.exists(out): json.dump([keep(W.run_episode(C.make(arm), cfg, s, s, "dev", dev)) for s in range(100, 110)], open(out, "w"))
    print("posthoc arms", reg, arm, vn, flush=True)
elif mode == "collect":
    reg, dev, vn = sys.argv[2], f"cuda:{sys.argv[3]}", int(sys.argv[4]); cfg = dict(REGS[reg], val_n=vn); out = f"{O}/records_v{vn}/{reg}.json"; os.makedirs(os.path.dirname(out), exist_ok=True); rec = []
    if not os.path.exists(out):
        for s in (300, 301, 302, 303): W.run_oracle(cfg, s, s, "dev", dev, mode="random", record=rec)
        for s in (304, 305): W.run_oracle(cfg, s, s, "dev", dev, mode="value", record=rec)
        json.dump(rec, open(out, "w"))
    print("posthoc collect", reg, vn, flush=True)
else:
    import torch, torch.nn as nn
    vn = int(sys.argv[2]); rec = []
    for reg in REGS: rec += json.load(open(f"{O}/records_v{vn}/{reg}.json"))
    rec = [r for r in rec if np.isfinite(r["loo_gain"]) and abs(r["loo_gain"] * r["n_cand"]) < 50 and np.all(np.isfinite(r["feat"]))]; cols = W.FSETS["lcval"]
    X = torch.tensor([r["feat"] for r in rec], dtype=torch.float32)[:, cols]; y = torch.tensor([r["loo_gain"] * r["n_cand"] for r in rec], dtype=torch.float32); seeds = np.array([r["seed"] for r in rec]); tr = torch.tensor(seeds <= 303)
    mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6); ys = float(y[tr].std()); torch.manual_seed(0); net = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)); opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-4)
    for ep in range(600): p = net((X[tr] - mu) / sd)[:, 0]; loss = nn.functional.huber_loss(p, y[tr] / ys, delta=1.0); opt.zero_grad(); loss.backward(); opt.step()
    torch.save(dict(net=net, mu=mu, sd=sd, cols=cols, info=dict(val_n=vn, records=len(rec), posthoc=True)), f"{W.HERE}/out/value_model_lcval_v{vn}.pt"); print("fitted", vn, len(rec))
