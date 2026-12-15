"""Measured server cost of the quality signals, per round, on the server's GPU and on its CPU (4 threads): (a) plain FedAvg aggregation with the pass-3
history signals; (b) the learned signal's scoring = label-distribution inference, class-conditional agreement and 2K+2 forward passes over the 200
validation images (world4.Env.apply minus (a)); (c) the FLTrust score = one server update on the 200 root images (30 local steps) plus K cosines.
Usage: bench_scoring.py <device> <K> [model]"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world6 as W
dev, K = sys.argv[1], int(sys.argv[2]); model = sys.argv[3] if len(sys.argv) > 3 else "cnn"
if dev == "cpu": torch.set_num_threads(4)
if model != "cnn": W.use_cifar()
R = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]; cfg = dict(R["quality80" if model == "cnn" else "cifarp_ordinary"]); cfg.pop("target", None); cfg.update(K=K, n_clients=max(24, 2 * K), tier_counts=None) if K > 6 else None
if K > 6: cfg["tier_counts"] = dict(ws_gpu=4, ws_cpu=4, pi5=12, pi4=16, pi3=12); cfg["n_clients"] = 48
env = W.Env(cfg, 100, 100, "dev", dev); cl = list(range(K)); upd, _ = env._train(cl); q = env.quantized(upd, ["INT4"] * K); P0 = {k: v.clone() for k, v in env.P.items()}
def sync():
    if dev.startswith("cuda"): torch.cuda.synchronize()
def tm(f, n=15):
    ts = []
    for j in range(n + 3):
        env.P = {k: v.clone() for k, v in P0.items()}; sync(); t0 = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts[3:])), 1e3 * float(np.quantile(ts[3:], 0.95))
a = tm(lambda: W.W3.Env.apply(env, cl, q)); b = tm(lambda: W.W4.Env.apply(env, cl, q))
def fl():
    g0 = env._server_update(); flat = torch.cat([q[k].reshape(K, -1) for k in q], 1); torch.relu((flat @ g0) / (flat.norm(dim=1) * g0.norm() + 1e-12))
c = tm(fl, 8); out = dict(device=dev, K=K, model=model, fedavg_ms=a, with_learned_scoring_ms=b, learned_scoring_ms=(b[0] - a[0], b[1] - a[1]), fltrust_score_ms=c, threads=torch.get_num_threads()); print(json.dumps(out)); json.dump(out, open(f"{W.HERE}/out/bench_scoring_{model}_{dev.replace(':', '')}_K{K}.json", "w"))
