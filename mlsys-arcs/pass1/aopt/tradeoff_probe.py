import sys, os, json, time, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from aopt import search as S, controllers as C
if __name__ == "__main__":
    cfg = dict(deadline_s=2.0, time_budget_s=60.0, byte_cap=1e12, max_rounds=60); bundle = [(200, 200), (201, 201), (202, 202)]; W0 = C.DEFAULT_W
    cands = {"anchor": W0, "w_b=0": dict(W0, w_b=0.0), "w_b=1.0": dict(W0, w_b=1.0), "q4=0.3": dict(W0, q4=0.3), "q4=0.3,q8=0.6": dict(W0, q4=0.3, q8=0.6), "q4=0.3,w_b=0": dict(W0, q4=0.3, w_b=0.0), "margin=0.3": dict(W0, margin=0.3), "w_r=1,w_d=2": dict(W0, w_r=1.0, w_d=2.0)}
    pool = mp.get_context("spawn").Pool(4); t0 = time.time(); res = pool.map(S.eval_theta, [(S.encode_w(w), bundle, cfg, "dev", f"cuda:{j % 2}") for j, w in enumerate(cands.values())])
    for k, r in zip(cands, res): print(f"{k:16s} auc {r['auc']:.4f} final {r['final_acc']:.4f} bytes {r['bytes']/1e6:6.1f} MB  fail {np.mean([x['failures'] for x in r['per_run']]):.1f} succ {np.mean([x['successes'] for x in r['per_run']]):.0f} per-run auc {[round(x['auc'],3) for x in r['per_run']]} {r['seconds']:.0f}s")
    print("wall %.0fs" % (time.time() - t0)); json.dump(dict(zip(cands, res)), open("out/tradeoff_probe.json", "w"))
