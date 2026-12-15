"""Track B held-out stage: anchor + finalists of every optimizer run (chosen from development values by the frozen rule) are re-evaluated
on the 12 held-out seed/trace pairs with the test split. Resumable (cached per theta)."""
import sys, os, json, glob, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from aopt import search as S, controllers as C
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __name__ == "__main__":
    M = json.load(open(f"{H}/manifests/ARCSOPT_PASS1_v1.json")); tb = M["track_b"]; held = [tuple(x) for x in M["seeds"]["heldout"]]; pool = mp.get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    anchor_theta = S.encode_w(C.DEFAULT_W); anchor_dev = S.eval_theta((anchor_theta, [tuple(x) for x in tb["dev_bundle"]], tb["cfg"], "dev", "cuda:0")); jobs = {"anchor": [float(x) for x in anchor_theta]}; sel = {}
    for f in sorted(glob.glob(f"{H}/out/trackb/search_*.json")):
        r = json.load(open(f)); fin = S.finalists(r["history"], anchor_dev["auc"]); sel[(r["method"], r["optimizer_seed"])] = fin
        for k, th in fin.items(): jobs[f"{r['method']}|{r['optimizer_seed']}|{k}"] = th
    cache = f"{H}/out/trackb/heldout_cache.json"; done = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = {k: th for k, th in jobs.items() if json.dumps([round(x, 6) for x in th]) not in done}; uniq = {}
    for k, th in todo.items(): uniq.setdefault(json.dumps([round(x, 6) for x in th]), th)
    res = pool.map(S.eval_theta, [(np.array(th), held, tb["cfg"], "heldout", f"cuda:{j % 2}") for j, th in enumerate(uniq.values())])
    for k, r in zip(uniq, res): done[k] = r
    json.dump(done, open(cache, "w")); out = dict(anchor_dev=anchor_dev, anchor_heldout=done[json.dumps([round(x, 6) for x in jobs["anchor"]])], runs=[])
    for (m, o), fin in sel.items(): out["runs"].append(dict(method=m, optimizer_seed=o, finalists={k: dict(theta=th, weights=S.decode(th), heldout=done[json.dumps([round(x, 6) for x in th])]) for k, th in fin.items()}))
    json.dump(out, open(f"{H}/out/trackb/heldout_finalists.json", "w")); pool.close(); print("held-out thetas evaluated:", len(uniq), "runs:", len(sel))
