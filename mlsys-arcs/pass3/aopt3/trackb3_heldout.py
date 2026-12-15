import sys, os, json, glob, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass2/aopt2")); import search2 as S
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = json.load(open(f"{H}/manifests/TRACKB_v1.json")); key = lambda th: json.dumps([round(float(x), 6) for x in th])
if __name__ == "__main__":
    pool = mp.get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4); A = json.load(open(f"{H}/out/trackb/anchor_dev12.json")); runs = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/trackb/run_*.json"))]; jobs = {key(A["theta"]): A["theta"]}
    for r in runs:
        for th in list(r["finalists"].values()) + list(r["naive_finalists"].values()): jobs.setdefault(key(th), th)
    cp = f"{H}/out/trackb/heldout_cache.json"; done = json.load(open(cp)) if os.path.exists(cp) else {}; todo = {k: th for k, th in jobs.items() if k not in done}
    res = pool.map(S.eval_theta, [(np.array(th), [tuple(x) for x in T["heldout"]], T["cfg"], "heldout", f"cuda:{j % 2}") for j, th in enumerate(todo.values())])
    for k, r in zip(todo, res): done[k] = r
    json.dump(done, open(cp, "w")); g = lambda th: dict(auc=done[key(th)]["auc"], bytes=done[key(th)]["bytes"])
    json.dump(dict(anchor=g(A["theta"]), runs=[dict(method=r["method"], optimizer_seed=r["optimizer_seed"], F1=g(r["finalists"]["F1_best_auc_within_anchor_bytes"]), F2=g(r["finalists"]["F2_fewest_bytes_at_anchor_auc"]), naive_F1=g(r["naive_finalists"]["F1"]), naive_F2=g(r["naive_finalists"]["F2"])) for r in runs]), open(f"{H}/out/trackb/heldout.json", "w")); pool.close(); print("held-out thetas evaluated:", len(todo))
