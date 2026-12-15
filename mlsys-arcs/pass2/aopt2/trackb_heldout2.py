import sys, os, json, glob, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import search2 as S, controllers2 as C, world2 as W
if __name__ == "__main__":
    M = json.load(open(f"{W.HERE}/manifests/ARCSOPT_PASS2_v1.json")); tb = M["track_b"]; held = [tuple(x) for x in M["seeds"]["heldout"]]; pool = mp.get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4); key = lambda th: json.dumps([round(float(x), 6) for x in th])
    at = [float(x) for x in S.encode_w(C.DEFAULT_W)]; ap = f"{W.HERE}/out/trackb/anchor_dev.json"
    if not os.path.exists(ap): json.dump(S.eval_theta((np.array(at), [tuple(x) for x in tb["dev_bundle"]], tb["cfg"], "dev", "cuda:0")), open(ap, "w"))
    anchor = json.load(open(ap)); jobs = {"anchor": at}; sel = {}
    for f in sorted(glob.glob(f"{W.HERE}/out/trackb/search_*.json")):
        r = json.load(open(f)); fin = S.finalists(r["history"], anchor); sel[(r["method"], r["optimizer_seed"])] = fin
        for k, th in fin.items(): jobs[f"{r['method']}|{r['optimizer_seed']}|{k}"] = th
    cp = f"{W.HERE}/out/trackb/heldout_cache.json"; done = json.load(open(cp)) if os.path.exists(cp) else {}; uniq = {}
    for th in jobs.values():
        if key(th) not in done: uniq.setdefault(key(th), th)
    res = pool.map(S.eval_theta, [(np.array(th), held, tb["cfg"], "heldout", f"cuda:{j % 2}") for j, th in enumerate(uniq.values())])
    for k, r in zip(uniq, res): done[k] = r
    json.dump(done, open(cp, "w")); out = dict(anchor_dev=anchor, anchor_heldout=done[key(at)], runs=[dict(method=m, optimizer_seed=o, finalists={k: dict(theta=th, weights=S.decode(th), is_anchor=(key(th) == key(at)), heldout=done[key(th)]) for k, th in fin.items()}) for (m, o), fin in sel.items()])
    json.dump(out, open(f"{W.HERE}/out/trackb/heldout_finalists.json", "w")); pool.close(); print("held-out thetas evaluated now:", len(uniq), "optimizer runs:", len(sel))
