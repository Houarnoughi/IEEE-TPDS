"""Pass-3 Track B: the pass-2 search with noise-aware finalist selection (candidates re-evaluated on additional development runs, cost charged)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass2/aopt2")); import search2 as S, controllers2 as C2
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = json.load(open(f"{H}/manifests/TRACKB_v1.json")); key = lambda th: json.dumps([round(float(x), 6) for x in th])
def anchor(pool):
    p = f"{H}/out/trackb/anchor_dev12.json"
    if not os.path.exists(p):
        th = S.encode_w(C2.DEFAULT_W); r = pool.map(S.eval_theta, [(th, [tuple(x) for x in T["search_bundle"]], T["cfg"], "dev", "cuda:0"), (th, [tuple(x) for x in T["reeval_bundle"]], T["cfg"], "dev", "cuda:1")]); json.dump(dict(theta=[float(x) for x in th], search=r[0], reeval=r[1]), open(p, "w"))
    return json.load(open(p))
def mean12(a, b): return dict(auc=(3 * a["auc"] + 9 * b["auc"]) / 12, bytes=(3 * a["bytes"] + 9 * b["bytes"]) / 12)
if __name__ == "__main__":
    import multiprocessing as mp
    method, oseed = sys.argv[1], int(sys.argv[2]); out = f"{H}/out/trackb/run_{method}_o{oseed}.json"
    if os.path.exists(out): print("exists, skipped"); sys.exit(0)
    pool = mp.get_context("spawn").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4); A = anchor(pool); t0 = time.time()
    B = S.Budget(pool, [tuple(x) for x in T["search_bundle"]], T["cfg"], "dev", T["n_max"]); init = S.lhs(T["n_init"], np.random.default_rng(5000 + oseed)); rng = np.random.default_rng(6000 + 17 * oseed + sum(map(ord, method))); S.METHODS[method](B, rng, init)
    hist = list({key(h["theta"]): h for h in B.hist}.values()); F = B.F(); hv = [S.hypervolume(F[: i + 1]) for i in range(len(F))]; a = A["search"]
    c1 = sorted([h for h in hist if h["bytes"] <= 1.02 * a["bytes"]], key=lambda h: -h["auc"])[:5]; c2 = sorted([h for h in hist if h["auc"] >= a["auc"] - 0.003], key=lambda h: h["bytes"])[:5]; cand = list({key(h["theta"]): h for h in c1 + c2}.values())
    re = pool.map(S.eval_theta, [(np.array(h["theta"]), [tuple(x) for x in T["reeval_bundle"]], T["cfg"], "dev", f"cuda:{j % 2}") for j, h in enumerate(cand)]) if cand else []; A12 = mean12(A["search"], A["reeval"])
    C12 = [dict(theta=h["theta"], search=dict(auc=h["auc"], bytes=h["bytes"]), **mean12(h, r)) for h, r in zip(cand, re)]; f1 = [c for c in C12 if c["bytes"] <= A12["bytes"]]; f2 = [c for c in C12 if c["auc"] >= A12["auc"]]
    fin = {"F1_best_auc_within_anchor_bytes": (max(f1, key=lambda c: c["auc"])["theta"] if f1 else A["theta"]), "F2_fewest_bytes_at_anchor_auc": (min(f2, key=lambda c: c["bytes"])["theta"] if f2 else A["theta"])}
    naive = S.finalists(B.hist, dict(theta=A["theta"], auc=a["auc"], bytes=a["bytes"]))          # pass-2 rule on the 3-run search values, for comparison (not re-evaluated)
    json.dump(dict(method=method, optimizer_seed=oseed, search_evaluations=len(B.hist), search_fl_runs=sum(r["fl_runs"] for r in B.cache.values()), reeval_candidates=len(cand), reeval_fl_runs=9 * len(cand), total_fl_runs=sum(r["fl_runs"] for r in B.cache.values()) + 9 * len(cand),
                   hv_curve=hv, wall_s=time.time() - t0, optimizer_overhead_s=B.eval_wall and (time.time() - t0 - B.eval_wall), anchor12=A12, candidates=C12, finalists=fin, naive_finalists={"F1": naive["best_auc_within_anchor_bytes"], "F2": naive["fewest_bytes_at_anchor_auc"]}, history=B.hist), open(out, "w"))
    pool.close(); print(method, oseed, "HV@36 %.4f cand %d total FL runs %d %.0fs" % (hv[-1], len(cand), sum(r["fl_runs"] for r in B.cache.values()) + 9 * len(cand), time.time() - t0), flush=True)
