"""POST HOC tables: component ablation and validation-set size on development seeds; development versus held-out gain of the carried arms."""
import json, os, numpy as np
from math import sqrt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REG = list(json.load(open(f"{H}/manifests/REGIMES_v2.json"))["regimes"]); HELD = range(9600, 9620)
def dev(r, a, post=None):
    f = f"{H}/out/posthoc/dev/{r}__greedy_{a.replace('+', '-')}@{post}.json" if post else f"{H}/out/dev/{r}__greedy_{a}.json"
    return {x["seed"]: x["auc"] for x in json.load(open(f))} if os.path.exists(f) else None
def gain(r, a, post=None):
    x, p = dev(r, a, post), dev(r, "proxy"); return None if x is None else np.array([100 * (x[s] - p[s]) for s in p])
def row(name, a, post=None):
    g = [gain(r, a, post) for r in REG]
    if any(x is None for x in g): print(f"  {name:44s} (missing)"); return
    m = np.array([x.mean() for x in g]); per_seed = np.mean(np.array(g), 0); hw = 2.262 * per_seed.std(ddof=1) / sqrt(len(per_seed))
    print(f"  {name:44s} mean {m.mean():+5.2f} [{m.mean()-hw:+5.2f},{m.mean()+hw:+5.2f}] | plain {m[[0,1]].mean():+5.2f} (ordinary {m[0]:+5.2f}, skew {m[1]:+5.2f}) | defect regimes {m[2:].mean():+5.2f} | worst {m.min():+5.2f} ({REG[int(m.argmin())]})"); return m
print("=== POST HOC 1. Component ablation, development seeds 100-109, gain over the proxy in AUC pp (mean over the ten regimes; interval over seeds)")
print("  [features = value model inputs beyond the 9 pass-3 history features; coverage = class-coverage decode]")
T = {}
for name, a, post in (("pass-3 features refitted (no new component)", "l9r", None), ("coverage alone, proxy signal", "proxy+div", None), ("coverage alone, refitted pass-3 features", "l9r+div", None), ("label distribution alone", "lc", None), ("validation scoring alone", "val", None),
                      ("label distribution + coverage", "lc+div", None), ("validation + coverage [run post hoc]", "val+div", 200), ("label distribution + validation", "lcval", None), ("all three = lcval+div (selected)", "lcval+div", None)):
    T[a] = row(name, a, post)
if T.get("lcval+div") is not None and T.get("lc+div") is not None:
    full, novalid, base = T["lcval+div"].mean(), T["lc+div"].mean(), T["l9r"].mean()
    print(f"  -> without the validation set (lc+div): {novalid:+.2f} of {full:+.2f} pp = {100*novalid/full:.0f}% of the selected signal's development gain; the validation set adds {full-novalid:+.2f} pp. Over the refitted pass-3 features ({base:+.2f}), the new components add {full-base:+.2f} pp, of which {novalid-base:+.2f} pp without validation.")
print("\n=== POST HOC 2. Validation-set size, development seeds, lcval+div gain over the proxy (subsets of the 200 images)")
row("200 images (frozen model, frozen runs)", "lcval+div")
for v in (100, 50): row(f"{v} images, frozen 200-image model", "lcval+div", v); row(f"{v} images, model refitted at that size", f"lcval_v{v}+div", v)
row("0 images = lc+div (frozen)", "lc+div")
print("\n=== 4. Development versus held-out gain over the proxy (mean over the ten regimes), arms carried to held-out")
ho = lambda r, a: np.mean([100 * (json.load(open(f"{H}/out/heldout/{r}__greedy_{a.replace('+', '-')}__s{s}.json"))["auc"] - json.load(open(f"{H}/out/heldout/{r}__greedy_proxy__s{s}.json"))["auc"]) for s in HELD])
for a in ("lcval+div", "lc+div", "learned3", "proxy+div"):
    d = np.array([gain(r, a).mean() for r in REG]); h = np.array([ho(r, a) for r in REG]); print(f"  {a:10s} development {d.mean():+5.2f} | held-out {h.mean():+5.2f} | difference {h.mean()-d.mean():+5.2f} pp" + (" | per regime dev/held-out: " + ", ".join(f"{r} {x:+.1f}/{y:+.1f}" for r, x, y in zip(REG, d, h)) if a == "lcval+div" else ""))
print("  (lcval+div was chosen as the best of 12 development candidates; learned3, proxy+div and lc+div were not chosen by a maximum, so their differences show ordinary dev-to-held-out drift)")
