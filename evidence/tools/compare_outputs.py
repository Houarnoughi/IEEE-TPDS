"""Byte-for-byte comparison of regenerated outputs with frozen_reference/. Usage: compare_outputs.py <archive root> <output dir>"""
import sys, os, hashlib, json
A, O = sys.argv[1], sys.argv[2]; sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); ref = os.path.join(A, "frozen_reference"); rows = []; bad = 0
refs = sorted(os.path.relpath(os.path.join(d, f), ref) for d, _, fs in os.walk(ref) for f in fs)
for r in refs:
    o = os.path.join(O, r); a = sha(os.path.join(ref, r)); b = sha(o) if os.path.exists(o) else None; st = "IDENTICAL" if a == b else ("NOT REGENERATED" if b is None else "DIFFERS"); bad += st != "IDENTICAL"; rows.append((r, st, a, b))
g = lambda pred: [x for x in rows if pred(x[0])]
for name, sel in (("numbers.tex", lambda r: r == "numbers.tex"), ("tables written by make_numbers.py (24)", lambda r: os.path.basename(r).startswith("tab_") and os.path.basename(r) not in ("tab_confounds.tex", "tab_scoring.tex", "tab_systems.tex")), ("tables written by extract6.py (3)", lambda r: os.path.basename(r) in ("tab_confounds.tex", "tab_scoring.tex", "tab_systems.tex")), ("figure data and other generated files", lambda r: r.endswith(".csv") or r.endswith("numbers6.tex"))):
    x = g(sel); print(f"{name}: {sum(1 for y in x if y[1] == 'IDENTICAL')} of {len(x)} byte-identical" + "".join(f"\n    {y[1]}: {y[0]}" for y in x if y[1] != "IDENTICAL"))
extra = sorted(os.path.relpath(os.path.join(d, f), O) for d, _, fs in os.walk(os.path.join(O, "data")) for f in fs if f.endswith(".md"))
print(f"generated notes without a frozen reference in this candidate (not compared): {len(extra)}")
out = [json.load(open(os.path.join(O, "guard", f))) for f in sorted(os.listdir(os.path.join(O, "guard"))) if f.endswith(".json")]; outside = sorted({p for j in out for p in j["outside_allowed_roots"]})
print(f"files opened outside the archive inputs, the output directory and the Python installation: {len(outside)}" + "".join(f"\n    {p}" for p in outside[:10])); bad += len(outside)
json.dump(dict(outputs=[dict(file=r, status=s, sha256_reference=a, sha256_regenerated=b) for r, s, a, b in rows], outside=outside), open(os.path.join(O, "comparison.json"), "w"), indent=1)
sys.exit(1 if bad else 0)
