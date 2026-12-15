#!/bin/bash
# Quick smoke test of the extracted archive. Needs only bash, sha256sum and python3 (standard library). Runs no experiment and no
# training, and writes nothing into the archive. It checks integrity and consistency; it does NOT show that results reproduce.
cd "$(dirname "$0")" || exit 2; fail=0; say(){ echo "[$1] $2"; if [ "$1" = FAIL ]; then fail=1; fi; return 0; }
for t in sha256sum python3; do command -v $t >/dev/null || { echo "missing tool: $t"; exit 2; }; done; n=$(wc -l < FILES.sha256); bad=$(sha256sum -c FILES.sha256 2>/dev/null | grep -vc ': OK$'); if [ "$bad" = 0 ]; then say PASS "file manifest: $n files match FILES.sha256"; else say FAIL "file manifest: $bad of $n files differ or are missing"; fi
PYTHONDONTWRITEBYTECODE=1 python3 -I - <<'PY' || fail=1
import os, sys, json, hashlib, glob
ok = True
def say(s, m):
    global ok; print(f"[{s}] {m}"); ok = ok and s != "FAIL"
py = [os.path.join(d, f) for d, _, fs in os.walk(".") for f in fs if f.endswith(".py")]; bad = []
for f in py:
    try: compile(open(f, encoding="utf-8").read(), f, "exec")
    except Exception as e: bad.append(f"{f}: {type(e).__name__}")
say("FAIL" if bad else "PASS", f"syntax: {len(py) - len(bad)} of {len(py)} Python files compile" + (f"; failing: {bad[:5]}" if bad else ""))
js = [os.path.join(d, f) for d, _, fs in os.walk(".") for f in fs if f.endswith(".json")]; bad = []
for f in js:
    try: json.load(open(f))
    except Exception: bad.append(f)
say("FAIL" if bad else "PASS", f"JSON: {len(js) - len(bad)} of {len(js)} files parse" + (f"; failing: {bad[:5]}" if bad else ""))
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); n = b = 0
for s in glob.glob("mlsys-arcs/pass6/manifests/*.sha256") + glob.glob("evidence/generator/data/prereg/*.sha256"):
    h = open(s).read().split()[0]; t = next((x for x in (s[:-7] + ".json", s[:-7] + ".md") if os.path.exists(x)), None)
    if t: n += 1; b += sha(t) != h
say("FAIL" if b else "PASS", f"frozen plans and manifests: {n - b} of {n} match their recorded SHA-256")
n = b = skipped = 0
for p in ("pass1", "pass2", "pass3", "pass4", "pass5"):
    for line in open(f"mlsys-arcs/{p}/MANIFEST_SHA256SUMS.txt"):
        h, rel = line.split(None, 1); rel = rel.strip().lstrip("*"); f = f"mlsys-arcs/{p}/{rel}"
        if os.path.exists(f): n += 1; b += sha(f) != h
        else: skipped += 1
say("FAIL" if b else "PASS", f"pass 1-5 hash lists: {n - b} of {n} staged files match; {skipped} listed files are not in the archive (excluded outputs)")
m = json.load(open("evidence/generator/data/src6/redraw_manifest.json"))["heldout"]; one = m["missing"][0] if len(m["missing"]) == 1 else {}
say("PASS" if (m["done"], m["planned"]) == (4319, 4320) and one.get("redraw") == 2 and one.get("seed") == 9808 and one.get("regime") == "skew" and one.get("arm", "").startswith("oort") else "FAIL", f"redraw coverage recorded as {m['done']} of {m['planned']} held-out redraw runs; missing: {one}")
w = [l.split()[1] for l in open("meta/withheld_third_party_derived.sha256")]; present = [f for f in w if os.path.exists(f)]
print(f"[INFO] withheld files present: {len(present)} of {len(w)}" + ("" if present else " -> pass-6 runs need them (Oort port, AUTHOR_DECISIONS.md item 2); evidence/regenerate.sh does not"))
import re
left = [os.path.join(d, f) for d, _, fs in os.walk(".") for f in fs
        if re.search(rb"/home/(?!pi[345]/|<user>)[a-z_][a-z0-9_-]*/", open(os.path.join(d, f), "rb").read())]
say("FAIL" if left else "PASS", f"machine-specific home paths: {len(left)} files" + (f": {left[:5]}" if left else ""))
clutter = [os.path.join(d, x) for d, ds, fs in os.walk(".") for x in ds + fs
           if x in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".DS_Store", "Thumbs.db") or x.endswith((".pyc", ".pyo", ".egg-info"))]
say("FAIL" if clutter else "PASS", f"cache/build clutter: {len(clutter)} entries")
sys.exit(0 if ok else 1)
PY
[ $fail = 0 ] && echo "SMOKE TEST PASSED (integrity and consistency only)" || { echo "SMOKE TEST FAILED"; exit 1; }
