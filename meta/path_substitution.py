#!/usr/bin/env python3
"""Machine-specific paths in this release were replaced by fixed, reversible string substitutions (2026-12-14).

    python3 meta/path_substitution.py --check                      # verify that no original absolute home path is left
    python3 meta/path_substitution.py --restore /home/<user> DIR   # rebuild the original files into DIR and verify them
                                                                   # against meta/path_substitution_original.sha256

The original files are not shipped; their SHA-256 values are (meta/path_substitution_original.sha256), so the authors, who know
the original home directory, can rebuild them byte for byte. Rules (ORIG is the original home directory; the code already addresses everything else relative to the home directory):
  .sh/.cmds : ORIG/  -> $HOME/
  .py       : "ORIG/ -> __import__("os").path.expanduser("~/") + "
  other     : ORIG/  -> ~/
"""
import sys, os, hashlib, shutil

def rules(orig, ext):
    o = orig.rstrip("/")
    if ext in (".sh", ".cmds"): return [(f"{o}/", "$HOME/")]
    if ext == ".py": return [(f'"{o}/', '__import__("os").path.expanduser("~/") + "')]
    return [(f"{o}/", "~/")]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIST = os.path.join(ROOT, "meta", "path_substitution_original.sha256")

def apply(orig):
    out = []
    for d, _, fs in os.walk(ROOT):
        if os.path.join(ROOT, "meta") == d: continue
        for f in fs:
            p = os.path.join(d, f); ext = os.path.splitext(f)[1]
            try: t = open(p, encoding="utf-8", newline="").read()
            except UnicodeDecodeError: continue
            if orig.rstrip("/") + "/" not in t: continue
            for a, b in rules(orig, ext):
                assert b not in t, (p, b)  # reversibility: the replacement text must be new to the file
            h = hashlib.sha256(t.encode()).hexdigest()
            for a, b in rules(orig, ext): t = t.replace(a, b)
            assert orig.rstrip("/") + "/" not in t, p
            open(p, "w", encoding="utf-8", newline="").write(t); out.append((h, os.path.relpath(p, ROOT)))
    with open(LIST, "w") as fh:
        for h, r in sorted(out, key=lambda x: x[1]): fh.write(f"{h}  {r}\n")
    print(f"substituted paths in {len(out)} files")

def restore(orig, dest):
    bad = 0
    for line in open(LIST):
        h, rel = line.split(None, 1); rel = rel.strip(); ext = os.path.splitext(rel)[1]
        t = open(os.path.join(ROOT, rel), encoding="utf-8", newline="").read()
        for a, b in reversed(rules(orig, ext)): t = t.replace(b, a)
        ok = hashlib.sha256(t.encode()).hexdigest() == h; bad += not ok
        q = os.path.join(dest, rel); os.makedirs(os.path.dirname(q), exist_ok=True); open(q, "w", encoding="utf-8", newline="").write(t)
    print(f"restored into {dest}; {bad} file(s) differ from the recorded original SHA-256"); return bad == 0

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--apply"]: apply(a[1])
    elif a[:1] == ["--restore"]: sys.exit(0 if restore(a[1], a[2]) else 1)
    elif a[:1] == ["--check"]:
        import re
        hits = [os.path.relpath(os.path.join(d, f), ROOT) for d, _, fs in os.walk(ROOT) for f in fs
                if re.search(rb"/home/(?!pi[345]/|<user>)[a-z_][a-z0-9_-]*/", open(os.path.join(d, f), "rb").read())]
        print(f"absolute home paths of the original machine left: {len(hits)}", hits[:5]); sys.exit(1 if hits else 0)
    else: print(__doc__)
