"""Runs one generator script and records every file it opens. Fails (exit 3) if a file outside the allowed roots is opened for reading:
the allowed roots are the fresh output directory, the archive's inputs/ and release_inputs/ directories, and the Python installation.
Usage: guarded_run.py <archive root> <output dir> <script relative to the output dir> <log file>"""
import sys, os, runpy, json, sysconfig
A, O, script, logf = os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2]), sys.argv[3], sys.argv[4]
ok_roots = [O, os.path.join(A, "inputs"), os.path.join(A, "release_inputs")]; py_roots = sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"]) if p})
R, W, OUTSIDE, LISTED = set(), set(), set(), set()
def hook(ev, a):
    if ev == "open" and isinstance(a[0], str):
        p = os.path.realpath(a[0]); m = a[1] if len(a) > 1 and isinstance(a[1], str) else "r"
        if any(p == r or p.startswith(r + os.sep) for r in py_roots): return
        (W if any(c in m for c in "wax+") else R).add(p)
        if not any(p == r or p.startswith(r + os.sep) for r in ok_roots): OUTSIDE.add(p)
    elif ev in ("os.listdir", "os.scandir", "glob.glob") and a and isinstance(a[0], str): LISTED.add(a[0])
sys.addaudithook(hook); os.chdir(O); sys.argv = [script]; sys.path.insert(0, os.path.join(O, os.path.dirname(script))); code = 0
try: runpy.run_path(script, run_name="__main__")
except SystemExit as e: code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
except BaseException as e:
    import traceback; traceback.print_exc(); code = 1
json.dump(dict(script=script, exit=code, read=sorted(R), written=sorted(W), outside_allowed_roots=sorted(OUTSIDE), listed=sorted(LISTED)), open(logf, "w"), indent=0)
if OUTSIDE: print("GUARD: files opened outside the allowed roots:", sorted(OUTSIDE)[:5], file=sys.stderr); code = code or 3
sys.exit(code)
