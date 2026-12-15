"""Background load generator for the 'contended' physical condition: loops replay episodes (development seeds, results discarded) until killed. Usage: bgload.py <gpu>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world6 as W
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass5/aopt5")); import controllers5 as C
cfg = dict(json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]["ordinary"]); cfg.pop("target", None); s = 500
while True: W.run_episode(C.make("proxy")[0], cfg, s, s, "dev", f"cuda:{sys.argv[1]}"); s = 500 + (s - 499) % 50
