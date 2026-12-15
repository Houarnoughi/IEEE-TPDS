"""Release-local evidence inputs (packaging file; not part of experiments@a9600d7).
The original generator read (a) records and manifests under ~/mlsys-arcs, (b) constants out of six experiment code files and (c) four
numbers out of one calibration log. Here (a) comes from the directory named by ARCS_EVIDENCE_INPUTS and (b), (c) from the VALUES in
release_inputs/evidence_constants.json. No source line and no log line is stored: the functions below build the shortest text on which
the generator's unchanged regular expressions capture exactly the recorded values. There is no fallback: a missing variable,
directory or entry is an error."""
import json, os
def inputs_root():
    r = os.environ.get("ARCS_EVIDENCE_INPUTS")
    if not r or not os.path.isdir(r): raise RuntimeError("ARCS_EVIDENCE_INPUTS must name the archive's inputs/mlsys-arcs directory (run regenerate.sh)")
    return r.rstrip("/")
_C = None
def _e(rel):
    global _C
    if _C is None: _C = json.load(open(os.path.join(os.path.dirname(inputs_root()), "..", "release_inputs", "evidence_constants.json")))["entries"]
    return _C[rel]
_kv = lambda pairs: ", ".join(f"{k}={v}" for k, v in pairs)
def code_text(rel):
    e = _e(rel)
    if rel == "pass2/aopt2/controllers2.py": return f"DEFAULT_W = dict({_kv(e['pairs'])})\n"
    if rel == "pass1/aopt/world.py": return f"load_sigma={e['load_sigma_first']} load_rho={e['load_rho_first']}\nnp.abs(lz) * {e['load_scale_edge']}, np.abs(lz) * {e['load_scale_server']}\nDEFAULT = dict({_kv(e['pairs'])})\n"
    if rel == "pass2/aopt2/world2.py": return f"dirichlet={e['dirichlet_first']}\nDEFAULT = dict({_kv(e['pairs'])})\n"
    if rel == "pass1/run_ppo.sh": return f'ppo.py "$COU" {e["ppo_gamma"]} \n'
    if rel == "pass5/aopt5/controllers5.py": return f"np.where(z > t, {e['rule_multiplier']})\n"
    if rel == "pass6/aopt6/controllers6.py": return f"overcommit={e['overcommit']}\n"
    raise KeyError(rel)
def log_text(rel):
    e = _e(rel); assert rel == "pass6/logs/postphys.log"
    return "".join(f"{d} completion 0 train {e['first_two_train_s'][d][i]}\n" for i in (0, 1) for d in e["order_of_first_match"] if len(e["first_two_train_s"][d]) > i)
