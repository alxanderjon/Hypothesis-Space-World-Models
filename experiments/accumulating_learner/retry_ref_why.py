"""Why do references still miss their recordings after the retry rule (5 refits, new term orders and random starting
guesses)? For each reference retry_rejudge.py left unjudgeable for "reference fails the recordings": the true structure
refitted exactly as the check fits it (rollout_check.refit, equations in order with the system's fitter, as check_job
fits the reference first), and for each equation that still misses: whether a term is degenerate on the data (singular
there, or collapsed into a polynomial), the rate error, the step-integral errors on the fitting and held-back
recordings against the equation's tolerance. Counts and ids of removed (never used) held-out systems only.
Usage: retry_ref_why.py <workers>"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("G2H_RUN", "ladder")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import retry_rejudge as RR                                       # noqa: E402


def job(args):
    rec, s = args
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import fitter_g1 as FG
    import rollout_check as RC
    import search_g1 as SG
    ctx = SG.system_context(np.array(rec["bursts"]), seed=s)
    fitter = FG.make_fitter(ctx, seed=s)
    out = []
    for i, e in enumerate(rec["structure"]):
        keys = e["keys"] if isinstance(e, dict) else e
        nd = RC.refit(keys, ctx, i, fitter, s)
        if not nd["exact"]:
            num = lambda v: float(v) if v is not None and np.isfinite(v) else None
            out.append({"id": rec["id"], "eq": i, "n_terms": len(keys), "nonlinear": FG.FitterL1.nonlinear(keys),
                        "degenerate": bool(nd["degenerate"]), "rel_rate": num(nd["rel_rate"]), "rel_t": num(nd["rel_t"]),
                        "rel_v": num(nd["rel_v"]), "tau": num(nd["tau"]), "floor_rel": num(nd["floor_rel"]),
                        "gate": bool(nd["gate"]), "retries": nd["retries"]})
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers = int(sys.argv[1])
    rows = {(r["kind"], r["id"]): r for r in map(json.loads, (RR.OUT / "rows.jsonl").read_text().splitlines())}
    J = [(it[5][0], it[5][2]) for it in RR.items() if it[0] == "reference" and not rows[("reference", it[4])]["recordings_exact"]]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        res = [x for part in ex.map(job, J) for x in part]
    (RR.OUT / "ref_why.json").write_text(json.dumps(res, indent=1))
    print(f"{len(J)} references still missing their recordings; {len(res)} equations miss:")
    for r in res:
        why = "a term degenerate on the data" if r["degenerate"] else (
            "rate fit far off (no thorough fit)" if not r["gate"] else
            f"step-integral error {max(r['rel_t'] or 9e9, r['rel_v'] or 9e9):.1e} above the tolerance {r['tau']:.1e}")
        print(f"   {r['id']} eq {r['eq']} ({r['n_terms']} terms, {r['nonlinear']} with constants): {why}; rate error "
              f"{r['rel_rate']:.1e}; noise floor {r['floor_rel']:.1e}")


if __name__ == "__main__":
    main()
