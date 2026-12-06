"""Does the ORDER of an equation's terms decide whether its fit matches the recordings? (owner, 6 Dec, item 3a)

p10r-s1-test-10: the true structure, fitted cold (no warm start) with its terms in the order the search wrote them,
lands in a wrong basin (ordinary fit relative rate error 0.23, beyond the rescue threshold 0.1, so no thorough fit);
in the order the true structure lists them it fits to 3e-14. The ordinary fit sweeps the nonlinear terms one at a
time in the listed order, so the order acts as the fit's starting point. Here, for every judgeable held-out system of
the re-climb and q43r, every equation's true structure is fitted cold in every order of its terms (all permutations),
each with a fresh fitter (seed [s, 2000 + p]), exactly as the checker fits a structure (evaluate_structure).
Results in g2h/fit_retry/orders.jsonl. Usage: fit_order_measure.py <workers> <run|report>"""

import itertools
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import fit_retry_measure as FR                                   # noqa: E402

OUT = FR.DIR / "orders.jsonl"


def order_job(args):
    rung, s, rec = args
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import fitter_g1 as FG
    import search_g1 as SG
    truth = [e["keys"] if isinstance(e, dict) else e for e in rec["structure"]]
    ctx = SG.system_context(np.array(rec["bursts"]), seed=s)
    rows = []
    for i, keys in enumerate(truth):
        for p, perm in enumerate(itertools.permutations(keys)):
            fitter = FG.make_fitter(ctx, seed=[s, 2000 + p])
            t0 = time.process_time()
            try:
                nd = FG.evaluate_structure(tuple(perm), ctx, i, fitter)
                row = {"exact": nd["exact"], "rel_rate": nd["rel_rate"], "gate": nd["gate"], "thorough": nd["thorough"]}
            except Exception as ex:
                row = {"exact": False, "error": f"{type(ex).__name__}: {str(ex)[:120]}"}
            row.update({"rung": rung, "seed": s, "id": rec["id"], "eq": i, "perm": p, "listed_order": list(perm) == list(keys),
                        "n_terms": len(keys), "nonlinear": sum(FG.info(kk).k > 0 for kk in keys), "cpu": time.process_time() - t0})
            rows.append(row)
    return rows


def report():
    import numpy as np
    from collections import defaultdict
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    per_eq = defaultdict(list)
    for r in rows:
        per_eq[(r["id"], r["eq"])].append(r)
    n = len(rows)
    bad = [r for r in rows if not r["exact"]]
    print(f"{len({r['id'] for r in rows})} systems, {len(per_eq)} equations, {n} cold fits over all term orders; "
          f"CPU per fit median {np.median([r['cpu'] for r in rows]):.1f} s")
    print(f"cold fits that do not match their own recordings: {len(bad)} of {n} ({100 * len(bad) / n:.2f}%)")
    some = [k for k, v in per_eq.items() if any(x["exact"] for x in v) and not all(x["exact"] for x in v)]
    never = [k for k, v in per_eq.items() if not any(x["exact"] for x in v)]
    print(f"equations: every order matched {len(per_eq) - len(some) - len(never)}; some orders fail {len(some)}; no order "
          f"matches {len(never)}")
    listed_bad = sum(1 for v in per_eq.values() for x in v if x["listed_order"] and not x["exact"])
    print(f"in the true structure's own listed order: {listed_bad} of {len(per_eq)} equations fail")
    by_nl = defaultdict(lambda: [0, 0])
    for r in rows:
        by_nl[r["nonlinear"]][0] += 1
        by_nl[r["nonlinear"]][1] += not r["exact"]
    print("by number of nonlinear terms (fits, failed): " + "; ".join(f"{k}: {a}/{b}" for k, (a, b) in sorted(by_nl.items())))
    for k in some[:40]:
        v = per_eq[k]
        print(f"   {k[0]} eq {k[1]}: {sum(not x['exact'] for x in v)} of {len(v)} orders fail; nonlinear {v[0]['nonlinear']}; "
              f"failing rate errors {sorted(round(x.get('rel_rate', float('nan')), 3) for x in v if not x['exact'])}")
    # a retry rule: refit in R more orders (or fresh starts) if a fit fails; chance all fail, if orders were drawn at random
    p = [sum(not x["exact"] for x in per_eq[k]) / len(per_eq[k]) for k in some]
    for R in (1, 2, 3, 5):
        print(f"retries {R}: expected equations still failing (of {len(some)}): {sum(pp ** (R + 1) for pp in p):.3f}")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    if step == "run":
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from multiprocessing import get_context
        items = FR.systems()
        done = {r["id"] for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
        todo = [it for it in items if it[2]["id"] not in done]
        print(f"{len(todo)} systems ({len(done)} done)", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(OUT, "a") as fh:
            for n, f in enumerate(as_completed([ex.submit(order_job, j) for j in todo])):
                for row in f.result():
                    fh.write(json.dumps(row, default=float) + "\n")
                fh.flush()
                if n % 50 == 0:
                    print(f"   {n + 1} of {len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        print(f"done in {time.time() - t0:.0f}s")
    report()


if __name__ == "__main__":
    main()
