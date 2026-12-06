"""How often does a single fit of the TRUE equation fail to match its own recordings? (owner, 6 Dec, item 3a)

For every judgeable held-out system of the re-climb (cL5s ... q41r) and q43r: the system's context is built as the
checker builds it (search_g1.system_context from the recordings, the lineage seed), then each equation's true structure
is fitted K times, each time by a fresh fitter with its own random stream (fitter seed [s, 1000 + k]), exactly as the
checker fits a structure (fitter_g1.evaluate_structure: ordinary fit, gate, rescue / thorough fit, step-integral refit,
held-back check). A fit "matches its own recordings" when evaluate_structure calls it exact (the recording checks).
Only the thorough fits draw random numbers (their global search), so a structure whose ordinary fit already passes is
deterministic. Records per (system, equation, k): exact, the ordinary fit's relative rate error, gate, thorough or
rescue, the refit errors, degenerate, seconds. Results in g2h/fit_retry/fits.jsonl.
Usage: fit_retry_measure.py <workers> <check|run|report> [K]"""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

RUNGS = ["cL5s", "cL6s", "cL7s", "a1wr", "a2r", "br", "cr", "e12r", "p8r", "p10r", "q23r", "q31r", "q33gr", "q41r", "q43r"]
DIR = LD.OUT.parent / "fit_retry"


def systems():
    out = []
    for rung in RUNGS:
        vp = LD.OUT / rung / "vet.json"
        verdicts = json.loads(vp.read_text())["verdicts"] if vp.exists() else {}
        for s in LD.SEEDS:
            gp = LD.OUT / "gen" / f"{rung}-s{s}.json"
            if not gp.exists():
                continue
            for r in json.loads(gp.read_text())["test"]:
                v = verdicts.get(r["id"])
                if v is not None and not v["unjudgeable"]:
                    out.append((rung, s, r))
    return out


def fit_job(args):
    rung, s, rec, K = args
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
    for k in range(K):
        fitter = FG.make_fitter(ctx, seed=[s, 1000 + k])
        for i, keys in enumerate(truth):
            t0 = time.process_time()
            try:
                nd = FG.evaluate_structure(tuple(keys), ctx, i, fitter)
                row = {"exact": nd["exact"], "rel_rate": nd["rel_rate"], "gate": nd["gate"], "thorough": nd["thorough"],
                       "rel_t": nd["rel_t"], "rel_v": nd["rel_v"], "tau": nd["tau"], "degenerate": nd["degenerate"]}
            except Exception as ex:                                   # a crash counts as a failed fit
                row = {"exact": False, "error": f"{type(ex).__name__}: {str(ex)[:120]}"}
            row.update({"rung": rung, "seed": s, "id": rec["id"], "eq": i, "k": k, "n_terms": len(keys),
                        "nonlinear": sum(FG.info(kk).k > 0 for kk in keys), "cpu": time.process_time() - t0})
            rows.append(row)
    return rows


def run(items, K, workers, out):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {r["id"] for r in map(json.loads, out.read_text().splitlines())}
    todo = [(rung, s, r, K) for rung, s, r in items if r["id"] not in done]
    print(f"{len(todo)} systems x {K} fits ({len(done)} done); {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(out, "a") as fh:
        for n, f in enumerate(as_completed([ex.submit(fit_job, j) for j in todo])):
            for row in f.result():
                fh.write(json.dumps(row, default=float) + "\n")
            fh.flush()
            if n % 25 == 0:
                print(f"   {n + 1} of {len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    return time.time() - t0


def report(path):
    import numpy as np
    from collections import defaultdict
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    K = 1 + max(r["k"] for r in rows)
    per_eq = defaultdict(list)
    for r in rows:
        per_eq[(r["id"], r["eq"])].append(r)
    n_sys = len({r["id"] for r in rows})
    fails = [r for r in rows if not r["exact"]]
    print(f"{n_sys} systems, {len(per_eq)} equations, {len(rows)} single fits (K = {K}); CPU per fit: median "
          f"{np.median([r['cpu'] for r in rows]):.1f} s, 90th {np.percentile([r['cpu'] for r in rows], 90):.1f} s")
    print(f"single fits that do not match their own recordings: {len(fails)} of {len(rows)} "
          f"({100 * len(fails) / len(rows):.2f}%)")
    always = [k for k, v in per_eq.items() if not any(x["exact"] for x in v)]
    some = [k for k, v in per_eq.items() if any(x["exact"] for x in v) and not all(x["exact"] for x in v)]
    print(f"equations: always matched {len(per_eq) - len(always) - len(some)}, sometimes failed {len(some)}, never matched "
          f"{len(always)}")
    for key in some:
        v = per_eq[key]
        print(f"   {key[0]} eq {key[1]}: failed {sum(not x['exact'] for x in v)} of {len(v)}; terms {v[0]['n_terms']}, "
              f"nonlinear {v[0]['nonlinear']}; ordinary-fit rate error {v[0].get('rel_rate', float('nan')):.1e}")
    sysf = defaultdict(lambda: [True] * K)
    for r in rows:
        if not r["exact"]:
            sysf[r["id"]][r["k"]] = False
    sys_fail = sum(1 for v in sysf.values() for ok in v if not ok)
    print(f"whole-system fits (all equations matched) failing: {sys_fail} of {n_sys * K} ({100 * sys_fail / (n_sys * K):.2f}%)")
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        b = by[(r["rung"], r["nonlinear"] >= 2)]
        b[0] += 1
        b[1] += not r["exact"]
    print("by rung (fits, failed; equations with 2 or more nonlinear terms marked *): " + "; ".join(
        f"{rg}{'*' if nl else ''} {n}/{f}" for (rg, nl), (n, f) in sorted(by.items()) if f))
    p = [sum(not x["exact"] for x in per_eq[k]) / K for k in some]
    for R in (1, 2, 3, 5, 8):
        miss = sum(pp ** (R + 1) for pp in p)
        print(f"retries {R}: expected equations still failing after {R} retries (of the {len(some)} that sometimes fail): "
              f"{miss:.3f}")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    items = systems()
    if step == "check":
        import numpy as np
        rng = np.random.default_rng(LD.stable("fit retry cost check"))
        pick = [items[int(j)] for j in rng.choice(len(items), 12, replace=False)]
        out = DIR / "check.jsonl"
        t = run(pick, K, workers, out)
        print(f"cost check: {len(pick)} systems in {t:.0f}s on {workers} workers; full set {len(items)} systems")
        report(out)
    elif step == "run":
        t = run(items, K, workers, DIR / "fits.jsonl")
        print(f"done in {t:.0f}s")
        report(DIR / "fits.jsonl")
    elif step == "report":
        report(DIR / "fits.jsonl")


if __name__ == "__main__":
    main()
