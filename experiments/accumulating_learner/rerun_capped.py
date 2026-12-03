"""Rerun the equations that q43r's time limit stopped (owner, 3 Dec: option 2; the 3,000-try budget must decide every
search, never the clock).

Each equation of a system is searched on its own (search_g1.search_system): its own random stream for the search
(default_rng([seed, eq])) and for its kept failures (default_rng([seed, eq, 7])); no result passes from one equation to
another. The equations share only the fitter's random stream (thorough fits' global search), which the system's
equations draw from in turn. So a finished equation's result stands, and a clock-stopped equation is searched again on
its own: same prior (the lineage's starting checkpoint), same per-equation search stream, a fitter seeded with the
lineage seed (as at the start of a system; for equation 0 this reproduces the stopped search and continues it; for
later equations the fitter's draws differ from an uninterrupted run, as in any rerun), the full budget (3,000 tries,
thorough cap 600), and the new time limit on CPU time (a safety net only). Results are cached per equation in
<rung>/rerun_capped.jsonl, so the cost check's equations are reused by the full rerun.

Steps: list (counts only) | check <n_systems> (the cost check: n systems chosen at random with a fixed seed among the
learner arms' clock-stopped systems, plus fresh's one) | run (all remaining) | merge (rewrite the first-search files:
originals kept as r1_wake.clock_stopped.json; hindsight's and matched's copies removed so they copy blend's again).
Usage: rerun_capped.py <workers> <step> [n]   (environment: G2H_TIME_CAP = the per-system limit, d x per equation)"""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

RUNG = "q43r"
DIR = LD.OUT / RUNG
CACHE = DIR / "rerun_capped.jsonl"
SOURCES = [f"{a}-s{s}" for a in ("blend", "net", "fresh") for s in LD.SEEDS]    # the distinct first searches
BUDGET, CAP, KEEP = 3000, 600, LD.KEEP_FAILURES


def spec_of(name):
    """The prior of the lineage's first search: its starting checkpoint (q41r's state; fresh: the size grammar)."""
    arm, s = name.split("-s")
    if arm == "fresh":
        return ("grammar", {d: str(LD.OUT / "size" / f"size_d{d}.npy") for d in (2, 4)})
    st = json.loads((LD.OUT / "q41r" / f"{name}.state.json").read_text())
    return ("confidence", st["net"], st["tables"]) if arm == "blend" else ("net", st["net"])


def jobs():
    recs = {s: {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{RUNG}-s{s}.json").read_text())["train"]} for s in LD.SEEDS}
    out = []
    for name in SOURCES:
        s = int(name.split("-s")[1])
        w = json.loads((DIR / name / "r1_wake.json").read_text())
        for y in w:
            for e in y["equations"]:
                if e.get("time_capped"):
                    out.append({"src": name, "seed": s, "id": y["id"], "eq": int(e["eq"]), "rec": recs[s][y["id"]],
                                "keep": KEEP if name.startswith("blend") else 0})
    return out


def rerun_job(args):
    j, spec, time_cap_eq = args
    import signal
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import fitter_g1 as FG
    import search_g1 as SG
    rec, i, seed = j["rec"], j["eq"], j["seed"]
    truth = [e["keys"] if isinstance(e, dict) else e for e in rec["structure"]]
    t0, c0 = time.time(), time.process_time()
    signal.signal(signal.SIGALRM, LD.C._alarm)
    signal.alarm(int(2 * time_cap_eq + 600))
    out = {"src": j["src"], "id": j["id"], "eq": i, "status": "done"}
    try:
        ctx = SG.system_context(np.array(rec["bursts"]), seed=seed)
        fitter = FG.make_fitter(ctx, seed=seed)
        se = SG.EquationSearchL1(i, ctx, BUDGET, LD.make_prior(spec), fitter, np.random.default_rng([seed, i]),
                                 time_cap=time_cap_eq, thorough_cap=CAP).run()
        sols = se.solutions()
        e = {"eq": i, "first_exact": se.eff["first_exact"], "structures": se.eff["structures"],
             "time_capped": se.eff["time_capped"], "solution": list(sols[0]["keys"]) if sols else None,
             "truth": SG.truth_record(se, ctx, truth[i]), **LD.timing_of(se.eff), "rerun": "3 Dec, clock-stopped first search"}
        if j["keep"]:
            e["failures"] = SG.failures_of(se, truth[i], j["keep"], np.random.default_rng([seed, i, 7]))
        out["equation"] = e
        out["fitter_stats"] = dict(fitter.stats)
    except LD.C._Limit:
        out["status"] = "safety limit"
    except Exception as ex:
        out["status"] = "error"
        out["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
    finally:
        signal.alarm(0)
    out["seconds"], out["cpu_seconds"] = time.time() - t0, time.process_time() - c0
    return out


def done_keys():
    if not CACHE.exists():
        return set()
    return {(r["src"], r["id"], r["eq"]) for r in map(json.loads, CACHE.read_text().splitlines()) if r["status"] == "done"}


def run(todo, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    cap_eq = LD.C.TIME_CAP / 4
    specs = {name: spec_of(name) for name in SOURCES}
    have = done_keys()
    todo = [j for j in todo if (j["src"], j["id"], j["eq"]) not in have]
    print(f"{len(todo)} equations to search (time limit {cap_eq:.0f} CPU-s per equation; {workers} workers)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(CACHE, "a") as fh:
        futs = [ex.submit(rerun_job, (j, specs[j["src"]], cap_eq)) for j in todo]
        for n, f in enumerate(as_completed(futs)):
            r = f.result()
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            e = r.get("equation") or {}
            print(f"   {n + 1}/{len(todo)} {r['src']} eq {r['eq']}: {r['status']}; solved {e.get('first_exact') is not None}; "
                  f"structures {e.get('structures')}; CPU {r['cpu_seconds']:.0f} s, wall {r['seconds']:.0f} s; clock-stopped "
                  f"{e.get('time_capped')}; longest candidate {e.get('longest_eval_cpu', 0) or 0:.0f} CPU-s "
                  f"({time.time() - t0:.0f} s)", flush=True)


def step_check(workers, n):
    import numpy as np
    all_ = jobs()
    systems = sorted({(j["src"], j["id"]) for j in all_ if not j["src"].startswith("fresh")})
    rng = np.random.default_rng(LD.stable("q43r rerun cost check"))
    pick = {systems[int(k)] for k in rng.choice(len(systems), n, replace=False)}
    chosen = [j for j in all_ if (j["src"], j["id"]) in pick or j["src"].startswith("fresh")]
    print(f"cost check: {len(pick)} learner systems ({sorted(s for s, _ in pick)}) and fresh's clock-stopped equation(s): "
          f"{len(chosen)} equations", flush=True)
    run(chosen, workers)


def step_merge():
    rows = [r for r in map(json.loads, CACHE.read_text().splitlines())]
    by = {(r["src"], r["id"], r["eq"]): r for r in rows if r["status"] == "done"}
    bad = [r for r in rows if r["status"] != "done" or r["equation"]["time_capped"]]
    need = jobs()
    missing = [j for j in need if (j["src"], j["id"], j["eq"]) not in by]
    if bad or missing:
        raise SystemExit(f"not merging: {len(bad)} reruns not finished or stopped by the clock; {len(missing)} not rerun")
    for name in SOURCES:
        wp = DIR / name / "r1_wake.json"
        keep = DIR / name / "r1_wake.clock_stopped.json"
        w = json.loads((keep if keep.exists() else wp).read_text())
        if not keep.exists():
            keep.write_text(json.dumps(w, default=float))
        fp = DIR / name / "r1_wake_failures.json"
        fails = json.loads(fp.read_text()) if fp.exists() else None
        if fails is not None and not (DIR / name / "r1_wake_failures.clock_stopped.json").exists():
            (DIR / name / "r1_wake_failures.clock_stopped.json").write_text(json.dumps(fails, default=float))
        n = 0
        for y in w:
            for k, e in enumerate(y["equations"]):
                r = by.get((name, y["id"], int(e["eq"])))
                if r is None:
                    continue
                new = dict(r["equation"])
                f_ = new.pop("failures", None)
                y["equations"][k] = new
                if fails is not None and f_ is not None:
                    fails[y["id"]]["equations"][int(e["eq"])] = f_
                y["seconds"] = y.get("seconds", 0) + r["seconds"]
                n += 1
            y["solved"] = y["status"] == "done" and all(e["first_exact"] is not None for e in y["equations"])
        wp.write_text(json.dumps(w, default=float))
        if fails is not None:
            fp.write_text(json.dumps(fails, default=float))
        print(f"{name}: {n} equations replaced; training systems solved {sum(y['solved'] for y in w)} of {len(w)}")
    for arm in ("hind", "match"):
        for s in LD.SEEDS:
            for f in ("r1_wake.json", "r1_wake_failures.json"):
                p = DIR / f"{arm}-s{s}" / f
                if p.exists():
                    p.unlink()
    print("hindsight's and matched's copies removed; they copy blend's corrected first search when the run resumes")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    if step == "list":
        js = jobs()
        from collections import Counter
        print(Counter(j["src"].split("-s")[0] for j in js), "equations;", len({(j["src"], j["id"]) for j in js}), "systems")
    elif step == "check":
        step_check(workers, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    elif step == "run":
        run(jobs(), workers)
    elif step == "merge":
        step_merge()
    else:
        raise SystemExit(f"unknown step {step}")


if __name__ == "__main__":
    main()
