"""The forgetting test, rebuilt under option B (owner, 1 Dec, item 5).

The fixed set: 2 held-out systems per re-climb level, chosen at random with a fixed seed among the level's held-out
systems that the vet step judged judgeable (the true structure refitted from the recordings passes the recording checks
and stays under the ceilings). Every saved checkpoint (the state after each level: blend and network arms, 3 seeds)
searches every system of the set at 3,000 tries (thorough cap 600, the ladder's test budget), with the lineage's seed;
each found solution is then judged under option B (rollout_check.check_job, the reference built once per system).
Per checkpoint: systems solved and median tries per solve (an equation's tries before its first plausibly exact
structure, over the equations of the solved systems). Forgetting: a system solved by a lineage's checkpoint after the
system's own level that a later checkpoint of the same lineage fails, or needs clearly more tries for (more than twice
the tries and at least 20 more, median over its equations). Misses are classified as in ladder.classify_misses.
Usage: forget_probe.py <workers> <pick|cost|run|judge|report>"""

import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

RUNGS = ["cL5s", "cL6s", "cL7s", "a1wr", "a2r", "br", "cr", "e12r", "p8r", "p10r", "q23r", "q31r", "q33gr", "q41r"]
DIR = LD.OUT.parent / "forget"
BUDGET, CAP = 3000, 600
COST_CKPT = ("q41r", "blend", 1)


def probe_set():
    return json.loads((DIR / "probe_set.json").read_text())


def records():
    out = {}
    for p in probe_set():
        out[p["id"]] = {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{p['rung']}-s{p['seed']}.json").read_text())["test"]}[p["id"]]
    return out


def checkpoints():
    out = []
    for rung in RUNGS:
        for arm in ("blend", "net"):
            for s in LD.SEEDS:
                st = json.loads((LD.OUT / rung / f"{arm}-s{s}.state.json").read_text())
                spec = ("confidence", st["net"], st["tables"]) if arm == "blend" else ("net", st["net"])
                out.append({"tag": f"{rung}/{arm}-s{s}", "rung": rung, "arm": arm, "seed": s, "spec": spec})
    return out


def step_pick():
    import numpy as np
    DIR.mkdir(parents=True, exist_ok=True)
    chosen = []
    for rung in RUNGS:
        vet = json.loads((LD.OUT / rung / "vet.json").read_text())["verdicts"]
        pool = [(s, r["id"]) for s in LD.SEEDS for r in json.loads((LD.OUT / "gen" / f"{rung}-s{s}.json").read_text())["test"]
                if r["id"] in vet and not vet[r["id"]]["unjudgeable"]]
        rng = np.random.default_rng(LD.stable("forgetting probe", rung))
        for j in rng.choice(len(pool), 2, replace=False):
            s, sid = pool[int(j)]
            chosen.append({"rung": rung, "seed": s, "id": sid})
    (DIR / "probe_set.json").write_text(json.dumps(chosen, indent=1))
    print("\n".join(f"{p['rung']}: {p['id']}" for p in chosen))


class Cap(BaseException):
    pass


def _alarm(*_):
    raise Cap()


def search(args):
    ck, rec, tag = args
    import warnings
    warnings.filterwarnings("ignore")
    y = LD.search_job((rec, tuple(ck["spec"]), ck["seed"], BUDGET, CAP))
    return {"ckpt": ck["tag"], "run": tag, **y}


def run_searches(cks, part, tag, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    recs = records()
    done = set()
    if part.exists():
        done = {(r["ckpt"], r["id"], r["run"]) for r in map(json.loads, part.read_text().splitlines())}
    jobs = [(ck, rec, tag) for ck in cks for rec in recs.values() if (ck["tag"], rec["id"], tag) not in done]
    print(f"{len(jobs)} searches ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(part, "a") as fh:
        for n, f in enumerate(as_completed([ex.submit(search, j) for j in jobs])):
            fh.write(json.dumps(f.result(), default=float) + "\n")
            fh.flush()
            if n % 50 == 0:
                print(f"   {n} of {len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return time.time() - t0


def judge_job(args):
    rec, rung, s, sols = args
    import warnings
    warnings.filterwarnings("ignore")
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(3600)
    try:
        import rollout_check as RC
        RC.FULL = True
        rows = RC.check_job((rec, rung, s, int(rec["id"].rsplit("-", 1)[1]), sols, {"reference": True}))
        return [{"id": rec["id"], "key": r["tag"], "passes": bool(r.get("passes")), "unjudgeable": r.get("unjudgeable")}
                for r in rows if r.get("tag") not in (None, "reference")]
    except Cap:
        return [{"id": rec["id"], "key": k[0], "passes": False, "timed_out": True} for k in sols]
    finally:
        signal.alarm(0)


def judge(part, out, workers):
    """Every recordings-solved (checkpoint, run) solution of every system judged under option B; one check per system."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    rows = [json.loads(l) for l in part.read_text().splitlines()]
    recs = records()
    ps = {p["id"]: p for p in probe_set()}
    jobs = []
    for sid, rec in recs.items():
        sols = {}
        for r in rows:
            if r["id"] == sid and r.get("solved"):
                sols[(f"{r['ckpt']}|{r['run']}", 0)] = [e["solution"] for e in sorted(r["equations"], key=lambda e: int(e["eq"]))]
        if sols:
            jobs.append((rec, ps[sid]["rung"], ps[sid]["seed"], sols))
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        res = [x for part_ in ex.map(judge_job, jobs) for x in part_]
    out.write_text(json.dumps(res, default=float))
    return time.time() - t0


def step_cost(workers):
    """One checkpoint on the whole set, twice (a placebo: how often an identical rerun changes a verdict)."""
    DIR.mkdir(parents=True, exist_ok=True)
    ck = next(c for c in checkpoints() if (c["rung"], c["arm"], c["seed"]) == COST_CKPT)
    part = DIR / "cost_searches.jsonl"
    t1 = run_searches([ck], part, "a", workers)
    t2 = run_searches([ck], part, "b", workers)
    tj = judge(part, DIR / "cost_judged.json", workers)
    rows = [json.loads(l) for l in part.read_text().splitlines()]
    jd = {(x["id"], x["key"].split("|")[1]): x["passes"] for x in json.loads((DIR / "cost_judged.json").read_text())}
    secs = [r["seconds"] for r in rows]
    import numpy as np
    a = {r["id"]: jd.get((r["id"], "a"), False) for r in rows if r["run"] == "a"}
    b = {r["id"]: jd.get((r["id"], "b"), False) for r in rows if r["run"] == "b"}
    flips = sum(a[k] != b.get(k) for k in a)
    print(f"cost check ({ck['tag']}, {len(a)} systems): search wall {t1:.0f}s and {t2:.0f}s on {workers} workers; judging {tj:.0f}s; "
          f"seconds per search median {np.median(secs):.0f}, 90th {np.percentile(secs, 90):.0f}, max {max(secs):.0f}; "
          f"solved {sum(a.values())} and {sum(b.values())}; verdicts that differ between the two identical runs: {flips}")
    n = len(checkpoints()) * len(a)
    print(f"full run: {len(checkpoints())} checkpoints x {len(a)} systems = {n} searches; at the measured "
          f"{np.mean(secs):.0f} s per search on {workers} workers: about {n * np.mean(secs) / workers / 3600:.1f} hours, plus judging")


def step_run(workers):
    DIR.mkdir(parents=True, exist_ok=True)
    t = run_searches(checkpoints(), DIR / "searches.jsonl", "a", workers)
    print(f"searches done in {t:.0f}s")


def step_judge(workers):
    t = judge(DIR / "searches.jsonl", DIR / "judged.json", workers)
    print(f"judged in {t:.0f}s")


def step_report():
    import numpy as np
    from collections import Counter
    rows = [json.loads(l) for l in (DIR / "searches.jsonl").read_text().splitlines()]
    jd = {(x["id"], x["key"].split("|")[0]): x["passes"] for x in json.loads((DIR / "judged.json").read_text())}
    ps = {p["id"]: p for p in probe_set()}
    lvl = {r: i for i, r in enumerate(RUNGS)}
    res = {}
    for r in rows:
        ok = jd.get((r["id"], r["ckpt"]), False)
        tries = [e["first_exact"] for e in r["equations"]] if ok and r["status"] == "done" else None
        res[(r["ckpt"], r["id"])] = (ok, float(np.median(tries)) if tries else None, r)
    lines = ["| Checkpoint | Solved (of %d) | Median tries per solve | Misses: (a) never tried / not in vocabulary, (b) fit failed, (c) look-alike |"
             % len(ps), "|---|---|---|---|"]
    for ck in checkpoints():
        sol = [res[(ck["tag"], i)] for i in ps if (ck["tag"], i) in res]
        tri = [t for ok, t, _ in sol if ok and t is not None]
        mc = Counter()
        for ok, _, r in sol:
            if ok:
                continue
            m = LD.classify_misses([r], {r["id"]: records()[r["id"]]}, set())
            mc[m[0]["class"].split(":")[0] if m else "?"] += 1
        lines.append(f"| {ck['tag']} | {sum(ok for ok, _, _ in sol)} | {np.median(tri) if tri else float('nan'):.0f} | {dict(mc)} |")
    events = []
    for arm in ("blend", "net"):
        for s in LD.SEEDS:
            for sid, p in ps.items():
                own = f"{p['rung']}/{arm}-s{s}"
                if (own, sid) not in res or not res[(own, sid)][0]:
                    continue
                t0_ = res[(own, sid)][1]
                for later in RUNGS[lvl[p["rung"]] + 1:]:
                    k = (f"{later}/{arm}-s{s}", sid)
                    if k not in res:
                        continue
                    ok, t, _ = res[k]
                    if not ok:
                        events.append((arm, s, sid, p["rung"], later, "lost"))
                    elif t is not None and t0_ is not None and t > 2 * t0_ and t >= t0_ + 20:
                        events.append((arm, s, sid, p["rung"], later, f"tries {t0_:.0f} -> {t:.0f}"))
    lines.append("")
    lines.append(f"Forgetting events (solved after its own level, later lost or clearly more tries): {len(events)}")
    lines += [f"- {a}-s{s}: {sid} (level {own}) at {later}: {what}" for a, s, sid, own, later, what in events]
    (DIR / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    {"pick": step_pick, "cost": lambda: step_cost(workers), "run": lambda: step_run(workers),
     "judge": lambda: step_judge(workers), "report": step_report}[step]()


if __name__ == "__main__":
    main()
