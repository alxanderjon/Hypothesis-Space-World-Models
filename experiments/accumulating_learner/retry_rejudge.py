"""The checker's retry rule (owner, 8 December), applied to the verdicts it could change.

Before the rule, 23 judged found solutions (17 held-out systems; rungs a2r, cr, p10r, q23r, q31r, q33gr, q43r) were
counted wrong because the check's refit of an equation missed the recordings, and 29 held-out systems were called
unjudgeable (and replaced at vetting) because their reference (the true structure refitted from the recordings) missed
them. Each is re-judged here exactly as it was judged then (rollout_check.check_job, the same job: the system, its seed,
the one solution with its lineage and round, or the reference alone), now with the retry rule: a fit that does not
reproduce its own recordings is refitted up to 5 more times, each with a new order of the terms and new random starting
guesses, and the best kept. p10r-s1-test-10 is judged first. Old and new verdicts side by side; the held-out count and
mastery recounted for every lineage-round touched. Results in g2h/retry_rejudge/rows.jsonl. Counts and ids only.
Usage: retry_rejudge.py <workers> <first|run|report>"""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

OUT = LD.G2H / "retry_rejudge"
FIRST = "p10r-s1-test-10"


def items():
    """[(kind, rung, lineage, round, id, job, old)]: the found solutions whose check refit missed the recordings, then the
    references that made a system unjudgeable for the same reason."""
    out = []
    for p in sorted(LD.OUT.glob("*/*-s*/r*_rollout.json")):
        rung, lin, rnd = p.parent.parent.name, p.parent.name, int(p.name.split("_")[0][1:])
        for r in json.loads(p.read_text()):
            if r.get("tag") in (None, "reference") or not r.get("recovered") or r.get("unjudgeable") or r.get("recordings_exact"):
                continue
            s = int(lin.rsplit("-s", 1)[1])
            test = {x["id"]: x for x in json.loads((LD.OUT / "gen" / f"{rung}-s{s}.json").read_text())["test"]}
            t = {y["id"]: y for y in json.loads((p.parent / f"r{rnd}_test.json").read_text())}
            y, rec = t[r["id"]], test[r["id"]]
            assert y["solved"] and r["tag"] == lin and r["round"] == rnd
            sol = [None] * len(rec["structure"])
            for e in y["equations"]:
                sol[int(e["eq"])] = e["solution"]
            job = (rec, rung, s, int(r["id"].rsplit("-", 1)[1]), {(lin, rnd): sol})
            out.append(("solution", rung, lin, rnd, r["id"], job, r))
    for vp in sorted(LD.OUT.glob("*/vet.json")):
        rung = vp.parent.name
        vet = json.loads(vp.read_text())
        removed = {x["id"]: x for x in vet["removed"]}
        for i, v in vet["verdicts"].items():
            if v["unjudgeable"] and any("recordings" in w for w in (v["why"] or [])):
                s = int(i.split("-s", 1)[1].split("-", 1)[0])
                job = (removed[i], rung, s, int(i.rsplit("-", 1)[1]), {}, {"reference": True})
                out.append(("reference", rung, None, None, i, job, v))
    return out


def judge(it):
    import rollout_check as RC
    kind, rung, lin, rnd, sid, job, old = it
    t0 = time.process_time()
    rows = RC.check_job(job)
    cpu = time.process_time() - t0
    keep = [x for x in rows if (x.get("tag") == "reference") == (kind == "reference")]
    return [dict(x, kind=kind, rung=rung, lineage=lin, rnd=rnd, cpu=cpu) for x in keep]


def run(todo, workers, path):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(r["kind"], r["id"], r.get("lineage"), r.get("rnd")) for r in map(json.loads, path.read_text().splitlines())} \
        if path.exists() else set()
    todo = [it for it in todo if (it[0], it[4], it[2], it[3]) not in done]
    print(f"{len(todo)} to judge ({len(done)} done) on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(path, "a") as fh:
        for n, f in enumerate(as_completed([ex.submit(judge, it) for it in todo])):
            for row in f.result():
                fh.write(json.dumps(row, default=float) + "\n")
            fh.flush()
            print(f"   {n + 1} of {len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    return time.time() - t0


def fmt(v):
    return "-" if v is None else f"{v:.1e}"


def report(path):
    import math
    from collections import defaultdict
    its = items()
    new = {}
    for r in map(json.loads, path.read_text().splitlines()):
        new[(r["kind"], r["id"], r.get("lineage"), r.get("rnd"))] = r
    print("Found solutions (old = the stored check before the retry rule; new = the same job with it):")
    print("| Rung | Lineage | Round | System | Old: recordings / verdict | Refits per equation | New: recordings | "
          "One step (bar) | 2,000 states (bar) | Rollout (bar) | New verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    flips = defaultdict(int)
    for kind, rung, lin, rnd, sid, job, old in its:
        if kind != "solution":
            continue
        r = new.get((kind, sid, lin, rnd))
        if r is None:
            print(f"| {rung} | {lin} | {rnd} | {sid} | missed / fail | (not yet judged) |")
            continue
        assert r["recordings_exact_first_fit"] == bool(old["recordings_exact"]), (sid, "first fit differs from the stored one")
        flips[(rung, lin, rnd)] += int(bool(r["passes"])) - int(bool(old["passes"]))
        print(f"| {rung} | {lin} | {rnd} | {sid} | {'matched' if old['recordings_exact'] else 'missed'} / "
              f"{'PASS' if old['passes'] else 'fail'} | {r['refits']} | {'matched' if r['recordings_exact'] else 'missed'} | "
              f"{fmt(r['one_step_max'])} ({fmt(r['bar_one_step'])}) | {fmt(r.get('one_step_dense_max'))} "
              f"({fmt(r['bar_one_step_dense'])}) | {fmt(r['rollout_max'])} ({fmt(r['bar_rollout'])}) | "
              f"{'PASS' if r['passes'] else 'fail'} |")
    print("\nReferences (old = the vetting verdict; new = the same job with the retry rule):")
    print("| Rung | System | Old verdict | Refits per equation | New: recordings | New verdict (reasons) |")
    print("|---|---|---|---|---|---|")
    n_ref = n_judge = 0
    for kind, rung, lin, rnd, sid, job, old in its:
        if kind != "reference":
            continue
        r = new.get((kind, sid, None, None))
        if r is None:
            print(f"| {rung} | {sid} | unjudgeable | (not yet judged) |")
            continue
        n_ref += 1
        n_judge += not r["unjudgeable"]
        print(f"| {rung} | {sid} | unjudgeable ({'; '.join(old['why'])}) | {r['refits']} | "
              f"{'matched' if r['recordings_exact'] else 'missed'} | "
              f"{'judgeable' if not r['unjudgeable'] else 'unjudgeable (' + '; '.join(r['unjudgeable_why']) + ')'} |")
    print(f"\nreferences now judgeable: {n_judge} of {n_ref}")
    print("\nLineage-rounds touched (held-out systems solved under the definition, old -> new; mastery at "
          "80% of the judgeable held-out systems):")
    for (rung, lin, rnd), dv in sorted(flips.items()):
        rows = json.loads((LD.OUT / rung / lin / f"r{rnd}_rollout.json").read_text())
        old_n = len({x["id"] for x in rows if x.get("passes")})
        m = LD.mastery_of(rung)
        rec = json.loads((LD.OUT / rung / f"{lin}.json").read_text())
        print(f"   {rung} {lin} round {rnd}: {old_n} -> {old_n + dv} of {LD.n_test_of(rung)} (mastery at {m}); lineage "
              f"{'mastered in ' + str(rec['rounds_to_mastery']) + ' rounds' if rec['mastered'] else 'not mastered'} before; "
              f"{'now reaches mastery in this round' if old_n < m <= old_n + dv else 'mastery unchanged by this round'}")
    cpu = [r["cpu"] for r in new.values()]
    if cpu:
        print(f"\nCPU per job: median {sorted(cpu)[len(cpu) // 2]:.0f} s, max {max(cpu):.0f} s; {len(cpu)} jobs")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    its = items()
    print(f"{sum(1 for x in its if x[0] == 'solution')} found solutions, {sum(1 for x in its if x[0] == 'reference')} references")
    path = OUT / "rows.jsonl"
    if step == "first":
        t = run([x for x in its if x[4] == FIRST], workers, path)
        print(f"{FIRST} in {t:.0f}s")
        report(path)
    elif step == "run":
        first = [x for x in its if x[4] == FIRST]
        t = run(first + [x for x in its if x[4] != FIRST], workers, path)
        print(f"done in {t:.0f}s")
        report(path)
    elif step == "report":
        report(path)


if __name__ == "__main__":
    main()
