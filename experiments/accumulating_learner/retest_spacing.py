"""Chance variation of a test3 score (owner, 19 Dec 2026: choose the continued exam's test spacing from data; measure how
much a test score varies by chance by re-testing a few 30-task networks on test3 with a different random stream).
Each listed exam lineage's network at 30 tasks (its saved state) searches the 40 test3 systems exactly as the exam's test
did (3,000 tries, thorough cap 600, the exam's time limit), with one change: the search's random stream (seed + 100
instead of the lineage's seed). One answer per system, judged as in the exam (option B, test3's retroactive rule, the
lineage's seed for the checker). The difference from the exam's own score at 30 tasks is chance variation.
Outputs: g2h/exam/retest/<field>-<arm>-s<seed>_test.json, _rollout.json. Prints counts only.
Usage: retest_spacing.py <workers> <run|report>"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["ROLLOUT_FULL"] = "0"                                 # test3: drawn before 23 November (retroactive rule)
os.environ.setdefault("G2H_RUN", "ladder")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder as LD                                              # noqa: E402

EXAM = LD.G2H / "exam"
OUT = EXAM / "retest"
LINEAGES = [("reactions_L1", "blend", 3), ("reactions_L1", "net", 1), ("flows_L1", "blend", 2), ("flows_L1", "net", 2)]
SHIFT = 100                                                      # the re-test's random stream: seed + 100


def spec_of(field, arm, s):
    st = json.loads((EXAM / field / f"{arm}-s{s}.state.json").read_text())
    if st["net"] is None:
        raise SystemExit(f"{field} {arm}-s{s}: no network at 30 tasks")
    if arm in ("blend", "ctrl"):                                 # as exam.ExamLineage.spec
        return ("confidence", st["net"], {int(k): v for k, v in st["tables"].items()})
    return ("net", st["net"])


def original(field, arm, s):
    rows = json.loads((EXAM / field / f"{arm}-s{s}" / "r2_rollout.json").read_text())
    return len({r["id"] for r in rows if r.get("passes") and r.get("tag") != "reference"})


def run(workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import rollout_check as RC
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        todo = []
        for field, arm, s in LINEAGES:
            p = OUT / f"{field}-{arm}-s{s}_test.json"
            if p.exists():
                continue
            test = LD.C.records("test3", field)[:40]
            spec = spec_of(field, arm, s)
            todo.append((p, field, arm, s, test, [ex.submit(LD.search_job, (r, spec, s + SHIFT, 3000, 600)) for r in test]))
        for p, field, arm, s, test, fs in todo:
            res = [f.result() for f in fs]
            p.write_text(json.dumps(res, default=float))
            capped = sum(bool(e.get("time_capped")) for y in res for e in y.get("equations", []))
            print(f"re-test search {field} {arm}-s{s}: {sum(y['solved'] for y in res)} of 40 with an exact answer for every "
                  f"equation; equations stopped by the time limit {capped}; status {sorted({y['status'] for y in res})} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        jobs = []
        for field, arm, s in LINEAGES:
            by = {r["id"]: r for r in LD.C.records("test3", field)[:40]}
            for y in json.loads((OUT / f"{field}-{arm}-s{s}_test.json").read_text()):
                if y["solved"]:
                    sol = [None] * len(by[y["id"]]["structure"])
                    for e in y["equations"]:
                        sol[int(e["eq"])] = e["solution"]
                    jobs.append((field, arm, s, (by[y["id"]], f"exam-{field}", s, int(y["id"].rsplit("-", 1)[1]),
                                                 {(f"{arm}-s{s}", "retest"): sol})))
        rows = list(ex.map(RC.check_job, [a for *_, a in jobs]))
    for field, arm, s in LINEAGES:
        part = [x for (f_, a_, s_, _), rs in zip(jobs, rows) if (f_, a_, s_) == (field, arm, s) for x in rs]
        (OUT / f"{field}-{arm}-s{s}_rollout.json").write_text(json.dumps(part, default=float))
    print(f"re-test judged in {time.time() - t0:.0f}s", flush=True)


def report():
    diffs = []
    for field, arm, s in LINEAGES:
        rows = json.loads((OUT / f"{field}-{arm}-s{s}_rollout.json").read_text())
        new = len({r["id"] for r in rows if r.get("passes") and r.get("tag") != "reference"})
        old = original(field, arm, s)
        diffs.append(new - old)
        print(f"{field} {arm}-s{s}: the exam's test at 30 tasks {old} of 40; re-test with another random stream {new}; "
              f"difference {new - old:+d}")
    sd_diff = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    print(f"chance variation: standard deviation of the difference between two tests of the same network "
          f"{sd_diff:.2f} systems (from {len(diffs)} networks); of one test {sd_diff / math.sqrt(2):.2f}")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    run(workers) if step == "run" else report()


if __name__ == "__main__":
    main()
