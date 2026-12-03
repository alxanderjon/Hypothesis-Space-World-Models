"""Re-judge the forgetting test's timed-out systems (3 Dec): forget_probe's judge step checks all of a system's solutions
in one call with a 1-hour cap; p8r-s3-test-8 had 39 distinct solutions from 83 checkpoints and hit the cap, so all 83
were counted as failures. Here each such system's distinct solutions are judged in chunks of CHUNK (each chunk builds
the same reference first, as every check does), the rows replace the timed-out ones in judged.json (the original kept
as judged.before_rejudge.json), and forget_probe's report is rerun. Usage: forget_rejudge.py <workers>"""

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import forget_probe as FP                                        # noqa: E402

CHUNK = 8


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers = int(sys.argv[1])
    J = json.loads((FP.DIR / "judged.json").read_text())
    bad = sorted({x["id"] for x in J if x.get("timed_out")})
    rows = [json.loads(l) for l in (FP.DIR / "searches.jsonl").read_text().splitlines()]
    recs = FP.records()
    ps = {p["id"]: p for p in FP.probe_set()}
    jobs = []
    for sid in bad:
        by_sol = {}
        for r in rows:
            if r["id"] == sid and r.get("solved"):
                sol = [e["solution"] for e in sorted(r["equations"], key=lambda e: int(e["eq"]))]
                by_sol.setdefault(tuple(tuple(sorted(s or [])) for s in sol), (sol, []))[1].append(f"{r['ckpt']}|{r['run']}")
        items = list(by_sol.values())
        for c in range(0, len(items), CHUNK):
            sols = {}
            for sol, keys in items[c:c + CHUNK]:
                for k in keys:
                    sols[(k, 0)] = sol
            jobs.append((recs[sid], ps[sid]["rung"], ps[sid]["seed"], sols))
    print(f"re-judging {len(bad)} system(s) in {len(jobs)} chunks", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        new = [x for part in ex.map(FP.judge_job, jobs) for x in part]
    still = sum(1 for x in new if x.get("timed_out"))
    shutil.copy(FP.DIR / "judged.json", FP.DIR / "judged.before_rejudge.json")
    keep = [x for x in J if x["id"] not in bad]
    (FP.DIR / "judged.json").write_text(json.dumps(keep + new, default=float))
    print(f"replaced {sum(1 for x in J if x['id'] in bad)} rows with {len(new)}; still timed out {still}; passes among them "
          f"{sum(x['passes'] for x in new)}", flush=True)
    FP.step_report()


if __name__ == "__main__":
    main()
