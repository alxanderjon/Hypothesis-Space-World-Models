"""Re-judge exam test rounds whose check failed because the disk was full (9 December, about 15:00-16:22 UTC: the
compile cache for simulating systems was on the root disk, which other users and leftover compile files filled; every
check run then failed with "No space left on device" and counted each system as not solved). The same jobs as
ladder.Lineage.strict (rollout_check.check_job: option B, the retroactive rule for test3, the retry rule); the failed
rows and miss classes are kept as r<rnd>_rollout.disk_full.json and r<rnd>_misses.disk_full.json. The exam's report
reads the rollout files, so it uses the re-judged verdicts.
Usage: exam_rejudge.py <workers> <field>/<arm>-s<seed>/r<round> [...]"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["ROLLOUT_FULL"] = "0"                                 # test3: drawn before 23 November (retroactive rule)
os.environ.setdefault("G2H_RUN", "ladder")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder as LD                                              # noqa: E402

EXAM = LD.G2H / "exam"


def main():
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import rollout_check as RC
    workers, items = int(sys.argv[1]), sys.argv[2:]
    for it in items:
        field, lin, r = it.split("/")
        rnd, s = int(r[1:]), int(lin.rsplit("-s", 1)[1])
        d = EXAM / field / lin
        test = LD.C.records("test3", field)[:40]
        by = {x["id"]: x for x in test}
        t = json.loads((d / f"r{rnd}_test.json").read_text())
        jobs = []
        for y in t:
            if y["solved"]:
                sol = [None] * len(by[y["id"]]["structure"])
                for e in y["equations"]:
                    sol[int(e["eq"])] = e["solution"]
                jobs.append((by[y["id"]], f"exam-{field}", s, int(y["id"].rsplit("-", 1)[1]), {(lin, rnd): sol}))
        t0 = time.time()
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            rows = [x for part in ex.map(RC.check_job, jobs) for x in part]
        bad = sum(1 for x in rows if not x.get("recovered"))
        if bad:
            raise SystemExit(f"{it}: {bad} systems still not recovered ({Counter(str(x.get('error'))[:80] for x in rows if not x.get('recovered'))}); nothing overwritten")
        for name in (f"r{rnd}_rollout", f"r{rnd}_misses"):
            keep = d / f"{name}.disk_full.json"
            if not keep.exists():
                keep.write_text((d / f"{name}.json").read_text())
        (d / f"r{rnd}_rollout.json").write_text(json.dumps(rows, default=float))
        passed = {x["id"] for x in rows if x.get("passes")}
        misses = LD.classify_misses(t, by, passed)
        (d / f"r{rnd}_misses.json").write_text(json.dumps(misses, default=float))
        print(f"{it}: {len(jobs)} systems solved on the recordings re-judged in {time.time() - t0:.0f}s: {len(passed)} under the "
              f"definition; misses {dict(Counter(m['class'] for m in misses))}", flush=True)


if __name__ == "__main__":
    main()
