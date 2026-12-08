"""Resume exam lineages that stopped because their own practice problems were nearly all unusable (owner, 8 December
2026: "I'll go with your recommendation and practice on what it has solved").

Why they stopped: a lineage's practice problems are built only from the pieces it has solved. A fresh network that
solved 2 of its 40 first equations, with 4-5 distinct terms, builds 4-variable systems with 3-4 terms per equation from
those few terms; nearly all blow up (3 and 13 of 1,000 usable). The ladder's check for a broken practice batch (fewer
than 2 examples per problem drawn: meant to catch a broken worker pool, where every lineage's batch fails at once)
stopped them. The owner's rule from now on: such a lineage trains on what it has: its replay plus the practice problems
that were usable; the check still stops a batch with no usable problem at all (a broken pool).

This runs the named lineages in their own process (the running exam's workers reload exam.py and ladder.py, so neither
is changed): ladder.dream_map is replaced here by the same function with that rule; everything else is exam.py as it
is (cached searches are reused; the practice problems are drawn again with the same seeds, so the same ones are usable).
Usage: exam_resume.py <workers> <field>/<arm>-s<seed> [...]"""

import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exam as X                                                 # noqa: E402  (sets ROLLOUT_FULL=0, the pseudo-rungs, the log)

LD, XC = X.LD, X.XC


def dream_map_low_yield_ok(jobs, what):
    """ladder.dream_map, except that a low yield is used as it is (owner, 8 Dec), and logged; no usable problem at all
    still stops the lineage (a broken pool)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    out = []
    for c in range(0, len(jobs), LD.DREAM_CHUNK):
        with LD._DREAM_SEM:
            with ProcessPoolExecutor(LD.DREAM_WORKERS, mp_context=get_context("spawn")) as ex:
                out += list(ex.map(LD.rung_dream_job, jobs[c:c + LD.DREAM_CHUNK]))
    n_ex, ok = sum(len(x) for x in out), sum(bool(x) for x in out)
    if jobs and n_ex == 0:
        raise RuntimeError(f"{what}: no example from {len(jobs)} practice problems: broken batch")
    if jobs and n_ex < LD.MIN_EXAMPLES_PER_DREAM * len(jobs):
        X.log(f"{what}: low yield, {ok} of {len(jobs)} practice problems usable ({n_ex} examples): the lineage's own pieces "
              f"make few usable systems; it trains on what it has (owner, 8 Dec)")
    return [e for x in out for e in x], ok


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers, names = int(sys.argv[1]), sys.argv[2:]
    LD.dream_map = dream_map_low_yield_ok
    gpus = XC.FreeGPUs(say=X.log)
    X.log(f"exam_resume: resuming {', '.join(names)} in their own process (owner, 8 Dec: practice on what it has solved); "
          f"workers {workers}")
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        lins = []
        for n in names:
            field, rest = n.split("/")
            arm, s = rest.rsplit("-s", 1)
            lins.append(X.ExamLineage(arm, int(s), field, pool, gpus))
        threads = [threading.Thread(target=x.run_exam, name=f"{x.field}-{x.name}") for x in lins]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    X.log(f"exam_resume: {', '.join(names)} finished")


if __name__ == "__main__":
    main()
