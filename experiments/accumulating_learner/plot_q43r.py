"""Trajectory plots of q43r (owner, 1 Dec: plots after q43r in the same format, covering all five arms).

The re-climb's pages (plot_reclimb.py: true system, found law refitted, true equation refitted on the same recordings,
gap on a log scale with the rollout pass threshold), for held-out cases of q43r drawn at random with a fixed seed per
arm (no hand-picking): 2 judged solved (last round), 1 look-alike, 1 miss, distinct systems, for each of the five arms
(blend, network, fresh, hindsight, matched). The summary page adds q43r to the re-climb's first-search figure.
Usage: plot_q43r.py <workers> <out.pdf>"""

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import plot_reclimb as PR                                        # noqa: E402

LD = PR.LD
RUNG = "q43r"
ARMS5 = {"blend": "blend", "net": "network", "fresh": "fresh", "hind": "hindsight", "match": "matched"}


def pick_per_arm():
    PR.ARMS = ARMS5
    P = PR.pools(RUNG)
    chosen = []
    for arm in ARMS5:
        rng = np.random.default_rng(LD.stable(RUNG, arm, "trajectory plots"))
        for kind, n in (("solved", 2), ("look-alike", 1), ("miss", 1)):
            cand = [p for p in P if p[0] == kind and p[1] == arm]
            rng.shuffle(cand)
            seen = {c[4] for c in chosen}
            got = 0
            for p in cand:
                if p[4] in seen:
                    continue
                seen.add(p[4])
                chosen.append(p)
                got += 1
                if got == n:
                    break
    return chosen


def main():
    import matplotlib
    matplotlib.use("Agg")
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from matplotlib.backends.backend_pdf import PdfPages
    workers, out = int(sys.argv[1]), Path(sys.argv[2])
    jobs = [(RUNG, p) for p in pick_per_arm()]
    print(f"{len(jobs)} cases: " + ", ".join(f"{ARMS5[a]} {sum(1 for j in jobs if j[1][1] == a)}" for a in ARMS5), flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        cases = list(ex.map(PR.case_job, jobs))
    PR.ARMS = ARMS5
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        PR.contents_page(pdf, cases)
        PR.ARMS = {"blend": "blend", "net": "network", "fresh": "fresh"}
        PR.RUNGS = PR.RUNGS + [RUNG]
        PR.summary_page(pdf)
        PR.ARMS = ARMS5
        for c in cases:
            PR.page(pdf, c)
    print(f"wrote {out} ({out.stat().st_size / 2 ** 20:.1f} MB, {len(cases) + 2} pages or more)")


if __name__ == "__main__":
    main()
