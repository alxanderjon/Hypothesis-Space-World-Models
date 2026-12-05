"""Hindsight's verdict on q43r (owner's pass rule, 1 Dec; written in the log before launch). Reads the lineage records
only; prints counts.

Primary (a): on q43r's held-out systems, hindsight solves (option B) more than matched in at least 2 of 3 seeds and
fewer in none; judged on round 1 (both arms always run it, from the same first search). Primary (b): from the
forgetting test after q43r (forget_after.py q43r report). Secondary: held-out equations of systems solved under option
B by both arms in round 1, seeds pooled: median tries per solve, and a one-sided sign test of hindsight against matched
(p <= 0.05; 0.01-0.05 confirmed by a rerun). Helps: both primaries hold; hurts: the mirror image; else no measurable
effect. Usage: q43r_verdict.py"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

RUNG = "q43r"


def round1(arm, s):
    """Round 1's held-out searches, each marked solved_strict from the round's option-B check (r1_rollout.json); read
    from the round's own files, so the verdict is available before the lineage finishes its later rounds."""
    d = LD.OUT / RUNG / f"{arm}-s{s}"
    t = json.loads((d / "r1_test.json").read_text())
    passed = {r["id"] for r in json.loads((d / "r1_rollout.json").read_text()) if r.get("passes")}
    for y in t:
        y["solved_strict"] = y["id"] in passed
    return {"test": t}


def main():
    import numpy as np
    from scipy.stats import binomtest
    a = {}
    for s in LD.SEEDS:
        h, m = round1("hind", s), round1("match", s)
        a[s] = (sum(bool(y.get("solved_strict")) for y in h["test"]), sum(bool(y.get("solved_strict")) for y in m["test"]),
                len(h["test"]))
    more = sum(h > m for h, m, _ in a.values())
    fewer = sum(h < m for h, m, _ in a.values())
    print("Primary (a), round 1, held-out systems solved under option B (hindsight, matched, of n):",
          {s: v for s, v in a.items()})
    print(f"   hindsight more in {more} seed(s), fewer in {fewer}: "
          f"{'HOLDS' if more >= 2 and fewer == 0 else 'does not hold'}; mirror (matched more in >= 2, fewer in none): "
          f"{'holds' if fewer >= 2 and more == 0 else 'does not hold'}")
    th, tm = [], []
    for s in LD.SEEDS:
        h = {y["id"]: y for y in round1("hind", s)["test"] if y.get("solved_strict")}
        m = {y["id"]: y for y in round1("match", s)["test"] if y.get("solved_strict")}
        for sid in sorted(set(h) & set(m)):
            eh = {int(e["eq"]): e["first_exact"] for e in h[sid]["equations"]}
            em = {int(e["eq"]): e["first_exact"] for e in m[sid]["equations"]}
            for k in sorted(set(eh) & set(em)):
                if eh[k] is not None and em[k] is not None:
                    th.append(eh[k])
                    tm.append(em[k])
    th, tm = np.array(th), np.array(tm)
    if len(th):
        fewer_t, more_t = int((th < tm).sum()), int((th > tm).sum())
        p = binomtest(fewer_t, fewer_t + more_t, alternative="greater").pvalue if fewer_t + more_t else float("nan")
        print(f"Secondary: {len(th)} equations of systems solved by both in round 1 (seeds pooled); median tries "
              f"hindsight {np.median(th):.0f}, matched {np.median(tm):.0f}; hindsight fewer on {fewer_t}, more on "
              f"{more_t}, ties {len(th) - fewer_t - more_t}; one-sided sign test p = {p:.3g}")
    else:
        print("Secondary: no equations solved by both in round 1")
    print("Primary (b): see forget_q43r/report.md (forget_after.py <workers> q43r report)")


if __name__ == "__main__":
    main()
