"""The final exam's report, by the pass rule written in the research log before the run (6 December, "Proposal: the
final exam (step g)"; approved 8 December):
  - exam passed in a field: a learner arm (blend or network alone) solves, under the definition of solved (option B), at
    least 80% of the field's judgeable test systems (32 of 40) at 30 tasks in at least 2 of 3 seeds;
  - transfer (an accumulation claim): at 30 tasks, a learner arm solves more test systems than the fresh network and
    more than the made-up control in at least 2 of 3 seeds, and fewer in none; secondary, reported either way: equations
    solved (on the recordings: a proxy), a paired sign test over test equations solved by only one of the two arms,
    seeds pooled (p at most 0.05; 0.01-0.05 confirmed by a rerun); the same at 10 tasks; training systems solved by the
    first search, before any training on the field;
  - against step 2 (reported, not ruled): systems and equations solved at 10 and 30 tasks within 300 tries and within
    3,000, against step 2's re-judged baseline (step2_rejudge.py);
  - reported: whole systems and equations solved; 3-term and 4-term equations separately; misses by type; tries per
    solve; clock hits per arm.
All 80 test3 systems are judgeable (their references pass: step2_rejudge.py, 6 December; the retry rule can only make
more references pass). Counts only."""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LEARNERS = ("blend", "net")


def sign_p(a, b):
    """Two-sided sign test: a and b discordant counts."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def load(EXAM, field, arm, s):
    d = EXAM / field / f"{arm}-s{s}"
    out = {}
    for rnd in (1, 2):
        tp, rp = d / f"r{rnd}_test.json", d / f"r{rnd}_rollout.json"
        if not tp.exists():
            continue
        t = json.loads(tp.read_text())
        rows = json.loads(rp.read_text()) if rp.exists() else []
        passed = {r["id"] for r in rows if r.get("passes")}
        out[rnd] = {"test": t, "passed": passed, "wake": json.loads((d / f"r{rnd}_wake.json").read_text()) if (d / f"r{rnd}_wake.json").exists() else [],
                    "misses": json.loads((d / f"r{rnd}_misses.json").read_text()) if (d / f"r{rnd}_misses.json").exists() else []}
    return out


def main(EXAM):
    import exam as X
    recs = {f: {r["id"]: r for r in X.LD.C.records("test3", f)} for f in X.FIELDS}
    R = {(f, a, s): load(EXAM, f, a, s) for f in X.FIELDS for a in X.ARMS for s in X.SEEDS}
    print("== The final exam: held-out systems solved under the definition (option B), of 40 per field")
    print("| Field | Arm | Seed | 10 tasks | 30 tasks | within 300 tries (10 / 30) | on the recordings (10 / 30) |")
    print("|---|---|---|---|---|---|---|")
    n_sol = {}
    for (f, a, s), r in sorted(R.items()):
        cells, c300, crec = [], [], []
        for rnd in (1, 2):
            if rnd not in r:
                cells.append("-"); c300.append("-"); crec.append("-")
                continue
            t, P = r[rnd]["test"], r[rnd]["passed"]
            n_sol[(f, a, s, rnd)] = len(P)
            cells.append(str(len(P)))
            c300.append(str(sum(1 for y in t if y["id"] in P and all((e["first_exact"] or 10 ** 9) <= 300 for e in y["equations"]))))
            crec.append(str(sum(y["solved"] for y in t)))
        print(f"| {f} | {X.ARM_NAMES[a]} | {s} | {cells[0]} | {cells[1]} | {c300[0]} / {c300[1]} | {crec[0]} / {crec[1]} |")
    print("\n== Pass rule")
    for f in X.FIELDS:
        passed_arms = [a for a in LEARNERS if sum(n_sol.get((f, a, s, 2), 0) >= 32 for s in X.SEEDS) >= 2]
        print(f"{f}: exam {'PASSED by ' + ', '.join(X.ARM_NAMES[a] for a in passed_arms) if passed_arms else 'NOT passed'} "
              f"(32 of 40 at 30 tasks in at least 2 of 3 seeds)")
        for a in LEARNERS:
            for rnd, tasks in ((2, 30), (1, 10)):
                verdict = []
                for other in ("fresh", "ctrl"):
                    more = sum(n_sol.get((f, a, s, rnd), -1) > n_sol.get((f, other, s, rnd), 10 ** 9) for s in X.SEEDS)
                    fewer = sum(n_sol.get((f, a, s, rnd), 10 ** 9) < n_sol.get((f, other, s, rnd), -1) for s in X.SEEDS)
                    verdict.append((other, more, fewer))
                ok = all(m >= 2 and fw == 0 for _, m, fw in verdict)
                eq = []
                for other in ("fresh", "ctrl"):
                    only_a = only_o = 0
                    for s in X.SEEDS:
                        if rnd not in R[(f, a, s)] or rnd not in R[(f, other, s)]:
                            continue
                        ya = {y["id"]: y for y in R[(f, a, s)][rnd]["test"]}
                        yo = {y["id"]: y for y in R[(f, other, s)][rnd]["test"]}
                        for sid in ya:
                            for ea, eo in zip(ya[sid].get("equations", []), yo.get(sid, {}).get("equations", [])):
                                sa, so = ea["first_exact"] is not None, eo["first_exact"] is not None
                                only_a += sa and not so
                                only_o += so and not sa
                    eq.append(f"vs {X.ARM_NAMES[other]}: equations solved by only one {only_a} / {only_o}, sign test p = {sign_p(only_a, only_o):.3g}")
                print(f"   {X.ARM_NAMES[a]} at {tasks} tasks: " + "; ".join(f"more systems than {X.ARM_NAMES[o]} in {m} of 3 seeds, fewer in {fw}"
                                                                        for o, m, fw in verdict)
                      + f" -> {'TRANSFER' if ok else 'no transfer'}" + (" (the rule's test)" if tasks == 30 else " (secondary)"))
                print("      " + "; ".join(eq))
    print("\n== Equations solved on the recordings (a proxy), 3-term / 4-term, at 10 / 30 tasks")
    for (f, a, s), r in sorted(R.items()):
        parts = []
        for rnd in (1, 2):
            if rnd not in r:
                continue
            c = Counter()
            for y in r[rnd]["test"]:
                st = recs[f][y["id"]]["structure"]
                for e in y.get("equations", []):
                    n = len(st[int(e["eq"])]["keys"] if isinstance(st[int(e["eq"])], dict) else st[int(e["eq"])])
                    c[(n, "all")] += 1
                    c[(n, "ok")] += e["first_exact"] is not None
            parts.append(f"{c[(3, 'ok')]}/{c[(3, 'all')]} , {c[(4, 'ok')]}/{c[(4, 'all')]}")
        print(f"   {f} {X.ARM_NAMES[a]} s{s}: " + " | ".join(parts))
    print("\n== Misses by type at 30 tasks; tries per solve; clock hits; first-search training systems solved")
    for (f, a, s), r in sorted(R.items()):
        if 2 not in r:
            continue
        mc = Counter(m["class"] for m in r[2]["misses"])
        tries = [e["first_exact"] for y in r[2]["test"] if y["id"] in r[2]["passed"] for e in y["equations"]]
        hits = sum(bool(e.get("time_capped")) for rnd in r for y in r[rnd]["test"] + r[rnd]["wake"] for e in y.get("equations", []))
        first = sum(y["solved"] for y in r[1]["wake"]) if 1 in r else None
        tr = sorted(tries)
        print(f"   {f} {X.ARM_NAMES[a]} s{s}: misses {dict(mc)}; tries per solved equation median {tr[len(tr) // 2] if tr else '-'}; "
              f"clock hits {hits}; first search solved {first} of {len(r[1]['wake']) if 1 in r else '-'} training systems")


if __name__ == "__main__":
    import exam as X
    main(X.EXAM)
