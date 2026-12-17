"""Why never-tried misses happen (owner, 17 Dec 2026), from saved results only; prints counts only.
A never-tried miss: an equation of a system that was not solved, whose true structure is in the vocabulary but was never
evaluated by the search (by any island). Each search on such an equation is sorted:
  (i)  it stopped on its own (fewer tries than its budget) at an answer that fits the recordings exactly (the system then
       failed the strict check);
  (ii) it used all its tries without finding any answer that fits exactly;
  other: it used all its tries but had found an exactly fitting answer late, or it stopped early without one.
For (i): the true equation has fewer, the same number of, or more terms than the answer.
Islands test: versions a, b, c (fair scores, 17 Dec), d; budgets 3,000 tries (d: 15,000). Exam: held-out test at 30 tasks
(round 2), 3,000 tries per equation, solved = passed the strict check in r2_rollout.json.
Usage: never_tried_kinds.py"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import islands_compare as IC                                     # noqa: E402


def kind(tries, budget, answer):
    stopped_early = tries < budget
    if stopped_early and answer:
        return "i"
    if not stopped_early and not answer:
        return "ii"
    return "other: all tries, late answer" if answer else "other: stopped early, no answer"


def size(truth_len, answer):
    return "fewer" if truth_len < len(answer) else "same" if truth_len == len(answer) else "more"


def islands_part():
    import islands as ISL
    import islands_fair as IF
    T = {(a, s, r["id"]): [list(ISL.truth_of(r, i)) for i in range(len(r["structure"]))] for a, s, r in ISL.held_out()}
    solved = {"a": {k: bool(r["passes"]) for k, r in IC.judged("a").items()},
              "b": IF.fair("b")[0], "c": IF.fair("c")[0],
              "d": {k: bool(r["passes"]) for k, r in IC.judged("d").items()}}
    budget = {"a": 3000, "b": 3000, "c": 3000, "d": 15000}
    print("== Islands test (b and c with the fair scores)")
    for v in "abcd":
        R = IC.results(v)
        per_search, per_eq, sizes = Counter(), Counter(), Counter()
        n_sys = set()
        for key, eqs in R.items():
            if key not in solved[v] or solved[v][key]:
                continue
            if v == "d" and key not in solved["d"]:
                continue
            for i, isl in eqs.items():
                if not isl or not isl[0]["in_vocab"] or any(x["true_tried"] for x in isl):
                    continue
                if v == "d" and not any(r["id"] == key[2] and r["arm"] == key[0] and r["seed"] == key[1] and r["eq"] == i
                                        for r in D_ROWS):
                    continue                                     # d: only the equations d searched itself
                n_sys.add(key)
                ks = [kind(x["tries"], budget[v], x["solution"]) for x in isl]
                for k_, x in zip(ks, isl):
                    per_search[k_] += 1
                    if k_ == "i":
                        sizes[size(len(T[key][i]), x["solution"])] += 1
                per_eq["all (i)" if all(k_ == "i" for k_ in ks) else "all (ii)" if all(k_ == "ii" for k_ in ks) else "mixed"] += 1
        print(f"{v}: never-tried misses: {len(n_sys)} systems, {sum(per_eq.values())} equations, {sum(per_search.values())} "
              f"searches; searches by kind: {dict(sorted(per_search.items()))}; equations (all islands alike or mixed): "
              f"{dict(sorted(per_eq.items()))}; kind (i), the true equation has: {dict(sorted(sizes.items()))} terms "
              f"than the answer")


def exam_part():
    import exam as X
    EXAM = IC.D.parent / "exam"
    print("== Exam, held-out test at 30 tasks (round 2)")
    tot, tot_sizes = Counter(), Counter()
    for f in X.FIELDS:
        recs = {r["id"]: r for r in X.LD.C.records("test3", f)}
        for a in X.ARMS:
            arm, arm_sizes, n_sys, n_eq = Counter(), Counter(), 0, 0
            for s in X.SEEDS:
                d = EXAM / f / f"{a}-s{s}"
                t = json.loads((d / "r2_test.json").read_text())
                rows = json.loads((d / "r2_rollout.json").read_text())
                passed = {r["id"] for r in rows if r.get("passes") and r.get("tag") != "reference"}
                budget = {y["id"]: y["budget"] for y in t}
                for y in t:
                    if y["id"] in passed:
                        continue
                    hit = False
                    for e in y["equations"]:
                        tr = e.get("truth") or {}
                        if not tr.get("in_vocab") or tr.get("tried"):
                            continue
                        hit = True
                        n_eq += 1
                        k_ = kind(e["structures"], budget[y["id"]], e["solution"] if e["first_exact"] is not None else None)
                        arm[k_] += 1
                        if k_ == "i":
                            st = recs[y["id"]]["structure"][int(e["eq"])]
                            arm_sizes[size(len(st["keys"] if isinstance(st, dict) else st), e["solution"])] += 1
                    n_sys += hit
            tot.update(arm)
            tot_sizes.update(arm_sizes)
            print(f"{f} {a} (3 seeds): never-tried misses: {n_sys} systems, {n_eq} equations; by kind: "
                  f"{dict(sorted(arm.items()))}; kind (i), the true equation has: {dict(sorted(arm_sizes.items()))} terms "
                  f"than the answer")
    print(f"all exam lineages: by kind {dict(sorted(tot.items()))}; kind (i): {dict(sorted(tot_sizes.items()))}")


D_ROWS = [json.loads(l) for l in (IC.D / "d.jsonl").read_text().splitlines()] if (IC.D / "d.jsonl").exists() else []

if __name__ == "__main__":
    islands_part()
    print()
    exam_part()
