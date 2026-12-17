"""Fair re-scoring of the islands test (owner, 17 Dec 2026), from saved results only: one answer per system, chosen from
the data alone, for versions b and c; versions a and d keep their single answer. Prints counts only.

The rule (research log, 17 Dec, written before this was run): candidates are the combinations of the islands' answers
(one answer per equation); choose (1) the fewest terms in total, (2) ties: the most islands giving its answers (summed over
the equations), (3) ties: found first (earliest try any island found each answer, summed), (4) the order the islands test
already used. Solved if the chosen candidate passed the strict check in the saved judging; a chosen candidate outside the
judged ones (at most 32) is reported and not counted.
Usage: islands_fair.py"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import islands_compare as IC                                     # noqa: E402  (saved-results readers; no search code)

ARMS, SEEDS = IC.ARMS, IC.SEEDS


def full_order(eqs, d):
    """Every candidate in the islands test's order (islands.combos without the cut at 32)."""
    cands = []
    for i in range(d):
        a = sorted({tuple(x["solution"]) for x in eqs.get(i, []) if x["solution"]}, key=lambda k: (len(k), k))
        if not a:
            return []
        cands.append(a)
    return sorted(itertools.product(*cands), key=lambda c: sum(len(k) for k in c))


def choose(eqs, d):
    """(chosen candidate's position in the islands test's order, number of candidates, tie-break level used)."""
    order = full_order(eqs, d)
    if not order:
        return None, 0, None
    votes = [{} for _ in range(d)]
    first = [{} for _ in range(d)]
    for i in range(d):
        for x in eqs[i]:
            if x["solution"]:
                k = tuple(x["solution"])
                votes[i][k] = votes[i].get(k, 0) + 1
            for keys, t in x["exact"]:
                k = tuple(keys)
                first[i][k] = min(first[i].get(k, 10 ** 9), int(t))
    keys = []
    for pos, c in enumerate(order):
        terms = sum(len(k) for k in c)
        v = sum(votes[i][k] for i, k in enumerate(c))
        f = sum(first[i].get(k, 10 ** 9) for i, k in enumerate(c))
        keys.append(((terms, -v, f, pos), pos))
    keys.sort()
    best = keys[0][0]
    level = 1
    tied = [k for k, _ in keys if k[0] == best[0]]
    if len(tied) > 1:
        level = 2
        tied = [k for k in tied if k[1] == best[1]]
        if len(tied) > 1:
            level = 3
            tied = [k for k in tied if k[2] == best[2]]
            if len(tied) > 1:
                level = 4
    return keys[0][1], len(order), level


def fair(v):
    """{(arm, seed, id): solved} under the fair rule, and a summary."""
    R, J = IC.results(v), IC.judged(v)
    out, s = {}, {"systems": 0, "several": 0, "none": 0, "not_judged": 0, "levels": {1: 0, 2: 0, 3: 0, 4: 0},
                  "old_solved": 0, "fair_solved": 0, "lost": 0, "gained": 0, "check_mismatch": 0}
    for key, r in J.items():
        eqs = R[key]
        d = len(eqs)
        s["systems"] += 1
        pos, n, level = choose(eqs, d)
        judged_n = len(IC.combos(eqs, d))
        if judged_n != r.get("combos", judged_n) and r.get("combos", 0) != 0:
            s["check_mismatch"] += 1                             # the saved judging used another order (must be 0)
        if n == 0:
            s["none"] += 1
            out[key] = False
        else:
            s["several"] += n > 1
            if level:
                s["levels"][level] += 1
            if pos >= judged_n:
                s["not_judged"] += 1
                out[key] = False
            else:
                out[key] = pos in [int(j) for j in r.get("passing", [])]
        s["old_solved"] += bool(r["passes"])
        s["fair_solved"] += out[key]
        s["lost"] += bool(r["passes"]) and not out[key]
        s["gained"] += out[key] and not r["passes"]
    return out, s


def per_lineage(S):
    return {(a, s): sum(v for k, v in S.items() if k[:2] == (a, s)) for a in ARMS for s in SEEDS}


def compare(name, base, new, bn, nn):
    lb, ln = per_lineage(base), per_lineage(new)
    more = sum(ln[k] > lb[k] for k in lb)
    fewer = sum(ln[k] < lb[k] for k in lb)
    only_n = sum(1 for k in new if new[k] and not base.get(k))
    only_b = sum(1 for k in base if base[k] and not new.get(k))
    print(f"{name}: {nn} {sum(new.values())} of {len(new)}, {bn} {sum(base.values())} of {len(base)}; lineages {nn} more "
          f"{more}, fewer {fewer}, same {9 - more - fewer}; solved only by {nn} {only_n}, only by {bn} {only_b}; "
          f"sign test p = {IC.sign_p(only_n, only_b):.3g}")
    print("   per lineage (" + bn + " -> " + nn + "): " + "; ".join(f"{a}-s{s} {lb[(a, s)]} -> {ln[(a, s)]}"
                                                                  for a in ARMS for s in SEEDS))
    return more, fewer, only_n, only_b


def main():
    A = {k: bool(r["passes"]) for k, r in IC.judged("a").items()}
    D = {k: bool(r["passes"]) for k, r in IC.judged("d").items()}
    fb, sb = fair("b")
    fc, sc = fair("c")
    for v, s in (("b", sb), ("c", sc)):
        print(f"version {v}: {s['systems']} systems; more than one candidate {s['several']}; no candidate {s['none']}; "
              f"tie-break levels used (1 = fewest terms decided) {s['levels']}; chosen candidate not judged "
              f"{s['not_judged']}; order mismatches {s['check_mismatch']}")
        print(f"   solved: using the truth (any of up to 32 passing) {s['old_solved']}; fair (one answer, chosen from the "
              f"data) {s['fair_solved']}; lost {s['lost']}, gained {s['gained']}")
    print()
    m, f, on, ob = compare("Rule 1 (b against a), fair", A, fb, "a", "b")
    miss_a = len(A) - sum(A.values())
    gain = sum(fb.values()) - sum(A.values())
    print(f"   rule 1 needs b more in >= 6 of 9 lineages and a gain >= 10% of a's {miss_a} misses ({0.1 * miss_a:.1f}): "
          f"more in {m}, gain {gain} -> {'PASSES' if m >= 6 and gain >= 0.1 * miss_a else 'FAILS'}")
    m, f, on, ob = compare("Rule 2 (c against b), fair", fb, fc, "b", "c")
    p = IC.sign_p(on, ob)
    print(f"   rule 2 needs c more in >= 6, fewer in <= 1, p <= 0.05: "
          f"{'PASSES' if m >= 6 and f <= 1 and p <= 0.05 else 'FAILS'}; hurts (the same the other way): "
          f"{'YES' if f >= 6 and m <= 1 and p <= 0.05 else 'no'}")
    m, f, on, ob = compare("   c against a, fair", A, fc, "a", "c")
    print()
    first10 = [(r["arm"], r["seed"], r["id"]) for r in map(json.loads, (IC.D / "d_judged.jsonl").read_text().splitlines())][:10]
    for name, keys in (("first 10", first10), ("all 40", sorted(D))):
        nb, nc, nd = (sum(S[k] for k in keys) for S in (fb, fc, D))
        best = max(nb, nc)
        print(f"Rule 3 on d's {name} systems, fair: b {nb}, c {nc}, d {nd}; islands (the better of b and c) {best} -> "
              f"{'islands solve more: PASSES' if best > nd else 'd solves as many: FAILS' if best == nd else 'd solves more: FAILS'}")
        for v, S in (("b", fb), ("c", fc)):
            print(f"   {v} against d: solved only by {v} {sum(S[k] and not D[k] for k in keys)}, only by d "
                  f"{sum(D[k] and not S[k] for k in keys)}")
    print()
    for v, S in (("a", A), ("b", fb), ("c", fc)):
        J = {k: {"passes": x} for k, x in S.items()}
        nt, ne = IC.never_tried(v, J)
        print(f"never-tried misses left, fair scores, {v}: {nt} systems ({ne} equations)")


if __name__ == "__main__":
    main()
