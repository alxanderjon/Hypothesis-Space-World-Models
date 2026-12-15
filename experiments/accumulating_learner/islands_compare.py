"""Compare two islands-test versions under the 8 Dec pass rule. Prints counts only (held-out data hygiene).
Usage: islands_compare.py <base version> <new version>   (e.g. a b, or b c)
Reads g2h/islands/<v>.jsonl and <v>_judged.jsonl. Version b's answers include a's island 0 (as islands.results does)."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

D = Path("/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner").resolve() / "g2h" / "islands"
ARMS = ("blend", "match", "net")
SEEDS = (1, 2, 3)


def rows(v):
    p = D / f"{v}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def results(v):
    out = defaultdict(lambda: defaultdict(list))
    for vv in (("a", "b") if v == "b" else (v,)):
        for r in rows(vv):
            out[(r["arm"], r["seed"], r["id"])][r["eq"]] += [dict(x, clock=r["clock"], in_vocab=r["in_vocab"]) for x in r["islands"]]
    if v == "d":
        a = results("a")
        for key, eqs in out.items():
            for i, isl in a[key].items():
                eqs.setdefault(i, isl)
    return out


def judged(v):
    p = D / f"{v}_judged.jsonl"
    return {(r["arm"], r["seed"], r["id"]): r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def sign_p(n_plus, n_minus):
    n, k = n_plus + n_minus, min(n_plus, n_minus)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def never_tried(v, J):
    out = 0
    eqs_n = 0
    for key, eqs in results(v).items():
        if J.get(key, {}).get("passes"):
            continue
        miss = [i for i, isl in eqs.items() if isl and isl[0]["in_vocab"] and not any(x["true_tried"] for x in isl)]
        if miss:
            out += 1
            eqs_n += len(miss)
    return out, eqs_n


def cost(v):
    """CPU hours (all islands) and clock hours (islands in parallel: per equation the slowest island), summed."""
    R = results(v)
    cpu = sum(x["cpu"] for eqs in R.values() for isl in eqs.values() for x in isl)
    clock = sum(max(x["clock"] for x in isl) for eqs in R.values() for isl in eqs.values() if isl)
    capped = sum(bool(x.get("capped")) for eqs in R.values() for isl in eqs.values() for x in isl)
    n_isl = sum(len(isl) for eqs in R.values() for isl in eqs.values())
    return cpu / 3600, clock / 3600, capped, n_isl


def main():
    va, vb = sys.argv[1], sys.argv[2]
    A, B = judged(va), judged(vb)
    print(f"judged systems: {va} {len(A)}, {vb} {len(B)}; unjudgeable flagged: {va} "
          f"{sum(bool(r.get('unjudgeable')) for r in A.values())}, {vb} {sum(bool(r.get('unjudgeable')) for r in B.values())}")
    more = fewer = 0
    lines = []
    for arm in ARMS:
        for s in SEEDS:
            na = sum(r["passes"] for k, r in A.items() if k[:2] == (arm, s))
            nb = sum(r["passes"] for k, r in B.items() if k[:2] == (arm, s))
            more += nb > na
            fewer += nb < na
            lines.append(f"{arm}-s{s}: {va} {na}, {vb} {nb}")
    print("; ".join(lines))
    sa = sum(r["passes"] for r in A.values())
    sb = sum(r["passes"] for r in B.values())
    only_b = sum(1 for k, r in B.items() if r["passes"] and not A.get(k, {}).get("passes"))
    only_a = sum(1 for k, r in A.items() if r["passes"] and not B.get(k, {}).get("passes"))
    print(f"solved: {va} {sa} of {len(A)}, {vb} {sb} of {len(B)}; solved only by {vb}: {only_b}; only by {va}: {only_a}; "
          f"lineages {vb} more: {more}, fewer: {fewer}, same: {9 - more - fewer}; sign test p = {sign_p(only_b, only_a):.3g}")
    miss_a = len(A) - sa
    print(f"{va} misses {miss_a}; 10% of them = {0.1 * miss_a:.1f}; net gain {sb - sa}")
    for v, J in ((va, A), (vb, B)):
        nt, ne = never_tried(v, J)
        cpu, clock, capped, n_isl = cost(v)
        print(f"{v}: never-tried misses left {nt} systems ({ne} equations); CPU {cpu:.0f} h, clock {clock:.0f} h "
              f"(sum over equations of the slowest island); island searches {n_isl}, stopped by the time limit {capped}")


if __name__ == "__main__":
    main()
