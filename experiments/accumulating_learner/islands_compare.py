"""Compare two islands-test versions under the 8 Dec pass rule. Prints counts only (held-out data hygiene).
Usage: islands_compare.py <base version> <new version>   (e.g. a b, or b c)
       islands_compare.py final   (tries per solve for each judged version; (d)'s sample against the islands)
Reads g2h/islands/<v>.jsonl and <v>_judged.jsonl. Version b's answers include a's island 0 (as islands.results does)."""
import itertools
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
    pcpu = sum(max(x["cpu"] for x in isl) for eqs in R.values() for isl in eqs.values() if isl)
    print(f"   {v}: islands side by side, each on its own core: the slowest island's CPU per equation, summed: "
          f"{pcpu / 3600:.0f} h (less sensitive to the machine's load than the clock)")
    return cpu / 3600, clock / 3600, capped, n_isl


def combos(eqs, d, max_combos=32):
    """The judged combinations in islands.combos' order (each passing row's 'round' indexes this list)."""
    cands = []
    for i in range(d):
        a = sorted({tuple(x["solution"]) for x in eqs.get(i, []) if x["solution"]}, key=lambda k: (len(k), k))
        if not a:
            return []
        cands.append([list(k) for k in a])
    out = sorted(itertools.product(*cands), key=lambda c: sum(len(k) for k in c))
    return [list(c) for c in out[:max_combos]]


def solve_tries(v):
    """For each system v solves: per equation of its simplest passing combination, the try at which the first island
    answering with that structure found it, and the number of islands searching that equation."""
    R, J = results(v), judged(v)
    out = {}
    for key, r in J.items():
        if not r.get("passes") or not r.get("passing"):
            continue
        eqs = R[key]
        cs = combos(eqs, len(eqs))
        combo = cs[min(int(j) for j in r["passing"])]
        per = []
        for i, s in enumerate(combo):
            t = [dict((tuple(k), n) for k, n in x["exact"]).get(tuple(s)) for x in eqs[i]
                 if x["solution"] and tuple(x["solution"]) == tuple(s)]
            t = [n for n in t if n is not None]
            per.append((min(t) if t else None, len(eqs[i])))
        out[key] = per
    return out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2)


def final():
    """Rule 2 (c against b), rule 3 (d's sample), and rule 4's reported measures, counts only."""
    T = {v: solve_tries(v) for v in "abcd" if judged(v)}
    for v, tv in T.items():
        one = [t for per in tv.values() for t, k in per if t is not None]
        allk = [t * k for per in tv.values() for t, k in per if t is not None]
        print(f"tries per solved equation, {v}: median {median(one)} in the island that found it, {median(allk)} in all "
              f"its islands together ({len(one)} equations of {len(tv)} solved systems)")
    full = {v: tv for v, tv in T.items() if v != "d"}                 # (d) runs on its sample only
    common = set.intersection(*(set(tv) for tv in full.values())) if full else set()
    for v, tv in full.items():
        one = [t for key in common for t, k in tv[key] if t is not None]
        allk = [t * k for key in common for t, k in tv[key] if t is not None]
        print(f"   on the {len(common)} systems versions {', '.join(full)} all solve, {v}: median {median(one)} (one island), "
              f"{median(allk)} (all islands)")
    if judged("d"):
        Dj = judged("d")
        first = [(r["arm"], r["seed"], r["id"]) for r in map(json.loads, (D / "d_judged.jsonl").read_text().splitlines())][:10]
        for name, keys in (("first sample of", first), ("whole sample of", sorted(Dj))):
            line = []
            for v in "abcd":
                J = judged(v)
                line.append(f"{v} {sum(bool(J.get(k, {}).get('passes')) for k in keys)}")
            both = {v: sum(bool(judged(v).get(k, {}).get("passes")) and bool(Dj[k]["passes"]) for k in keys) for v in "bc"}
            print(f"(d)'s {name} {len(keys)} systems, solved: " + ", ".join(line)
                  + f"; solved by both b and d {both['b']}, by both c and d {both['c']}")
        deqs = {(r["arm"], r["seed"], r["id"], r["eq"]) for r in rows("d")}
        for v in "abcd":
            R = results(v)
            cpu = sum(x["cpu"] for (a_, s_, id_, i) in deqs for x in R[(a_, s_, id_)][i])
            tried = sum(any(x["true_tried"] for x in R[(a_, s_, id_)][i]) for (a_, s_, id_, i) in deqs)
            print(f"   {v} on (d)'s {len(deqs)} re-searched equations: CPU {cpu / 3600:.1f} h; true structure evaluated "
                  f"in {tried}")


def main():
    if sys.argv[1] == "final":
        return final()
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
