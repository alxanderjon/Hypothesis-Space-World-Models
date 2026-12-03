"""Summaries of the finished forgetting test (3 Dec 2026; reads forget_probe's files, changes nothing).

Part 1: solved per checkpoint split into systems from levels up to the checkpoint's and from later levels; how often a
system flips between consecutive levels (solved -> unsolved against unsolved -> solved, a reference for search
variation); each lineage at q41r against the system's own level. Part 2: distinct (lineage, system) pairs behind the
forgetting events; the pairs lost at q41r; tries at later levels against the own level by distance in levels (sign
tests). Usage: forget_summary.py"""
import json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import forget_probe as FP

def part1():
    rows = [json.loads(l) for l in (FP.DIR / "searches.jsonl").read_text().splitlines()]
    jd = {(x["id"], x["key"].split("|")[0]): x["passes"] for x in json.loads((FP.DIR / "judged.json").read_text())}
    ps = {p["id"]: p for p in FP.probe_set()}
    R = FP.RUNGS; lvl = {r: i for i, r in enumerate(R)}
    res = {}
    for r in rows:
        ok = jd.get((r["id"], r["ckpt"]), False)
        tries = [e["first_exact"] for e in r["equations"]] if ok and r["status"] == "done" else None
        res[(r["ckpt"], r["id"])] = (ok, float(np.median(tries)) if tries else None)
    print("searches", len(rows), "judged rows", len(jd), "systems", len(ps))
    # matrix of solved counts
    lin = [f"{a}-s{s}" for a in ("blend", "net") for s in (1, 2, 3)]
    print("\nSolved of 28 (all systems) | of systems from levels up to this one | of later levels' systems")
    print("level | " + " | ".join(lin))
    for rung in R:
        cells = []
        for l in lin:
            tag = f"{rung}/{l}"
            allok = sum(res[(tag, i)][0] for i in ps)
            seen = [i for i in ps if lvl[ps[i]["rung"]] <= lvl[rung]]
            fut = [i for i in ps if lvl[ps[i]["rung"]] > lvl[rung]]
            cells.append(f"{allok} ({sum(res[(tag, i)][0] for i in seen)}/{len(seen)}; {sum(res[(tag, i)][0] for i in fut)}/{len(fut)})")
        print(rung, "|", " | ".join(cells))
    # persistence of losses; reverse flips as a noise reference
    lost_pairs = defaultdict(list); gained = 0; lost_steps = 0; steps = 0
    persist = Counter()
    for a in ("blend", "net"):
        for s in (1, 2, 3):
            for sid, p in ps.items():
                seq = [res[(f"{r}/{a}-s{s}", sid)][0] for r in R[lvl[p["rung"]]:]]
                for x, y in zip(seq, seq[1:]):
                    steps += 1
                    if x and not y: lost_steps += 1
                    if (not x) and y: gained += 1
                if seq[0]:
                    later = seq[1:]
                    nl = sum(1 for x in later if not x)
                    if nl:
                        last_ok = later[-1]
                        persist["lost at the last level too" if not last_ok else "lost somewhere, solved again at q41r"] += 1
                        # pattern: lost from first loss onwards?
                        first = later.index(False)
                        if all(not x for x in later[first:]):
                            persist["lost for good from first loss"] += 1
                    else:
                        persist["never lost"] += 1
                else:
                    persist["not solved at own level"] += 1
    print("\nconsecutive-level transitions from own level on:", steps, "solved->unsolved", lost_steps, "unsolved->solved", gained)
    print(dict(persist))
    # final checkpoint vs own level, per lineage
    print("\nAt q41r vs at own level (systems of levels before q41r):")
    for l in lin:
        a, s = l.split("-s")
        own_ok = fin_ok = both = only_own = only_fin = 0
        for sid, p in ps.items():
            if p["rung"] == "q41r": continue
            o = res[(f"{p['rung']}/{l}", sid)][0]; f = res[(f"q41r/{l}", sid)][0]
            own_ok += o; fin_ok += f; both += o and f; only_own += o and not f; only_fin += f and not o
        print(f"{l}: solved at own level {own_ok}/26, at q41r {fin_ok}/26; lost {only_own}, gained {only_fin}")
    # tries trend: for systems solved at own level and at q41r, median tries own vs final
    print("\nmedian tries per solve, same systems solved at own level and at q41r (per lineage):")
    from scipy.stats import binomtest
    up = down = 0
    for l in lin:
        o_t, f_t = [], []
        for sid, p in ps.items():
            if p["rung"] == "q41r": continue
            o = res[(f"{p['rung']}/{l}", sid)]; f = res[(f"q41r/{l}", sid)]
            if o[0] and f[0] and o[1] is not None and f[1] is not None:
                o_t.append(o[1]); f_t.append(f[1])
                up += f[1] > o[1]; down += f[1] < o[1]
        print(f"{l}: n={len(o_t)} own {np.median(o_t):.0f} q41r {np.median(f_t):.0f}")
    print(f"pooled: more tries at q41r {up}, fewer {down}; two-sided sign test p={binomtest(up, up+down).pvalue:.3f}")
    # events per system
    ev = Counter()
    for line in (FP.DIR / "report.md").read_text().splitlines():
        if line.startswith("- "):
            sid = line.split(": ")[1].split(" (")[0]
            kind = "lost" if line.endswith("lost") else "tries"
            ev[(sid, kind)] += 1
    by_sys = defaultdict(Counter)
    for (sid, k), n in ev.items(): by_sys[sid][k] += n
    print("\nevents by system:", sorted(((sid, dict(c)) for sid, c in by_sys.items()), key=lambda x: -sum(x[1].values())))
    print("kinds:", Counter(k for (sid, k), n in ev.items() for _ in range(n)))

def part2():
    rows = [json.loads(l) for l in (FP.DIR / "searches.jsonl").read_text().splitlines()]
    jd = {(x["id"], x["key"].split("|")[0]): x["passes"] for x in json.loads((FP.DIR / "judged.json").read_text())}
    ps = {p["id"]: p for p in FP.probe_set()}
    R = FP.RUNGS; lvl = {r: i for i, r in enumerate(R)}
    res = {}
    for r in rows:
        ok = jd.get((r["id"], r["ckpt"]), False)
        tries = [e["first_exact"] for e in r["equations"]] if ok and r["status"] == "done" else None
        res[(r["ckpt"], r["id"])] = (ok, float(np.median(tries)) if tries else None)
    pairs = defaultdict(set)
    for line in (FP.DIR / "report.md").read_text().splitlines():
        if line.startswith("- "):
            lin = line[2:].split(":")[0]; sid = line.split(": ")[1].split(" (")[0]
            pairs["lost" if line.endswith("lost") else "tries"].add((lin, sid))
    allp = pairs["lost"] | pairs["tries"]
    print("distinct (lineage, system) pairs with any event:", len(allp), "| with a loss:", len(pairs["lost"]), "| with only more tries:", len(pairs["tries"] - pairs["lost"]))
    print("pairs solved at own level:", sum(res[(f"{ps[i]['rung']}/{a}-s{s}", i)][0] for a in ("blend","net") for s in (1,2,3) for i in ps if ps[i]["rung"] != "q41r"), "of", 6*26)
    print("\nlost-for-good and lost-at-q41r pairs (sequence from own level: 1 solved, 0 not):")
    for a in ("blend", "net"):
        for s in (1, 2, 3):
            for sid, p in ps.items():
                seq = [int(res[(f"{r}/{a}-s{s}", sid)][0]) for r in R[lvl[p["rung"]]:]]
                if seq[0] and len(seq) > 1 and not seq[-1]:
                    print(f"  {a}-s{s} {sid}: {''.join(map(str, seq))}")
    # tries drift: own level vs next level vs q41r, by distance in levels
    print("\ntries ratio later/own by distance (pooled over lineages; systems solved at both):")
    for d in (1, 2, 4, 8, 13):
        up = dn = 0; ratios = []
        for a in ("blend", "net"):
            for s in (1, 2, 3):
                for sid, p in ps.items():
                    i = lvl[p["rung"]]
                    if i + d >= len(R): continue
                    o = res[(f"{p['rung']}/{a}-s{s}", sid)]; f = res[(f"{R[i+d]}/{a}-s{s}", sid)]
                    if o[0] and f[0] and o[1] and f[1]:
                        ratios.append(f[1] / o[1]); up += f[1] > o[1]; dn += f[1] < o[1]
        if ratios:
            print(f"  {d} level(s) later: n={len(ratios)} median ratio {np.median(ratios):.2f}; more {up}, fewer {dn}; p={binomtest(up, up+dn).pvalue:.3g}")
    # noise reference: tries change between two consecutive checkpoints for systems of LATER levels (not yet trained on) is not available as repeat; use same-level blend vs net at own level
    up = dn = 0
    for s in (1, 2, 3):
        for sid, p in ps.items():
            o = res[(f"{p['rung']}/blend-s{s}", sid)]; n = res[(f"{p['rung']}/net-s{s}", sid)]
            if o[0] and n[0] and o[1] and n[1]:
                up += n[1] > o[1]; dn += n[1] < o[1]
    print(f"\nown level, network vs blend tries: network more {up}, fewer {dn}")

if __name__ == "__main__":
    part1()
    part2()
