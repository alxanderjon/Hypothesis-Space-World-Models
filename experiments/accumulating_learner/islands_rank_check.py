"""Islands, quick check with no search (owner, 6 Dec): for q43r's never-tried misses, how far down the network's list
were the true terms, compared with solved systems?

For every q43r lineage (blend, network, fresh, hindsight, matched; seeds 1-3), round 1: the prior the round's held-out
search used (the round's network after training; blend-like arms with the round's library, as a confidence blend).
Equations compared: (a) never-tried misses (the true structure in the vocabulary, never tried within 3,000 tries:
r1_misses.json) and (b) equations of held-out systems solved under option B in round 1 (up to 10 systems per lineage,
drawn with a fixed seed). For each true term: its rank among the legal additions at the empty start, and at "one short"
(the other true terms already in the structure). Ranks of true terms are a proxy (they do not decide solving); this
check only asks whether never-tried equations have their true terms much further down the list. Counts only.
Usage: islands_rank_check.py <workers>"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

RUNG = "q43r"
ARMS = ("blend", "net", "fresh", "hind", "match")
OUT = LD.OUT.parent / "islands" / "rank_check.json"


def spec_of(arm, s, rnd=1):
    d = LD.OUT / RUNG / f"{arm}-s{s}"
    net = str(d / f"learn{rnd}")
    if arm in LD.BLEND_LIKE:
        return ("confidence", net, {2: str(d / f"library_learn{rnd}_d2.npy"), 4: str(d / f"library_learn{rnd}_d4.npy")})
    return ("net", net)


def job(args):
    rec, spec, eqs, tag = args
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import muzero_checks as MZ
    ctx, fitter = MZ.system(rec)
    v = ctx["vocab"]
    prior = LD.make_prior(spec)
    rows = []
    for i, group in eqs:
        keys = rec["structure"][i]["keys"] if isinstance(rec["structure"][i], dict) else rec["structure"][i]
        true = sorted({v.index[k] for k in keys if k in v.index})
        eq = MZ.Eq(ctx, fitter, i)
        for t in true:
            others = tuple(u for u in true if u != t)
            for point, S in (("empty start", ()), ("one short", others)):
                nd = eq.node(S)
                legal = MZ.legal_adds(v.V, S)
                pr = prior(nd, eq.se.ctx)
                sc = np.log(np.maximum(np.where(legal, pr.p_swap_add, 0), 1e-300))
                rows.append({"tag": tag, "id": rec["id"], "eq": i, "group": group, "point": point,
                             "rank": MZ.rank(sc, legal, t), "V": int(v.V)})
    return rows


def main():
    import numpy as np
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers = int(sys.argv[1])
    jobs = []
    for s in LD.SEEDS:
        recs = {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{RUNG}-s{s}.json").read_text())["test"]}
        for arm in ARMS:
            d = LD.OUT / RUNG / f"{arm}-s{s}"
            per = defaultdict(list)
            for m in json.loads((d / "r1_misses.json").read_text()):
                for q in m.get("equations", []):
                    if q["class"].startswith("a: never"):
                        per[m["id"]].append((int(q["eq"]), "never tried"))
            passed = sorted({r["id"] for r in json.loads((d / "r1_rollout.json").read_text()) if r.get("passes")})
            rng = np.random.default_rng(LD.stable(RUNG, arm, s, "islands rank check"))
            for sid in [passed[int(j)] for j in rng.choice(len(passed), min(10, len(passed)), replace=False)] if passed else []:
                per[sid] += [(i, "solved") for i in range(len(recs[sid]["structure"]))]
            for sid, eqs in per.items():
                jobs.append((recs[sid], spec_of(arm, s), eqs, f"{arm}-s{s}"))
    print(f"{len(jobs)} systems", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        rows = [r for part in ex.map(job, jobs) for r in part]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows))
    V = int(np.median([r["V"] for r in rows]))
    print(f"vocabulary: median {V} terms per equation")
    print("| Group | Point | True terms | Median rank | 75th pct | Within top 10 | Within top 100 |")
    print("|---|---|---|---|---|---|---|")
    for group in ("never tried", "solved"):
        for point in ("empty start", "one short"):
            r = np.array([x["rank"] for x in rows if x["group"] == group and x["point"] == point])
            if len(r):
                print(f"| {group} | {point} | {len(r)} | {np.median(r):.0f} | {np.percentile(r, 75):.0f} | "
                      f"{100 * np.mean(r <= 10):.0f}% | {100 * np.mean(r <= 100):.0f}% |")
    # the worst-ranked true term per equation, one short
    print("\nworst-ranked true term per equation, one short (median; share with all true terms within the top 10 / 100):")
    for group in ("never tried", "solved"):
        w = defaultdict(int)
        for x in rows:
            if x["group"] == group and x["point"] == "one short":
                k = (x["tag"], x["id"], x["eq"])
                w[k] = max(w[k], x["rank"])
        a = np.array(list(w.values()))
        if len(a):
            print(f"   {group}: {len(a)} equations; median {np.median(a):.0f}; all within top 10: {100 * np.mean(a <= 10):.0f}%; "
                  f"within top 100: {100 * np.mean(a <= 100):.0f}%")
    by_arm = defaultdict(lambda: defaultdict(list))
    for x in rows:
        if x["point"] == "one short":
            by_arm[x["tag"].split("-")[0]][x["group"]].append(x["rank"])
    print("\nmedian one-short rank by arm (never tried / solved): " + "; ".join(
        f"{a} {np.median(g['never tried']) if g['never tried'] else float('nan'):.0f} / {np.median(g['solved']) if g['solved'] else float('nan'):.0f}"
        for a, g in by_arm.items()))


if __name__ == "__main__":
    main()
