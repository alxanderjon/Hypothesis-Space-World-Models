"""Design check for islands that favor different parts of the term list (owner, 19 Dec 2026), on TRAINING data only (the
q43r training equations the final networks still miss, as the islands' K was chosen; no held-out system is read). No
search: the network's guidance at the start of a search (the empty equation) ranks every term of the vocabulary. For
each equation: the rank of each true term in that ranking, the kind of piece of each true term, and how much of the
guidance the top terms hold. Prints counts only.
Usage: term_islands_design.py"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import islands as ISL                                            # noqa: E402
import ladder as LD                                              # noqa: E402
import search_islands as SI                                      # noqa: E402

NAMES = {1: "x", 2: "x*y", 3: "x^2", 4: "x^3", 5: "1/(K+x)", 6: "x/(K+x)", 7: "1/(K+x^2)", 8: "x/(K+x^2)", 9: "constant",
         10: "Hill x^2/(K+x^2)", None: "other (not a curriculum piece)"}
BANDS = ((1, 20), (21, 100), (101, 500), (501, 10 ** 9))


def band(r):
    return next(f"{a}-{b}" if b < 10 ** 9 else f">{a - 1}" for a, b in BANDS if a <= r <= b)


def lineage_job(args):
    """One lineage (arm, seed): the rank of every true term of its seed's q43r training equations at the empty equation."""
    arm, s, missed = args
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    import dream_g2 as DR
    import fitter_g1 as FG
    prior = LD.make_prior(ISL.spec_of(arm, s))
    train = json.loads((LD.OUT / "gen" / f"{ISL.RUNG}-s{s}.json").read_text())["train"]
    rows, mass = [], []
    for r in train:
        getattr(prior, "base", prior)._g0.clear()                # its cache is keyed by object id: one system at a time
        ctx = SI.system_context(np.array(r["bursts"]), seed=s)
        d = ctx["W"].shape[1]
        idx = ctx["vocab"].index
        for i in range(len(r["structure"])):
            keys = ISL.truth_of(r, i)
            if not all(k in idx for k in keys):
                continue
            se = SI.EquationSearchL1(i, ctx, 1, prior, FG.make_fitter(ctx, seed=s), np.random.default_rng([s, i]))
            p = np.asarray(prior(se.root, se.ctx).p_add, dtype=float)       # the guidance at the empty equation (no try)
            order = np.argsort(-p, kind="stable")
            rank = np.empty(len(p), dtype=np.int64)
            rank[order] = np.arange(1, len(p) + 1)
            rows.append({"missed": (r["id"], arm, s, i) in missed, "ranks": [int(rank[idx[k]]) for k in keys],
                         "kinds": [LD.piece_of(DR.role_key(k, i, d), d) for k in keys], "V": int(len(p))})
            mass.append((float(p[order[:20]].sum() / p.sum()), float(p[order[:100]].sum() / p.sum())))
    return rows, mass


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    missed = {(r["id"], arm, s, i) for r, arm, s, i in ISL.missed_training()}
    jobs = [(arm, s, missed) for s in LD.SEEDS for arm in ISL.ARMS]
    with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as ex:
        res = list(ex.map(lineage_job, jobs))
    rows = [x for r_, _ in res for x in r_]
    mass = [m for _, m_ in res for m in m_]
    for w in ("missed", "solved"):
        sel = [x for x in rows if x["missed"] == (w == "missed")]
        worst = Counter(band(max(x["ranks"])) for x in sel)
        every = Counter(band(t) for x in sel for t in x["ranks"])
        kinds = Counter(NAMES[k] for x in sel for k in x["kinds"])
        print(f"{w} training equations: {len(sel)}; the worst-ranked true term's rank: {dict(sorted(worst.items()))}")
        print(f"   every true term's rank: {dict(sorted(every.items()))}")
        print(f"   true terms by kind: {dict(kinds.most_common())}")
    print(f"share of the guidance for adding a term (empty equation) held by the top 20 terms: median "
          f"{np.median([m[0] for m in mass]):.2f}; top 100: {np.median([m[1] for m in mass]):.2f}; vocabulary size about "
          f"{int(np.median([x['V'] for x in rows]))}")


if __name__ == "__main__":
    main()
