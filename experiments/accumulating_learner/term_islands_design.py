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


def main():
    import dream_g2 as DR
    missed = {(r["id"], arm, s, i) for r, arm, s, i in ISL.missed_training()}
    priors, ctxs = {}, {}
    out = {"missed": Counter(), "solved": Counter()}
    term_band = {"missed": Counter(), "solved": Counter()}
    kinds = {"missed": Counter(), "solved": Counter()}
    mass = {"top 20": [], "top 100": []}
    for s in LD.SEEDS:
        train = json.loads((LD.OUT / "gen" / f"{ISL.RUNG}-s{s}.json").read_text())["train"]
        for arm in ISL.ARMS:
            spec = ISL.spec_of(arm, s)
            prior = priors.setdefault((arm, s), LD.make_prior(spec))
            for r in train:
                ctx = ctxs.setdefault((r["id"], s), SI.system_context(np.array(r["bursts"]), seed=s))
                d = ctx["W"].shape[1]
                for i in range(len(r["structure"])):
                    keys = ISL.truth_of(r, i)
                    idx = ctx["vocab"].index
                    if not all(k in idx for k in keys):
                        continue
                    import fitter_g1 as FG
                    se = SI.EquationSearchL1(i, ctx, 1, prior, FG.make_fitter(ctx, seed=s), np.random.default_rng([s, i]))
                    P = prior(se.root, se.ctx)                       # the guidance at the empty equation (no try made)
                    p = np.asarray(P.p_add, dtype=float)
                    order = np.argsort(-p, kind="stable")
                    rank = np.empty(len(p), dtype=np.int64)
                    rank[order] = np.arange(1, len(p) + 1)
                    tr = [int(rank[idx[k]]) for k in keys]
                    which = "missed" if (r["id"], arm, s, i) in missed else "solved"
                    out[which][band(max(tr))] += 1
                    for t, k in zip(tr, keys):
                        term_band[which][band(t)] += 1
                        kinds[which][NAMES[LD.piece_of(DR.role_key(k, i, d), d)]] += 1
                    tot = p.sum()
                    mass["top 20"].append(p[order[:20]].sum() / tot)
                    mass["top 100"].append(p[order[:100]].sum() / tot)
    for w in ("missed", "solved"):
        n = sum(out[w].values())
        print(f"{w} training equations: {n}; the worst-ranked true term's rank: {dict(sorted(out[w].items()))}")
        print(f"   every true term's rank: {dict(sorted(term_band[w].items()))}")
        print(f"   true terms by kind: {dict(kinds[w].most_common())}")
    print(f"share of the guidance (adding a term, empty equation) held by the top 20 terms: median "
          f"{np.median(mass['top 20']):.2f}; top 100: {np.median(mass['top 100']):.2f}; vocabulary size about "
          f"{int(np.median([len(c['vocab'].keys) for c in ctxs.values()]))}")


if __name__ == "__main__":
    main()
