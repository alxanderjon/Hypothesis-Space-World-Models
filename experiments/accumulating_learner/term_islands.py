"""Islands that favour different terms (owner, 19 Dec 2026: approved design; pass rule logged 19 December before any
run). For each equation of q43r's 270 held-out system-lineage pairs (the final q43r networks: blend, matched, network
alone; 3 seeds): 5 islands, each with the lineage's guidance and its own random streams. Island j favours the j-th slice
of the network's ranking of terms at the empty equation (ranks 1-20, 21-40, 41-60, 61-80, 81-100): at every step the
slice's terms together get at least half of the probability of adding a term, in the network's own proportions; every
other term shares the rest in the network's proportions; the add part of swaps likewise. Nothing is banned.
Everything else as the islands test: 3,000 tries per island (thorough cap 600), the search retry, 18,000 CPU-s per island.
One answer per system, chosen from the data with the fair rule (islands_fair.choose: fewest terms in total; ties: the
most islands; then found first; then the islands test's order), judged once under the definition. Compared, without
rerunning them, with version a (one search; 206 of 270) and version d (one search of 15,000 tries; 14 of its 40).
Outputs: g2h/islands/e.jsonl (searches), e_judged.jsonl. Prints counts only.
Usage: term_islands.py <workers> <run|judge|report|quick>"""
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import islands as ISL                                            # noqa: E402  (the islands test's pieces, unchanged)
import ladder as LD                                              # noqa: E402

V_NAME = "e"
SLICES = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]      # ranks 1-20, 21-40, 41-60, 61-80, 81-100
SHARE = 0.5                                                       # the slice's least share of the chance to be added


def reweight(p, mask, share):
    """p with the masked entries' total raised to at least `share` of the whole, both parts in their own proportions."""
    import numpy as np
    p = np.asarray(p, dtype=float)
    tot = p.sum()
    fav = p[mask].sum()
    rest = tot - fav
    if tot <= 0 or fav <= 0 or rest <= 0 or fav >= share * tot:
        return p                                                 # nothing to favour, or already at least the share
    out = p.copy()
    out[mask] *= share * tot / fav
    out[~mask] *= (1.0 - share) * tot / rest
    return out


class FavorPrior:
    """The lineage's guidance with one slice of terms favoured (owner, 19 Dec): favour, don't ban."""

    def __init__(self, base, favored, share=SHARE):
        self.base, self.favored, self.share, self.mask = base, list(favored), share, None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, node, ctx):
        import numpy as np
        P = self.base(node, ctx)
        V = len(P.p_add)
        if self.mask is None or len(self.mask) != V:
            self.mask = np.zeros(V, dtype=bool)
            self.mask[self.favored] = True
        P.p_add = reweight(P.p_add, self.mask, self.share)
        P.p_swap_add = reweight(P.p_swap_add, self.mask, self.share)
        return P


def term_job(args):
    """One equation, island j favouring slice j: the islands test's island (its own random streams), with FavorPrior."""
    rec, spec, seed, i, j, budget, cap = args
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import fitter_g1 as FG
    import search_islands as SI
    t0 = time.time()
    ctx = SI.system_context(np.array(rec["bursts"]), seed=seed)
    base = LD.make_prior(spec)
    probe = SI.EquationSearchL1(i, ctx, 1, base, FG.make_fitter(ctx, seed=[seed, i, 3000 + j]), np.random.default_rng([seed, i, 3000 + j]))
    p0 = np.asarray(base(probe.root, probe.ctx).p_add, dtype=float)     # the ranking at the empty equation (no try)
    order = np.argsort(-p0, kind="stable")
    lo, hi = SLICES[j]
    favored = [int(k) for k in order[lo:hi]]
    root_share = float(p0[favored].sum() / p0.sum()) if p0.sum() > 0 else 0.0
    prior = FavorPrior(base, favored)
    isl = ISL.Island(SI, FG, np, i, ctx, prior, j, seed, budget, cap)
    clock = 0.0
    while not isl.done:
        clock += isl.advance(budget)
    keys = rec["structure"][i]["keys"] if isinstance(rec["structure"][i], dict) else rec["structure"][i]
    idx = ctx["vocab"].index
    true_state = tuple(sorted(idx[k] for k in keys)) if all(k in idx for k in keys) else None
    fav = set(favored)
    with_slice = sum(1 for S in isl.tried if any(k in fav for k in S))
    return {"id": rec["id"], "eq": i, "j": j,
            "islands": [{"j": j, "solution": list(isl.solution()) if isl.solution() else None,
                         "exact": [[list(k), int(v[0])] for k, v in isl.exact.items()], "tries": int(isl.used), "cpu": isl.cpu,
                         "wall": isl.wall, "capped": isl.capped, "restarts": [],
                         "true_tried": true_state is not None and true_state in isl.tried}],
            "in_vocab": true_state is not None, "clock": clock, "seconds": time.time() - t0,
            "slice": [lo + 1, hi], "slice_share_at_start": root_share,
            "tried_with_slice_term": with_slice, "tried": len(isl.tried),
            "true_in_slice": [int(k) in fav for k in (true_state or ())]}


def jobs():
    J = []
    for arm, s, r in ISL.held_out():
        for i in range(len(r["structure"])):
            for j in range(len(SLICES)):
                J.append((r, ISL.spec_of(arm, s), s, i, j, ISL.BUDGET, ISL.CAP, {"arm": arm, "seed": s}))
    return J


def run(workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    path = ISL.DIR / f"{V_NAME}.jsonl"
    done = set()
    if path.exists():
        done = {(r["arm"], r["seed"], r["id"], r["eq"], r["j"]) for r in map(json.loads, path.read_text().splitlines())}
    todo = [a for a in jobs() if (a[7]["arm"], a[7]["seed"], a[0]["id"], a[3], a[4]) not in done]
    print(f"term islands: {len(todo)} island searches ({len(done)} done) on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(path, "a") as fh:
        futs = {ex.submit(term_job, a[:7]): a for a in todo}
        for n, f in enumerate(as_completed(futs)):
            a = futs[f]
            r = f.result()
            r.update(a[7], js=[a[4]], restart=False, net=a[1][1], version=V_NAME)
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            if n % 50 == 0:
                print(f"   {n + 1} of {len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def results():
    from collections import defaultdict
    out = defaultdict(lambda: defaultdict(list))
    p = ISL.DIR / f"{V_NAME}.jsonl"
    for r in map(json.loads, p.read_text().splitlines()):
        out[(r["arm"], r["seed"], r["id"])][r["eq"]] += [dict(x, clock=r["clock"], in_vocab=r["in_vocab"]) for x in r["islands"]]
    return out


def judge(workers):
    """One answer per system (the fair rule), judged once under the definition."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import islands_fair as IF
    path = ISL.DIR / f"{V_NAME}_judged.jsonl"
    done = {(r["arm"], r["seed"], r["id"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    recs = {(a_, s_, r["id"]): r for a_, s_, r in ISL.held_out()}
    J, none = [], []
    for key, eqs in results().items():
        if key in done:
            continue
        d = len(recs[key]["structure"])
        if len(eqs) < d:
            continue                                             # not every equation searched yet
        pos, n, level = IF.choose(eqs, d)
        if pos is None:
            none.append((key, n))
            continue
        combo = [list(k) for k in IF.full_order(eqs, d)[pos]]
        J.append((key, n, level, (recs[key], key[1], {(f"{V_NAME}-{key[0]}", 0): combo})))     # islands.judge_job's form
    print(f"judging {V_NAME}: {len(J)} systems with an answer, {len(none)} without ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(path, "a") as fh:
        for key, n in none:
            fh.write(json.dumps({"arm": key[0], "seed": key[1], "id": key[2], "passes": False, "candidates": 0}) + "\n")
        for (key, n, level, _), rows in zip(J, ex.map(ISL.judge_job, [a for *_, a in J])):
            rows = [x for x in rows if x.get("tag") not in (None, "reference")]
            fh.write(json.dumps({"arm": key[0], "seed": key[1], "id": key[2], "passes": bool(rows and rows[0].get("passes")),
                                 "candidates": n, "tie_level": level, "unjudgeable": any(x.get("unjudgeable") for x in rows)},
                                default=float) + "\n")
            fh.flush()


def report():
    import numpy as np
    import islands_compare as IC
    recs = {(a_, s_, r["id"]): r for a_, s_, r in ISL.held_out()}
    E = {(r["arm"], r["seed"], r["id"]): r for r in map(json.loads, (ISL.DIR / f"{V_NAME}_judged.jsonl").read_text().splitlines())}
    A = {k: bool(r["passes"]) for k, r in IC.judged("a").items()}
    Dd = {k: bool(r["passes"]) for k, r in IC.judged("d").items()}
    Es = {k: bool(r["passes"]) for k, r in E.items()}
    more = fewer = 0
    lines = []
    for arm in ISL.ARMS:
        for s in LD.SEEDS:
            na = sum(v for k, v in A.items() if k[:2] == (arm, s))
            ne = sum(v for k, v in Es.items() if k[:2] == (arm, s))
            more += ne > na
            fewer += ne < na
            lines.append(f"{arm}-s{s} {na} -> {ne}")
    sa, se = sum(A.values()), sum(Es.values())
    only_e = sum(1 for k in Es if Es[k] and not A.get(k))
    only_a = sum(1 for k in A if A[k] and not Es.get(k))
    r1 = more >= 6 and se >= 213
    print(f"systems solved (one answer per system, fair rule): term islands {se} of {len(Es)}, version a {sa} of {len(A)}; "
          f"unjudgeable {sum(bool(r.get('unjudgeable')) for r in E.values())}; with more than one candidate "
          f"{sum(r.get('candidates', 0) > 1 for r in E.values())}")
    print("   per lineage (a -> term islands): " + "; ".join(lines))
    print(f"   lineages more {more}, fewer {fewer}; solved only by the term islands {only_e}, only by a {only_a}; sign test "
          f"p = {IC.sign_p(only_e, only_a):.3g}")
    print(f"RULE 1 (more than a in >= 6 of 9 lineages and >= 213 of 270): {'PASSES' if r1 else 'FAILS'}")
    keys = sorted(Dd)
    nd, ne40 = sum(Dd[k] for k in keys), sum(Es.get(k, False) for k in keys)
    r2 = ne40 >= 15
    print(f"on version d's {len(keys)} systems: term islands {ne40}, version d {nd}; solved only by the term islands "
          f"{sum(Es.get(k, False) and not Dd[k] for k in keys)}, only by d {sum(Dd[k] and not Es.get(k, False) for k in keys)}")
    print(f"RULE 2 (at least 15 of d's 40): {'PASSES' if r2 else 'FAILS'}; OVERALL: {'PASSES' if r1 and r2 else 'FAILS'}")
    R = results()
    truth = {k: [tuple(sorted(ISL.truth_of(recs[k], i))) for i in range(len(recs[k]["structure"]))] for k in R}
    n_ans = [len({tuple(x["solution"]) for x in isl if x["solution"]}) for eqs in R.values() for isl in eqs.values()]
    true_ans = sum(any(x["solution"] and tuple(x["solution"]) == truth[k][i] for x in isl) for k, eqs in R.items() for i, isl in eqs.items())
    true_tried = sum(any(x["true_tried"] for x in isl) for eqs in R.values() for isl in eqs.values())
    n_eq = len(n_ans)
    B = IC.results("b")
    b_true = sum(any(x["solution"] and tuple(x["solution"]) == truth[k][i] for x in B[k][i]) for k in R for i in R[k])
    b_tried = sum(any(x["true_tried"] for x in B[k][i]) for k in R for i in R[k])
    print(f"different answers per equation: mean {np.mean(n_ans):.2f} (version b: 1.20); distribution "
          f"{dict(sorted(__import__('collections').Counter(n_ans).items()))}")
    print(f"equations where some island's answer is the true equation: {true_ans} of {n_eq} (version b: {b_true}); where some "
          f"island tried the true equation: {true_tried} (version b: {b_tried})")
    rows = [json.loads(l) for l in (ISL.DIR / f"{V_NAME}.jsonl").read_text().splitlines()]
    cpu = sum(x["cpu"] for r in rows for x in r["islands"]) / 3600
    capped = sum(bool(x["capped"]) for r in rows for x in r["islands"])
    par = sum(max(x["cpu"] for x in isl) for eqs in R.values() for isl in eqs.values()) / 3600
    clock = sum(max(x["clock"] for x in isl) for eqs in R.values() for isl in eqs.values()) / 3600
    print(f"CPU {cpu:.0f} h (version b: 585 h); islands side by side, the slowest island's CPU per equation summed: {par:.0f} h "
          f"(a 137, b 157); clock with islands side by side, summed over equations: {clock:.0f} h; island searches "
          f"{len(rows)}, stopped by the time limit {capped}")
    for j, (lo, hi) in enumerate(SLICES):
        rj = [r for r in rows if r["j"] == j]
        if rj:
            print(f"   island {j + 1} (ranks {lo + 1}-{hi}): the slice's share of the guidance at the start, median "
                  f"{np.median([r['slice_share_at_start'] for r in rj]):.3f}; tried structures with a slice term "
                  f"{sum(r['tried_with_slice_term'] for r in rj) / max(sum(r['tried'] for r in rj), 1):.2f}")


def quick():
    """Minutes-scale check: the first held-out system of blend seed 1, every equation, the 5 islands at 100 tries each."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    arm, s, r = next(x for x in ISL.held_out() if x[0] == "blend" and x[1] == 1)
    J = [(r, ISL.spec_of(arm, s), s, i, j, 100, 20) for i in range(len(r["structure"])) for j in range(len(SLICES))]
    t0 = time.time()
    with ProcessPoolExecutor(len(J), mp_context=get_context("spawn")) as ex:
        res = list(ex.map(term_job, J))
    for x in res:
        print(f"eq {x['eq']} island {x['j'] + 1} (ranks {x['slice'][0]}-{x['slice'][1]}): slice's share at the start "
              f"{x['slice_share_at_start']:.3f} -> tried structures with a slice term {x['tried_with_slice_term']} of "
              f"{x['tried']}; tries {x['islands'][0]['tries']}; answer {'yes' if x['islands'][0]['solution'] else 'no'}; "
              f"CPU {x['islands'][0]['cpu']:.0f}s")
    print(f"quick check: {len(J)} island searches of 100 tries in {time.time() - t0:.0f}s")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    {"run": lambda: run(workers), "judge": lambda: judge(workers), "report": report, "quick": quick}[step]()


if __name__ == "__main__":
    main()
