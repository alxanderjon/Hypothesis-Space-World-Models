"""Tables from the re-climb's saved logs, no new searches (owner, 1 Dec, items 1-2).

Item 1, tries per solve: for every re-climb rung, round, arm and seed, the held-out systems solved under option B (the
rung's rollout check) and the median tries per solve, where a try is one structure evaluated by the search and an
equation's tries are those spent before its first plausibly exact structure (`first_exact`). Medians are over the
equations of the systems solved under option B. Pass rule (b): the same equations (of systems solved under option B in
both rounds) compared between the first and the last round.

Item 2, why each miss failed: every held-out (system, lineage, round) not solved under option B is classified from
the logs: (c) a look-alike was found (every equation had an exact structure on the recordings, but the system failed
option B: at least one found equation differs from the truth), else per unsolved equation (a) the true equation was
never tried or (b) it was tried and the fit failed. The logs do not record the candidates a search evaluated, so (a)
and (b) cannot be told apart from them; `--truth-fit` adds an inference: the true structure is fitted alone on the
system's recordings (no search); if that fit fails, (b) holds whatever the search did; if it is exact, the miss was
most likely (a). Usage: reclimb_tables.py [--truth-fit <workers>]"""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

RUNGS = ["cL5s", "cL6s", "cL7s", "a1wr", "a2r", "br", "cr", "e12r", "p8r", "p10r", "q23r", "q31r", "q33gr", "q41r"]
NAMES = {"blend": "blend", "net": "network", "fresh": "fresh"}


def load(rung, arm, s):
    lin = json.loads((LD.OUT / rung / f"{arm}-s{s}.json").read_text())
    rounds = []
    for R in lin["rounds"]:
        rnd = R["round"]
        roll = LD.OUT / rung / f"{arm}-s{s}" / f"r{rnd}_rollout.json"
        rows = json.loads(roll.read_text()) if roll.exists() else []
        passes = {r["id"]: bool(r.get("passes")) for r in rows if r.get("tag") not in (None, "reference")}
        rounds.append({"round": rnd, "test": R["test"], "passes": passes, "solved_b": R["test_solved"],
                       "solved_rec": R["test_solved_recordings"]})
    return rounds


def median(v):
    import numpy as np
    return float(np.median(v)) if len(v) else float("nan")


def tries_b(rd):
    """Tries per equation over the equations of the systems solved under option B in this round."""
    return {(y["id"], e["eq"]): e["first_exact"] for y in rd["test"] if rd["passes"].get(y["id"])
            for e in y["equations"] if e["first_exact"] is not None}


def item1():
    out = ["| Rung | Arm | Seed | Per round: held-out solved under option B (median tries per solve) | Pass rule (b): same equations, first → last round |",
           "|---|---|---|---|---|"]
    summary = Counter()
    for rung in RUNGS:
        for arm in ("blend", "net", "fresh"):
            for s in LD.SEEDS:
                rounds = load(rung, arm, s)
                per = [f"r{rd['round']} {rd['solved_b']} ({median(list(tries_b(rd).values())):.0f})" for rd in rounds]
                if len(rounds) < 2:
                    b = "one round"
                else:
                    f, l_ = tries_b(rounds[0]), tries_b(rounds[-1])
                    both = sorted(set(f) & set(l_))
                    if both:
                        a, c = median([f[k] for k in both]), median([l_[k] for k in both])
                        b = f"{len(both)} equations, {a:.0f} → {c:.0f}: {'holds' if c <= a else 'fails (tries rose)'}"
                        summary["holds" if c <= a else "fails"] += 1
                    else:
                        b = "no equation solved in both"
                out.append(f"| {rung} | {NAMES[arm]} | {s} | {', '.join(per)} | {b} |")
    return "\n".join(out), summary


def item2():
    """Misses: (system, lineage, round) not solved under option B."""
    rows, eq_unsolved = [], []
    for rung in RUNGS:
        test = {s: {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{rung}-s{s}.json").read_text())["test"]} for s in LD.SEEDS}
        for arm in ("blend", "net", "fresh"):
            for s in LD.SEEDS:
                for rd in load(rung, arm, s):
                    for y in rd["test"]:
                        if rd["passes"].get(y["id"]):
                            continue
                        truth = [sorted(e["keys"] if isinstance(e, dict) else e) for e in test[s][y["id"]]["structure"]]
                        if y["status"] != "done":
                            rows.append((rung, arm, s, rd["round"], y["id"], "search did not finish", []))
                            continue
                        unsolved = [e for e in y["equations"] if e["first_exact"] is None]
                        if not unsolved:
                            wrong = [int(e["eq"]) for e in y["equations"] if sorted(e["solution"] or []) != truth[int(e["eq"])]]
                            rows.append((rung, arm, s, rd["round"], y["id"], "c", wrong))
                        else:
                            for e in unsolved:
                                eq_unsolved.append((rung, s, y["id"], int(e["eq"]), arm, rd["round"], bool(e.get("time_capped")),
                                                    e["structures"]))
                            rows.append((rung, arm, s, rd["round"], y["id"], "a or b", [int(e["eq"]) for e in unsolved]))
    return rows, eq_unsolved


def truth_fit_job(args):
    rung, s, sid, eq = args
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    import fitter_g1 as FG
    rec = {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{rung}-s{s}.json").read_text())["test"]}[sid]
    keys = rec["structure"][eq]
    keys = keys["keys"] if isinstance(keys, dict) else keys
    ctx = FG.system_context(rec["bursts"], seed=s)
    fitter = FG.make_fitter(ctx, seed=s)
    nd = FG.evaluate_structure(tuple(keys), ctx, eq, fitter)
    return (rung, s, sid, eq), {"exact": bool(nd["exact"]), "gate": bool(nd["gate"]), "degenerate": bool(nd["degenerate"]),
                                "rel_t": nd["rel_t"], "rel_v": nd["rel_v"], "tau": nd["tau"]}


def main():
    t1, summ = item1()
    (LD.OUT.parent / "reclimb_tries.md").write_text(t1 + "\n")
    print(f"item 1: table written ({len(t1.splitlines()) - 2} lineages); pass rule (b) over lineages with two or more rounds: {dict(summ)}")
    rows, eq_unsolved = item2()
    c = Counter(r[5] for r in rows)
    print(f"item 2: {len(rows)} held-out misses (system, lineage, round): {dict(c)}; unsolved equations among them {len(eq_unsolved)}"
          f" (time-capped {sum(e[6] for e in eq_unsolved)})")
    by = defaultdict(Counter)
    for r in rows:
        by[r[0]][r[5]] += 1
    for rung in RUNGS:
        print(f"   {rung}: {dict(by[rung])}")
    verdict = {}
    if "--truth-fit" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        workers = int(sys.argv[sys.argv.index("--truth-fit") + 1])
        jobs = sorted({(e[0], e[1], e[2], e[3]) for e in eq_unsolved})
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            verdict = dict(ex.map(truth_fit_job, jobs))
        k = Counter()
        for e in eq_unsolved:
            v = verdict[(e[0], e[1], e[2], e[3])]
            k["(b) the true equation cannot be fitted exactly on these recordings" if not v["exact"]
              else "(a, inferred) the true equation fits exactly alone: most likely never tried"] += 1
        print(f"   truth-fit inference over the {len(eq_unsolved)} unsolved equations ({len(jobs)} distinct): {dict(k)}")
        byr = defaultdict(Counter)
        for e in eq_unsolved:
            byr[e[0]]["b" if not verdict[(e[0], e[1], e[2], e[3])]["exact"] else "a"] += 1
        for rung in RUNGS:
            if byr[rung]:
                print(f"      {rung}: {dict(byr[rung])}")
    (LD.OUT.parent / "reclimb_misses.json").write_text(json.dumps(
        {"misses": rows, "unsolved_equations": eq_unsolved,
         "truth_fit": {"|".join(map(str, k)): v for k, v in verdict.items()}}, default=float))


if __name__ == "__main__":
    main()
