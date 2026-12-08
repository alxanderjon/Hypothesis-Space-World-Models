"""The islands test (owner, 6 December: propose; 8 December: approved, alongside the final exam on a separate copy of
the search, the exam first on the server). Runs on search_islands.py (the islands' own copy of the search, with the
search retry), never on search_g1.py.

Question: do several separate searches of one equation ("islands"), each with its own random choices, find equations
that one search misses as never tried (the true structure never evaluated within 3,000 tries), and does the FunSearch
restart (from time to time the weakest searches restart from the best partial equations of the strongest) add to that?

Networks: the final q43r networks of the confidence blend, the matched arm and the network alone (3 seeds each), no
training. Systems: each seed's 30 held-out q43r systems. Versions (each equation searched on its own):
  a. one normal search, 3,000 tries (island 0), rerun with the search retry;
  b. K islands of 3,000 tries each, no restart: island 0 is (a)'s search, islands 1..K-1 the same search with their own
     random streams (the search's choices and the thorough fit's random starts);
  c. the same K islands with the restart (restart()), run together;
  d. one normal search with K x 3,000 tries, on 10 systems (fixed seed) that (a) missed as never tried; extended only
     if it solves some.
Any equation that passes the strict check counts: per system, every combination of the distinct structures the islands
found exact on the recordings for its equations is judged under the definition of solved (rollout_check.check_job;
q43r was drawn by the strict generator: ROLLOUT_FULL=1), up to MAX_COMBOS combinations; the system is solved if one
passes. Measured: held-out systems solved; never-tried misses remaining; clock time (islands in parallel: the slowest
island per segment) and CPU time; tries per solved equation (by the island that found it, and in all islands).
K is chosen (choose) on q43r training equations the final networks still miss, not on held-out systems.
Usage: islands.py <workers> <choose|choose-report|a|b|c|d|judge|report>"""

import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("G2H_RUN", "ladder")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder as LD                                              # noqa: E402

DIR = LD.G2H / "islands"
RUNG = "q43r"
ARMS = ("blend", "match", "net")
BUDGET, CAP = 3000, 600
K_MAX = 6                                                        # islands tried when choosing K
SEGMENTS = 4                                                     # restart checkpoints at 1/4, 1/2, 3/4 of the budget
MAX_COMBOS = 32
TIME_CAP = float(os.environ.get("G2H_TIME_CAP", 72000.0)) / 4   # CPU-s per equation per island (the exam's safety net)


def spec_of(arm, s):
    st = json.loads((LD.OUT / RUNG / f"{arm}-s{s}.state.json").read_text())
    return ("confidence", st["net"], {int(k): v for k, v in st["tables"].items()}) if arm in LD.BLEND_LIKE else ("net", st["net"])


def island_seeds(seed, i, j):
    """Island j's random streams for equation i: the search's choices and the fitter's (thorough fit) random starts.
    Island 0 uses the normal search's streams for the search ([seed, i])."""
    return ([seed, i] if j == 0 else [seed, i, 1000 + j]), [seed, i, 2000 + j]


class Island:
    """One search of one equation with its own random streams; restart(root) replaces its tree by a new one rooted at a
    partial equation, the tries already made counted against its budget."""

    def __init__(self, SI, FG, np, i, ctx, prior, j, seed, budget, cap):
        sr, sf = island_seeds(seed, i, j)
        self.SI, self.i, self.ctx, self.prior, self.j, self.budget, self.cap = SI, i, ctx, prior, j, budget, cap
        self.rng = np.random.default_rng(sr)
        self.fitter = FG.make_fitter(ctx, seed=sf)
        self.used = self.cpu = self.wall = 0.0
        self.exact = {}                                          # keys -> (global try of discovery, rel_v)
        self.best = (-math.inf, None)                            # (value, sorted state) of the best partial equation
        self.restarts, self.done, self.capped = [], False, False
        self.se = None
        self.tried = set()                                       # every state evaluated, over all its trees
        self.start(())

    def start(self, root):
        self.base = self.used
        self.se = self.SI.EquationSearchL1(self.i, self.ctx, max(1, int(self.budget - self.used)), self.prior, self.fitter,
                                           self.rng, time_cap=max(1.0, TIME_CAP - self.cpu), thorough_cap=self.cap, root=root)
        self.cpu += self.se.eff["cpu_seconds"]                 # the root's evaluation
        self.wall += self.se.eff["seconds"]
        self.collect()

    def collect(self):
        se = self.se
        self.used = self.base + se.eff["structures"]
        for S, n in se.table.items():
            self.tried.add(S)
            if n["exact"]:
                k = tuple(sorted(n["keys"]))
                if k not in self.exact:
                    self.exact[k] = (self.base + n["k"], n["rel_v"])
            elif S and n["value"] > self.best[0]:
                self.best = (n["value"], S)

    def advance(self, n):
        """Up to n more tries (or to the search's own stop: an exact structure and its extra tries, or the budget)."""
        if self.done:
            return 0.0
        se = self.se
        c0, w0 = se.eff["cpu_seconds"], se.eff["seconds"]
        se.budget = min(se.eff["structures"] + n, int(self.budget - self.base))
        se.run()
        self.cpu += se.eff["cpu_seconds"] - c0
        self.wall += se.eff["seconds"] - w0
        self.collect()
        stopped_early = se.eff["structures"] < se.budget          # the search's own stop or a stall
        self.capped = self.cpu >= TIME_CAP
        if self.used >= self.budget or stopped_early or self.capped:
            self.done = True
        return se.eff["seconds"] - w0

    def restart(self, root, source):
        self.restarts.append({"at": int(self.used), "from_island": source, "root": list(root)})
        self.start(root)

    def solution(self):
        """The island's answer as the normal search gives it: its simplest plausibly exact structure."""
        if not self.exact:
            return None
        return min(self.exact, key=lambda k: (len(k), sum(self.SI.FG.info(x).k > 0 for x in k), self.exact[k][1]))


def islands_job(args):
    """One equation, islands js (indices), with or without the restart. Returns per island its answer, every exact
    structure with the try it was found at, CPU and wall seconds, restarts, whether the true structure was evaluated."""
    rec, spec, seed, i, js, budget, cap, restart = args
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import fitter_g1 as FG
    import search_islands as SI
    t0 = time.time()
    ctx = SI.system_context(np.array(rec["bursts"]), seed=seed)
    prior = LD.make_prior(spec)
    isl = [Island(SI, FG, np, i, ctx, prior, j, seed, budget, cap) for j in js]
    clock = 0.0
    seg = math.ceil(budget / SEGMENTS) if restart else budget
    checkpoints = []
    while not all(x.done for x in isl):
        clock += max(x.advance(seg) for x in isl)               # islands in parallel: the slowest sets the clock
        if restart and not all(x.done for x in isl):
            live = [x for x in isl if not x.done and not x.exact]
            ranked = sorted(isl, key=lambda x: (-(1e9 if x.exact else x.best[0]), x.j))
            weak = [x for x in sorted(live, key=lambda x: (x.best[0], x.j))][:len(isl) // 2]
            strong = [x for x in ranked if x not in weak and x.best[1] is not None][:len(weak)]
            moves = []
            for w, s_ in zip(weak, strong):
                w.restart(s_.best[1], s_.j)
                moves.append((w.j, s_.j))
            checkpoints.append({"tries": [int(x.used) for x in isl], "restarts": moves})
    keys = rec["structure"][i]["keys"] if isinstance(rec["structure"][i], dict) else rec["structure"][i]
    idx = ctx["vocab"].index
    true_state = tuple(sorted(idx[k] for k in keys)) if all(k in idx for k in keys) else None
    return {"id": rec["id"], "eq": i, "islands": [{"j": x.j, "solution": list(x.solution()) if x.solution() else None,
                                                   "exact": [[list(k), int(v[0])] for k, v in x.exact.items()],
                                                   "tries": int(x.used), "cpu": x.cpu, "wall": x.wall, "capped": x.capped,
                                                   "restarts": x.restarts, "true_tried": true_state is not None and true_state in x.tried}
                                                  for x in isl],
            "in_vocab": true_state is not None, "clock": clock, "checkpoints": checkpoints, "seconds": time.time() - t0}


def run(jobs, workers, path, what):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    path.parent.mkdir(parents=True, exist_ok=True)
    key = lambda a: (a[0]["id"], a[3], tuple(a[4]), a[7], a[1][1])
    done = {(r["id"], r["eq"], tuple(r["js"]), r["restart"], r["net"]) for r in map(json.loads, path.read_text().splitlines())} \
        if path.exists() else set()
    todo = [(a, tag) for a, tag in jobs if key(a) not in done]
    print(f"{what}: {len(todo)} equation jobs ({len(done)} done) on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(path, "a") as fh:
        futs = {ex.submit(islands_job, a): (a, tag) for a, tag in todo}
        for n, f in enumerate(as_completed(futs)):
            a, tag = futs[f]
            r = f.result()
            r.update(tag, js=list(a[4]), restart=a[7], net=a[1][1])
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            if n % 10 == 0:
                print(f"   {n + 1} of {len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def missed_training():
    """q43r training equations the final networks still miss (unsolved in the final state), per lineage."""
    out = []
    for s in LD.SEEDS:
        train = {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{RUNG}-s{s}.json").read_text())["train"]}
        for arm in ARMS:
            st = json.loads((LD.OUT / RUNG / f"{arm}-s{s}.state.json").read_text())
            for sid, r in sorted(train.items()):
                for i in range(len(r["structure"])):
                    if str(i) not in st["sols"].get(sid, {}):
                        out.append((r, arm, s, i))
    return out


def choose_jobs():
    return [((r, spec_of(arm, s), s, i, [j], BUDGET, CAP, False), {"arm": arm, "seed": s})
            for r, arm, s, i in missed_training() for j in range(K_MAX)]


def choose_report():
    """For k = 1..K_MAX islands: the share of missed training equations whose true structure some island found exact
    (a proxy: the strict check decides in the test), averaged over every choice of k of the K_MAX islands; CPU per k."""
    import numpy as np
    rows = [json.loads(l) for l in (DIR / "choose.jsonl").read_text().splitlines()]
    per = defaultdict(dict)
    for r in rows:
        x = r["islands"][0]
        keys = sorted(r["truth"]) if r.get("truth") else None
        per[(r["arm"], r["seed"], r["id"], r["eq"])][x["j"]] = (x, keys)
    full = {k: v for k, v in per.items() if len(v) == K_MAX}
    print(f"missed training equations: {len(per)} ({len(full)} with all {K_MAX} islands done)")
    hit = {}
    for k, v in full.items():
        hit[k] = [any(sorted(e[0]) == v[j][1] for e in v[j][0]["exact"]) if v[j][1] else False for j in range(K_MAX)]
    base = np.mean([h[0] for h in hit.values()]) if hit else float("nan")
    print(f"true structure found exact by island 0 (one normal search): {100 * base:.1f}%")
    curve = {}
    for k in range(1, K_MAX + 1):
        fr = [np.mean([any(h[j] for j in c) for c in itertools.combinations(range(K_MAX), k)]) for h in hit.values()]
        curve[k] = float(np.mean(fr)) if fr else float("nan")
        cpu = np.mean([sum(v[j][0]["cpu"] for j in range(k)) for v in full.values()]) if full else float("nan")
        print(f"   {k} islands: {100 * curve[k]:.1f}% of the missed equations found (mean over choices of {k} of {K_MAX}); "
              f"CPU per equation about {cpu:.0f} s")
    return curve


def truth_of(rec, i):
    e = rec["structure"][i]
    return e["keys"] if isinstance(e, dict) else e


def held_out():
    """[(arm, seed, record)]: every lineage's held-out q43r systems (its seed's 30 judgeable test systems)."""
    out = []
    for s in LD.SEEDS:
        test = json.loads((LD.OUT / "gen" / f"{RUNG}-s{s}.json").read_text())["test"]
        out += [(arm, s, r) for arm in ARMS for r in test]
    return out


def k_islands():
    return int(json.loads((DIR / "K.json").read_text())["K"])


def version_jobs(v):
    """Equation jobs of version v: a (island 0), b (islands 1..K-1, each its own job), c (all K, with the restart),
    d (one search of K x 3,000 tries on the never-tried equations of 10 systems (a) missed, chosen with a fixed seed)."""
    J = []
    if v == "d":
        import numpy as np
        K = k_islands()
        miss = never_tried("a")
        keys = sorted(miss)
        rng = np.random.default_rng(LD.stable("islands", "d", "systems"))
        n = int(os.environ.get("ISLANDS_D_SYSTEMS", "10"))
        pick = [keys[j] for j in sorted(rng.choice(len(keys), min(n, len(keys)), replace=False))]
        recs = {(a_, s_, r["id"]): r for a_, s_, r in held_out()}
        for arm, s, sid in pick:
            for i in miss[(arm, s, sid)]:
                J.append(((recs[(arm, s, sid)], spec_of(arm, s), s, i, [0], K * BUDGET, K * CAP, False), {"arm": arm, "seed": s, "version": "d"}))
        return J
    K = k_islands() if v in ("b", "c") else 1
    js = {"a": [[0]], "b": [[j] for j in range(1, K)], "c": [list(range(K))]}[v]
    for arm, s, r in held_out():
        for i in range(len(r["structure"])):
            for j in js:
                J.append(((r, spec_of(arm, s), s, i, j, BUDGET, CAP, v == "c"), {"arm": arm, "seed": s, "version": v}))
    return J


def results(v):
    """{(arm, seed, id): {eq: [island results]}} for version v ((b) includes (a)'s island 0; (d) takes (a)'s answers for
    the equations it did not search again)."""
    def load(vv):
        o = defaultdict(lambda: defaultdict(list))
        p = DIR / f"{vv}.jsonl"
        if p.exists():
            for r in map(json.loads, p.read_text().splitlines()):
                o[(r["arm"], r["seed"], r["id"])][r["eq"]] += [dict(x, clock=r["clock"], in_vocab=r["in_vocab"]) for x in r["islands"]]
        return o
    if v == "b":
        out = load("a")
        for key, eqs in load("b").items():
            for i, isl in eqs.items():
                out[key][i] += isl
        return out
    out = load(v)
    if v == "d":
        a = load("a")
        for key, eqs in out.items():
            for i, isl in a[key].items():
                if i not in eqs:
                    eqs[i] = isl
    return out


def never_tried(v):
    """{(arm, seed, id): [eq]} of systems version v did not solve under the definition with equations in the vocabulary
    whose true structure no island evaluated."""
    J = judged(v)
    out = {}
    recs = {(a_, s_, r["id"]): r for a_, s_, r in held_out()}
    for key, eqs in results(v).items():
        if J.get(key, {}).get("passes"):
            continue
        rec = recs[key]
        miss = [i for i, isl in eqs.items() if isl and isl[0]["in_vocab"] and not any(x["true_tried"] for x in isl)]
        if miss:
            out[key] = sorted(miss)
    return out


def combos(eqs, d):
    """Every combination of the distinct answers (each island's simplest exact structure) for the system's equations,
    simplest first, at most MAX_COMBOS; [] if some equation has no answer."""
    cands = []
    for i in range(d):
        a = sorted({tuple(x["solution"]) for x in eqs.get(i, []) if x["solution"]}, key=lambda k: (len(k), k))
        if not a:
            return []
        cands.append([list(k) for k in a])
    out = sorted(itertools.product(*cands), key=lambda c: sum(len(k) for k in c))
    return [list(c) for c in out[:MAX_COMBOS]]


def judge_job(args):
    import rollout_check as RC
    rec, s, sols = args
    return RC.check_job((rec, RUNG, s, int(rec["id"].rsplit("-", 1)[1]), sols))


def judge(v, workers):
    """Every system of version v with an answer for each equation: its combinations judged under the definition."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    path = DIR / f"{v}_judged.jsonl"
    done = {(r["arm"], r["seed"], r["id"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    recs = {(a_, s_, r["id"]): r for a_, s_, r in held_out()}
    J = []
    for key, eqs in results(v).items():
        if key in done:
            continue
        rec = recs[key]
        cs = combos(eqs, len(rec["structure"]))
        J.append((key, (rec, key[1], {(f"{v}-{key[0]}", j): c for j, c in enumerate(cs)})))
    print(f"judging {v}: {len(J)} systems ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(path, "a") as fh:
        futs = {ex.submit(judge_job, a): key for key, a in J if a[2]}
        for key, a in J:
            if not a[2]:
                fh.write(json.dumps({"arm": key[0], "seed": key[1], "id": key[2], "passes": False, "combos": 0}) + "\n")
        for f in as_completed(futs):
            key = futs[f]
            rows = [x for x in f.result() if x.get("tag") not in (None, "reference")]
            ok = [x for x in rows if x.get("passes")]
            fh.write(json.dumps({"arm": key[0], "seed": key[1], "id": key[2], "passes": bool(ok), "combos": len(rows),
                                 "passing": [x["round"] for x in ok], "unjudgeable": any(x.get("unjudgeable") for x in rows)},
                                default=float) + "\n")
            fh.flush()


def judged(v):
    p = DIR / f"{v}_judged.jsonl"
    return {(r["arm"], r["seed"], r["id"]): r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    if step == "choose":
        J = []
        for a, tag in choose_jobs():
            J.append((a, dict(tag, truth=truth_of(a[0], a[3]))))
        run(J, workers, DIR / "choose.jsonl", "choosing K on missed q43r training equations")
        choose_report()
    elif step == "choose-report":
        choose_report()
    elif step in ("a", "b", "c", "d"):
        run(version_jobs(step), workers, DIR / f"{step}.jsonl", f"version {step}")
        judge(step, workers)
    elif step == "judge":
        judge(sys.argv[3], workers)


if __name__ == "__main__":
    main()
