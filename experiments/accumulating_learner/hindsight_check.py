"""Hindsight dreams, check only (owner, 1 Dec, item 6). Idea: a failed candidate equation, simulated with its fitted
constants, is an exact practice problem whose answer is that candidate. Rules: failures from training searches only,
never held-out; keep only bounded, judgeable systems; drop duplicates and anything equivalent to the true equation;
balance by piece like own dreams. This check measures how many usable failures a search yields and what simulating them
costs; it builds nothing for training.

1. Searches: 12 training systems (6 from q41r, 6 from q33gr; a fixed random choice) searched with the q41r blend
   checkpoint (where q43r's hindsight arm would start) at the wake budget (3,000 tries, thorough cap 600; at most 20
   minutes per system in this check), keeping every evaluated candidate (the search's table; nothing else changes).
2. Failures: candidates not plausibly exact, with finite fitted constants, not degenerate, not the true structure.
   Equivalent to the true equation: the candidate structure, fitted to the true equation's own rates on the recorded
   states (no noise), is exact (relative error <= 1e-10).
3. Simulation (a fixed random sample, stratified by how far the candidate's fit was from the data): the system with the
   candidate (fitted constants, in physical units) in place of its equation, the others true; recordings from the wide
   reference (as gen_wide); bounded from all 20 test starts over 10 time constants; judgeable: the hindsight structure
   refitted from its recordings passes the recording checks, one step (20 starts, 2,000 states) and rollouts within
   1e-6, raised bars (30x) under 1e-8 / 1e-5. Timed per stage.
Usage: hindsight_check.py <workers> <search|simulate|report>; results in g2h/hindsight/"""

import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

DIR = LD.OUT.parent / "hindsight"
BUDGET, CAP, SYS_CAP = 3000, 600, 1200
N_SIM = 72


class Cap(BaseException):
    pass


def _alarm(*_):
    raise Cap()


def systems():
    out = []
    for rung in ("q41r", "q33gr"):
        tr = json.loads((LD.OUT / "gen" / f"{rung}-s1.json").read_text())["train"]
        rng = np.random.default_rng(LD.stable("hindsight check", rung))
        out += [(rung, tr[int(j)]) for j in rng.choice(len(tr), 6, replace=False)]
    return out


def spec():
    st = json.loads((LD.OUT / "q41r" / "blend-s1.state.json").read_text())
    return ("confidence", st["net"], st["tables"])


def search_job(args):
    rung, rec = args
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    import fitter_g1 as FG
    import search_g1 as SG
    t0 = time.time()
    d = rec["desc"]["d"]
    truth = [sorted(e["keys"] if isinstance(e, dict) else e) for e in rec["structure"]]
    ctx = SG.system_context(np.array(rec["bursts"]), seed=1)
    fitter = FG.make_fitter(ctx, seed=1)
    prior = LD.make_prior(spec())
    sig = [float(v) for v in ctx["view"]["sig"]]
    W = ctx["W"]
    eqs = []
    for i in range(d):
        se = SG.EquationSearchL1(i, ctx, BUDGET, prior, fitter, np.random.default_rng([1, i]), time_cap=SYS_CAP / d,
                                 thorough_cap=CAP).run()
        nodes = list(se.table.values())
        fails = []
        for n in nodes:
            if n["exact"] or not n["keys"] or n["coefs"] is None or n["degenerate"]:
                continue
            c = np.asarray(n["coefs"], float)
            if not np.all(np.isfinite(c)) or not all(math.isfinite(v) for t in n["terms"] for v in t.theta):
                continue
            if sorted(n["keys"]) == truth[i]:
                continue
            fails.append({"keys": list(n["keys"]), "thetas": [list(t.theta) for t in n["terms"]], "coefs": c.tolist(),
                          "rel_rate": float(n["res"] / se.yn) if n["res"] is not None and math.isfinite(n["res"]) else None,
                          "rel_v": n["rel_v"] if math.isfinite(n["rel_v"]) else None, "k": n["k"]})
        eqs.append({"eq": i, "evaluated": len(nodes), "exact": sum(n["exact"] for n in nodes), "failures": fails,
                    "first_exact": se.eff["first_exact"], "time_capped": se.eff["time_capped"],
                    "truth_failed": any(sorted(n["keys"]) == truth[i] and not n["exact"] for n in nodes)})
    return {"rung": rung, "id": rec["id"], "sig": sig, "seconds": time.time() - t0, "equations": eqs}


def step_search(workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(search_job, systems()))
    (DIR / "searches.json").write_text(json.dumps(res, default=float))
    print(f"searches: {len(res)} in {time.time() - t0:.0f}s")


def hindsight_exprs(rec, eq, cand, sig, dt):
    """The true right-hand sides (x0..x{d-1}) with equation eq replaced by the candidate in physical units."""
    import sympy as sp
    import domains_g1 as DG
    import language_g1 as LG
    d = rec["desc"]["d"]
    xs = sp.symbols(" ".join(f"x{j}" for j in range(d)))
    X = LG.variables(4)[:d]
    K = [sp.Symbol(f"K{a}", real=True) for a in range(3)]
    exprs = list(DG.numeric_rhs(rec["desc"]))
    term = 0
    for key, th, c in zip(cand["keys"], cand["thetas"], cand["coefs"]):
        e = LG.expr_of(key).xreplace({X[j]: xs[j] / sig[j] for j in range(d)})
        e = e.xreplace({K[a]: sp.Float(v) for a, v in enumerate(th)})
        term = term + sp.Float(c) * e
    exprs[eq] = sp.Float(sig[eq] / dt) * term
    return exprs, xs


def equivalent_to_truth(rec, eq, keys, seed=1):
    """The candidate structure fitted (rate fit, then the precise stage) to the true equation's own rates on the recorded
    states: exact means it can express the true equation."""
    import torch
    import fitter_g1 as FG
    import search_g1 as SG
    import sympy as sp
    import domains_g1 as DG
    import gen_wide as GW
    ctx = SG.system_context(np.array(rec["bursts"]), seed=seed)
    sig = np.asarray(ctx["view"]["sig"], float)
    dt = float(GW.rebuild_wide(rec["desc"]).ref.sys.dt)
    d = rec["desc"]["d"]
    xs = sp.symbols(" ".join(f"x{j}" for j in range(d)))
    f = sp.lambdify(xs, DG.numeric_rhs(rec["desc"])[eq], "numpy")
    W = ctx["W"].numpy()
    X = W * sig
    y = np.asarray(f(*[X[:, j] for j in range(d)]), float) * np.ones(len(X)) * dt / sig[eq]
    fitter = FG.make_fitter(ctx, seed=seed)
    yt = torch.tensor(y, dtype=torch.float64)
    terms, res, coefs, _ = fitter.fit(tuple(keys), ctx["W"], yt, None, floor=1e-15 * float(yt.norm()), eq=eq)
    rel = res / (float(yt.norm()) + 1e-300)
    if rel > 1e-10 and fitter.rescuable(tuple(keys), res, rel, 1e-15 * float(yt.norm())):
        terms, res, coefs = fitter.thorough(tuple(keys), ctx["W"], yt, 1e-15 * float(yt.norm()), (terms, res, coefs), eq=eq)
        rel = res / (float(yt.norm()) + 1e-300)
    return bool(rel <= 1e-10), float(rel)


def sim_job(args):
    rung, rec, eq, cand, sig = args
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(900)
    T = {}
    out = {"id": rec["id"], "eq": eq, "keys": cand["keys"], "rel_rate": cand["rel_rate"]}
    try:
        import compile_artifact as CA
        import domains_g1 as DG
        import fitter_g1 as FG
        import gen_wide as GW
        import harness27 as H27
        import precise_fit as PF
        import search_g1 as SG
        import synthetic28 as SY
        import sympy as sp
        t = time.time()
        equiv, rel_eq = equivalent_to_truth(rec, eq, cand["keys"])
        T["equivalence"] = time.time() - t
        out["equivalent"] = equiv
        if equiv:
            return dict(out, verdict="equivalent to the true equation", seconds=T)
        t = time.time()
        dt = float(GW.rebuild_wide(rec["desc"]).ref.sys.dt)
        exprs, xs = hindsight_exprs(rec, eq, cand, sig, dt)
        d = len(exprs)

        class HSystem(DG.G1System):
            def __init__(self):
                self.name = f"hindsight-{rec['id']}-{eq}"
                self._f, self._roll = CA.build_true(exprs)
                self.kind, self.ic, self.positive = "transient", np.array(rec["desc"]["ic"], float), False
                self.d = d
                self.T = SY.own_timescale(self.f, self.ic)
                self.dt = self.T / H27.STEPS
        with np.errstate(all="ignore"):
            system = HSystem()
            ref = GW.wide_reference(system)
        T["simulate"] = time.time() - t
        allx = np.concatenate([ref.learn_trajs.reshape(-1, d), ref.held_trajs.reshape(-1, d)])
        if not np.all(np.isfinite(allx)) or np.abs(allx).max() > 100 * np.abs(rec["desc"]["ic"]).max():
            return dict(out, verdict="unbounded recordings", seconds=T)
        b8 = np.asarray(H27.bursts_from(ref, 1, 8))
        t = time.time()
        f_ = sp.lambdify(xs, exprs, "numpy")
        ftrue = lambda x: np.array([float(v) for v in f_(*x)])
        starts = GW.make_starts(b8, LD.stable(out["id"], "hindsight starts", eq))
        Thor = GW.HORIZON * SY.own_timescale(lambda x: np.atleast_2d(ftrue(np.ravel(x))), np.asarray(rec["desc"]["ic"], float), factor=1.0)
        scale = max(float(np.abs(b8).max()), 1e-12)
        ok = GW.bounded_runs(ftrue, starts, Thor, scale)
        T["bounded"] = time.time() - t
        if not all(ok):
            return dict(out, verdict=f"blows up from {sum(not v for v in ok)} of 20 test starts", seconds=T)
        t = time.time()
        truth = [e["keys"] if isinstance(e, dict) else e for e in rec["structure"]]
        hstruct = [list(cand["keys"]) if j == eq else truth[j] for j in range(d)]
        ctx = SG.system_context(b8, seed=1)
        fitter = FG.make_fitter(ctx, seed=1)
        sig2 = np.asarray(ctx["view"]["sig"], float)
        models = []
        for j, keys in enumerate(hstruct):
            nd = FG.evaluate_structure(tuple(keys), ctx, j, fitter)
            if not nd["exact"]:
                T["judge"] = time.time() - t
                return dict(out, verdict=f"unjudgeable: the hindsight structure fails the recordings (equation {j})", seconds=T)
            models.append((nd["terms"], np.asarray(nd["coefs"], float)))
        tpe = [[(tm.key, tuple(tm.theta)) for tm in terms] for terms, _ in models]
        dt2 = float(ref.sys.dt)
        _, _, _, _, pm, pp = PF.precise(tpe, [c for _, c in models], b8, sig2, dt2)
        fref = lambda x: pm.rhs(np.asarray(x, float)[None, :], pp)[0]
        one = max(np.linalg.norm(fref(x) - ftrue(x)) / (np.linalg.norm(ftrue(x)) + 1e-300) for x in starts)
        lo, hi = b8.reshape(-1, d).min(0), b8.reshape(-1, d).max(0)
        c_, h_ = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6)
        keep = (lo > 0) | (hi < 0)
        dr = np.random.default_rng(0)
        pts = [lo + (hi - lo) * dr.random(d) for _ in range(1000)]
        for _ in range(1000):
            pts.append(c_ + np.where(keep, np.sign(c_), dr.choice([-1.0, 1.0], d)) * h_ * dr.uniform(1.0, 2.0, d))
        dense = max(np.linalg.norm(fref(x) - ftrue(x)) / (np.linalg.norm(ftrue(x)) + 1e-300) for x in pts
                    if np.all(np.isfinite(ftrue(x))))
        from scipy.integrate import solve_ivp
        roll = 0.0
        tt = np.linspace(0, Thor, 200)
        for x0 in starts:
            a = solve_ivp(lambda _t, x: ftrue(x), (0, Thor), x0, method="DOP853", rtol=1e-13, atol=1e-14 * scale, t_eval=tt)
            b = solve_ivp(lambda _t, x: fref(x), (0, Thor), x0, method="DOP853", rtol=1e-13, atol=1e-14 * scale, t_eval=tt)
            if not (a.success and b.success) or a.y.shape != b.y.shape:
                roll = float("inf")
                break
            roll = max(roll, float(np.abs(a.y - b.y).max() / (np.abs(a.y).max() + 1e-300)))
        T["judge"] = time.time() - t
        out.update(ref_one_step=one, ref_dense=dense, ref_rollout=roll)
        judge = (one <= 1e-6 and dense <= 1e-6 and roll <= 1e-6 and max(30 * one, 30 * dense, 1e-12) <= 1e-8
                 and max(30 * roll, 1e-9) <= 1e-5)
        return dict(out, verdict="usable" if judge else "unjudgeable: the reference misses the bars", seconds=T)
    except Cap:
        return dict(out, verdict="timed out (15 min)", seconds=T)
    except Exception as ex:
        return dict(out, verdict=f"rejected: {type(ex).__name__}: {str(ex)[:80]}", seconds=T)
    finally:
        signal.alarm(0)


def strata(rel):
    return "near (fit within 1e-2)" if rel is not None and rel <= 1e-2 else (
        "mid (1e-2 to 1e-1)" if rel is not None and rel <= 1e-1 else "far (worse than 1e-1)")


def step_simulate(workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    S = json.loads((DIR / "searches.json").read_text())
    recs = {r["id"]: (rung, r) for rung, r in systems()}
    pool = {}
    for s in S:
        for e in s["equations"]:
            for c in e["failures"]:
                pool.setdefault(strata(c["rel_rate"]), []).append((s["id"], e["eq"], c, s["sig"]))
    rng = np.random.default_rng(LD.stable("hindsight sample"))
    jobs = []
    for st in sorted(pool):
        P = pool[st]
        for j in rng.choice(len(P), min(N_SIM // 3, len(P)), replace=False):
            sid, eq, c, sig = P[int(j)]
            jobs.append((recs[sid][0], recs[sid][1], eq, c, sig))
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(sim_job, jobs))
    for r, j in zip(res, jobs):
        r["stratum"] = strata(j[3]["rel_rate"])
    (DIR / "simulated.json").write_text(json.dumps(res, default=float))
    print(f"simulated {len(res)} in {time.time() - t0:.0f}s on {workers} workers")


def step_report():
    from collections import Counter
    S = json.loads((DIR / "searches.json").read_text())
    print("== Hindsight check: failed candidates per training search (q41r blend seed 1 checkpoint, 3,000 tries)")
    for s in S:
        ev = sum(e["evaluated"] for e in s["equations"])
        nf = sum(len(e["failures"]) for e in s["equations"])
        st = Counter(strata(c["rel_rate"]) for e in s["equations"] for c in e["failures"])
        print(f"   {s['rung']} {s['id']}: {s['seconds']:.0f}s; evaluated {ev}; failures {nf} {dict(st)}; "
              f"capped {sum(e['time_capped'] for e in s['equations'])}; truth tried and failed {sum(e['truth_failed'] for e in s['equations'])}")
    per = [sum(len(e["failures"]) for e in s["equations"]) for s in S]
    print(f"   failures per search: median {np.median(per):.0f}, range {min(per)}-{max(per)}")
    if (DIR / "simulated.json").exists():
        R = json.loads((DIR / "simulated.json").read_text())
        print(f"== Simulated sample: {len(R)}")
        for st in sorted({r['stratum'] for r in R}):
            c = Counter(r["verdict"].split(":")[0] for r in R if r["stratum"] == st)
            print(f"   {st}: {dict(c)}")
        secs = [sum(r["seconds"].values()) for r in R]
        print(f"   seconds per candidate: median {np.median(secs):.0f}, 90th {np.percentile(secs, 90):.0f}, max {max(secs):.0f}")
        for k in ("equivalence", "simulate", "bounded", "judge"):
            v = [r["seconds"][k] for r in R if k in r["seconds"]]
            if v:
                print(f"      {k}: median {np.median(v):.1f}s over {len(v)}")
        use = [r for r in R if r["verdict"] == "usable"]
        import dream_g2 as DR
        S_ = {s["id"]: s for s in S}
        dd = {s["id"]: len(s["sig"]) for s in S}
        print(f"   usable: {len(use)} of {len(R)}; their pieces: "
              f"{dict(Counter(LD.piece_of(DR.role_key(k, r['eq'], dd[r['id']]), dd[r['id']]) for r in use for k in r['keys']))}")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    {"search": lambda: step_search(workers), "simulate": lambda: step_simulate(workers), "report": step_report}[step]()


if __name__ == "__main__":
    main()
