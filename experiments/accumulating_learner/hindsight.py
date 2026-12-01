"""Hindsight dreams (owner, 1 Dec: approved for q43r's hindsight arm). A failed candidate equation from a training
search, simulated with its fitted constants in place of its equation (the other equations true), is an exact practice
problem whose answer is that candidate. Rules (owner): failures from training searches only, never held-out; keep only
bounded, judgeable systems; drop duplicates and anything equivalent to the true equation; balance by piece like own
dreams. As measured by hindsight_check.py (1 Dec): about 26% of failures are usable, about 22 CPU-seconds each.

dream_job(args) -> (examples, verdict): one candidate through the filters, in the strict generator's terms:
  equivalence: the candidate structure fitted to the true equation's own rates on the recorded states (no noise) is exact
    (rewrites and supersets of the truth) -> dropped;
  simulation: the true right-hand sides with the candidate (physical units: sigma_i / dt * sum_k c_k phi_k(x / sigma))
    in place of its equation; recordings from the wide reference (gen_wide), with the generator's cost rules;
  bounded: from all 20 test starts over 10 time constants (gen_wide.bounded_runs);
  judgeable: the hindsight structure refitted from its recordings passes the recording checks; one step (20 starts and
    2,000 states) and rollouts within 1e-6; raised bars (30x) under 1e-8 one step and 1e-5 rollout;
  examples: dream_g2.make_examples on the hindsight system's recordings, labelled with the hindsight structure.
select(...): piece-balanced choice among a round's failures (a piece type present, uniformly; then a failure with a
  term of that type, uniformly), duplicates (same system, equation, structure and constants to 6 digits) dropped."""

import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

JOB_CAP = 900                                                    # seconds per candidate; a slower one is dropped


class Cap(BaseException):
    pass


def _alarm(*_):
    raise Cap()


def truth_of(rec):
    return [e["keys"] if isinstance(e, dict) else e for e in rec["structure"]]


def equivalent_to_truth(rec, eq, keys, seed=1):
    import torch
    import sympy as sp
    import domains_g1 as DG
    import fitter_g1 as FG
    import gen_wide as GW
    import search_g1 as SG
    ctx = SG.system_context(np.array(rec["bursts"]), seed=seed)
    sig = np.asarray(ctx["view"]["sig"], float)
    dt = float(GW.rebuild_wide(rec["desc"]).ref.sys.dt) if rec.get("test_starts") else float(DG.build(rec["desc"]).ref.sys.dt)
    d = rec["desc"]["d"]
    xs = sp.symbols(" ".join(f"x{j}" for j in range(d)))
    f = sp.lambdify(xs, DG.numeric_rhs(rec["desc"])[eq], "numpy")
    X = ctx["W"].numpy() * sig
    y = np.asarray(f(*[X[:, j] for j in range(d)]), float) * np.ones(len(X)) * dt / sig[eq]
    fitter = FG.make_fitter(ctx, seed=seed)
    yt = torch.tensor(y, dtype=torch.float64)
    floor = 1e-15 * float(yt.norm())
    terms, res, coefs, _ = fitter.fit(tuple(keys), ctx["W"], yt, None, floor=floor, eq=eq)
    rel = res / (float(yt.norm()) + 1e-300)
    if rel > 1e-10 and fitter.rescuable(tuple(keys), res, rel, floor):
        terms, res, coefs = fitter.thorough(tuple(keys), ctx["W"], yt, floor, (terms, res, coefs), eq=eq)
        rel = res / (float(yt.norm()) + 1e-300)
    return bool(rel <= 1e-10), dt


def hindsight_exprs(rec, eq, cand, sig, dt):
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


def dream_job(args):
    """(rec, eq, cand, sig, k) -> (examples, verdict)."""
    rec, eq, cand, sig, k = args
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(JOB_CAP)
    try:
        import compile_artifact as CA
        import domains_g1 as DG
        import dream_g2 as DR
        import fitter_g1 as FG
        import gen_wide as GW
        import harness27 as H27
        import precise_fit as PF
        import search_g1 as SG
        import synthetic28 as SY
        import sympy as sp
        from scipy.integrate import solve_ivp
        equiv, dt = equivalent_to_truth(rec, eq, cand["keys"])
        if equiv:
            return [], "equivalent to the true equation"
        exprs, xs = hindsight_exprs(rec, eq, cand, sig, dt)
        d = len(exprs)
        name = f"hindsight-{rec['id']}-{eq}-{k}"

        class HSystem(DG.G1System):
            def __init__(self):
                self.name = name
                self._f, self._roll = CA.build_true(exprs)
                self.kind, self.ic, self.positive = "transient", np.array(rec["desc"]["ic"], float), False
                self.d = d
                self.T = SY.own_timescale(self.f, self.ic)
                self.dt = self.T / H27.STEPS
        t0 = time.time()
        with np.errstate(all="ignore"):
            system = HSystem()
            ref = GW.wide_reference(system)
        if ref.refine > SY.MAX_REFINE or ref.nsub > SY.MAX_NSUB or time.time() - t0 > SY.MAX_BUILD_SECONDS:
            return [], "the generator's cost rules"
        allx = np.concatenate([ref.learn_trajs.reshape(-1, d), ref.held_trajs.reshape(-1, d)])
        if not np.all(np.isfinite(allx)) or np.abs(allx).max() > 100 * np.abs(rec["desc"]["ic"]).max():
            return [], "unbounded recordings"
        b8 = np.asarray(H27.bursts_from(ref, 1, 8))
        f_ = sp.lambdify(xs, exprs, "numpy")
        ftrue = lambda x: np.array([float(v) for v in f_(*x)])
        import zlib
        starts = GW.make_starts(b8, zlib.crc32(f"{rec['id']}|{eq}|{k}".encode()))
        Thor = GW.HORIZON * SY.own_timescale(lambda x: np.atleast_2d(ftrue(np.ravel(x))), np.asarray(rec["desc"]["ic"], float), factor=1.0)
        scale = max(float(np.abs(b8).max()), 1e-12)
        if not all(GW.bounded_runs(ftrue, starts, Thor, scale)):
            return [], "blows up from a test start"
        truth = truth_of(rec)
        hstruct = [list(cand["keys"]) if j == eq else truth[j] for j in range(d)]
        ctx = SG.system_context(b8, seed=1)
        fitter = FG.make_fitter(ctx, seed=1)
        sig2 = np.asarray(ctx["view"]["sig"], float)
        models = []
        for j, keys in enumerate(hstruct):
            nd = FG.evaluate_structure(tuple(keys), ctx, j, fitter)
            if not nd["exact"]:
                return [], "unjudgeable: fails the recordings"
            models.append((nd["terms"], np.asarray(nd["coefs"], float)))
        tpe = [[(tm.key, tuple(tm.theta)) for tm in terms] for terms, _ in models]
        _, _, _, _, pm, pp = PF.precise(tpe, [c for _, c in models], b8, sig2, float(ref.sys.dt))
        fref = lambda x: pm.rhs(np.asarray(x, float)[None, :], pp)[0]
        rel = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300))
        one = max(rel(fref(x), ftrue(x)) for x in starts)
        lo, hi = b8.reshape(-1, d).min(0), b8.reshape(-1, d).max(0)
        c_, h_ = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6)
        keep = (lo > 0) | (hi < 0)
        dr = np.random.default_rng(0)
        pts = [lo + (hi - lo) * dr.random(d) for _ in range(1000)]
        pts += [c_ + np.where(keep, np.sign(c_), dr.choice([-1.0, 1.0], d)) * h_ * dr.uniform(1.0, 2.0, d) for _ in range(1000)]
        dense = max(rel(fref(x), ftrue(x)) for x in pts if np.all(np.isfinite(ftrue(x))))
        tt = np.linspace(0, Thor, 200)
        roll = 0.0
        for x0 in starts:
            a = solve_ivp(lambda _t, x: ftrue(x), (0, Thor), x0, method="DOP853", rtol=1e-13, atol=1e-14 * scale, t_eval=tt)
            b = solve_ivp(lambda _t, x: fref(x), (0, Thor), x0, method="DOP853", rtol=1e-13, atol=1e-14 * scale, t_eval=tt)
            if not (a.success and b.success) or a.y.shape != b.y.shape:
                return [], "unjudgeable: the reference's rollout fails"
            roll = max(roll, float(np.abs(a.y - b.y).max() / (np.abs(a.y).max() + 1e-300)))
        if not (one <= 1e-6 and dense <= 1e-6 and roll <= 1e-6 and 30 * max(one, dense) <= 1e-8 and max(30 * roll, 1e-9) <= 1e-5):
            return [], "unjudgeable: the reference misses the bars"
        return DR.make_examples(b8, hstruct, seed=20_000 + k), "usable"
    except Cap:
        return [], "timed out"
    except Exception as ex:
        return [], f"rejected: {type(ex).__name__}"
    finally:
        signal.alarm(0)


def piece_types(keys, eq, d):
    import dream_g2 as DR
    import ladder as LD
    return {LD.piece_of(DR.role_key(k, eq, d), d) or LD.OTHER for k in keys}


def select(entries, n, rng):
    """entries: (system id, eq, cand, d); piece-balanced choice of up to n distinct candidates, in order of choice."""
    def sig_of(e):
        sid, eq, c, _ = e
        r6 = lambda v: float(f"{v:.6g}")
        return (sid, eq, tuple(sorted(c["keys"])), tuple(r6(v) for v in c["coefs"]), tuple(r6(v) for t in c["thetas"] for v in t))
    by_type = {}
    for i, e in enumerate(entries):
        for t in piece_types(e[2]["keys"], e[1], e[3]):
            by_type.setdefault(t, []).append(i)
    chosen, seen, used = [], set(), set()
    types = sorted(by_type, key=str)
    while len(chosen) < n and types:
        t = types[int(rng.integers(len(types)))]
        cand = [i for i in by_type[t] if i not in used]
        if not cand:
            types.remove(t)
            continue
        i = cand[int(rng.integers(len(cand)))]
        used.add(i)
        s = sig_of(entries[i])
        if s in seen:
            continue
        seen.add(s)
        chosen.append(i)
    return chosen
