"""q43r trajectory plots in the owner's standing format (6 Dec, CLAUDE.md, Reporting: every plot page shows the true
equations and the found equations at the top; for look-alikes, the starting states where they fail worst).

Same 20 held-out cases as plot_q43r.py (fixed seed per arm: 2 solved, 1 look-alike, 1 miss for each of the five arms).
Each page: level, system, arm, seed, round; the true equations and the found equations with their fitted constants
(the found law refitted from the recordings as the check refits it; a refit that does not match the recordings is drawn
and labelled as such, never left out); the verdict with its numbers; then trajectories and the gap from the true
trajectory. Starts: solved cases and misses use 3 inside and 3 outside starts drawn with a fixed seed; look-alikes show
their 3 worst starts (largest rollout gap among the 20 test starts) and 3 of the usual draw. A miss shows the found
structures of the equations it did solve and marks the others. Usage: plot_q43r_v2.py <workers> <out.pdf>"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import plot_q43r as PQ                                           # noqa: E402
import plot_reclimb as PR                                        # noqa: E402
import showcase_reclimb as SR                                    # noqa: E402

LD = PR.LD
RUNG = "q43r"
NPTS = PR.NPTS


def case_job(args):
    rung, (kind, arm, s, rnd, sid, sol) = args
    import warnings
    warnings.filterwarnings("ignore")
    import sympy as sp
    import torch
    torch.set_num_threads(1)
    from scipy.integrate import solve_ivp
    import domains_g1 as DG
    import dream_g2 as DR
    import fitter_g1 as FG
    import gen_wide as GW
    import language_g1 as LG
    import precise_fit as PF
    import rollout_check as RC
    import search_g1 as SG
    rec = {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{rung}-s{s}.json").read_text())["test"]}[sid]
    desc, d = rec["desc"], rec["desc"]["d"]
    dt = float(GW.rebuild_wide(desc).ref.sys.dt)
    x0s = sp.symbols(" ".join(f"x{j}" for j in range(d)))
    xs = sp.symbols(" ".join(f"x{j + 1}" for j in range(d)))
    f_ = sp.lambdify(x0s, DG.numeric_rhs(desc), "numpy")
    ftrue = lambda x: np.array([float(v) for v in f_(*x)])
    true_eqs = [SR.normalize_all(sp.sympify(e).xreplace(dict(zip(x0s, xs))), xs) for e in DG.numeric_rhs(desc)]
    truth = [e["keys"] if isinstance(e, dict) else e for e in rec["structure"]]
    ctx = SG.system_context(np.array(rec["bursts"]), seed=s)
    fitter = FG.make_fitter(ctx, seed=s)
    sig = np.asarray(ctx["view"]["sig"], float)
    X = LG.variables(4)[:d]
    K = [sp.Symbol(f"K{a}", real=True) for a in range(3)]

    def to_sym(i, terms_consts, coefs):
        out = []
        for (key, theta), ck in zip(terms_consts, coefs):
            e = LG.expr_of(key).xreplace({X[j]: xs[j] / sig[j] for j in range(d)})
            e = e.xreplace({K[a]: sp.Float(float(v)) for a, v in enumerate(theta)})
            out.append(SR.normalize(sp.cancel(sp.Float(float(sig[i] / dt * ck)) * e), xs))
        return sp.Add(*out) if out else sp.Integer(0)

    def fit(keys_per_eq):
        """As the check: each equation refitted (rollout_check.refit: evaluate_structure with the owner's retry rule of
        8 Dec); if every one matches the recordings, the joint precision (shooting) fit; else the per-equation refits as
        they are (flagged)."""
        nds = [RC.refit(k, ctx, i, fitter, s) if k else None for i, k in enumerate(keys_per_eq)]
        exact = [bool(n and n["exact"]) for n in nds]
        if all(n is not None for n in nds) and all(exact):
            tpe = [[(t.key, tuple(t.theta)) for t in n["terms"]] for n in nds]
            _, _, _, _, pm, pp = PF.precise(tpe, [np.asarray(n["coefs"], float) for n in nds], rec["bursts"], sig, dt)
            rhs = lambda x: pm.rhs(np.asarray(x, float)[None, :], pp)[0]
            syms = [to_sym(i, list(zip([k for k, _ in eq], th)), c) for i, ((c, th), eq) in enumerate(zip(pm.unpack(pp), tpe))]
            return rhs, syms, exact
        syms = []
        for i, n in enumerate(nds):
            if n is None or n["coefs"] is None:
                syms.append(None)
            else:
                syms.append(to_sym(i, [(t.key, t.theta) for t in n["terms"]], np.asarray(n["coefs"], float)))
        if all(n is not None and n["coefs"] is not None for n in nds):
            def rhs(x):
                W = torch.tensor((np.asarray(x, float) / sig)[None, :])
                v = []
                for i, n in enumerate(nds):
                    with torch.no_grad():
                        phi = np.array([float(FG.value(t, W)[0]) for t in n["terms"]])
                    v.append(sig[i] * float(phi @ np.asarray(n["coefs"], float)) / dt)
                return np.array(v)
            return rhs, syms, exact
        return None, syms, exact

    fref, _, _ = fit(truth)                                       # the reference first, as the check does
    sol_eq = [list(e) if e else None for e in (sol or [None] * d)]
    ffound, found_syms, found_exact = fit(sol_eq)
    starts = np.asarray(rec["test_starts"], float)
    T = float(rec["horizon"])
    tt = np.linspace(0, T, NPTS)
    B = np.asarray(rec["bursts"], float).reshape(-1, d)
    scale = max(float(np.abs(B).max()), 1e-12)

    def run(f, x0):
        if f is None:
            return None
        n = [0]

        def g(t, x):
            n[0] += 1
            if n[0] > 200_000:
                raise RuntimeError("too many calls")
            return f(x)
        try:
            y = solve_ivp(g, (0, T), x0, method="DOP853", rtol=1e-13, atol=1e-14 * scale, t_eval=tt).y
            if y.shape[1] < NPTS:
                y = np.concatenate([y, np.full((d, NPTS - y.shape[1]), np.nan)], 1)
            return y
        except Exception:
            return None

    def gap(yf, yt):
        if yf is None or yt is None:
            return float("inf")
        g_ = np.nanmax(np.abs(yf - yt)) / (np.nanmax(np.abs(yt)) + 1e-300)
        return float(g_) if np.isfinite(g_) and not np.isnan(yf).any() else float("inf")
    rs = np.random.default_rng(LD.stable(sid, "plot starts"))
    std = list(rs.choice(10, 3, replace=False)) + list(10 + rs.choice(10, 3, replace=False))
    labels = {}
    if kind == "look-alike" and ffound is not None:
        truth_runs = {j: run(ftrue, starts[j]) for j in range(len(starts))}
        gaps = {j: gap(run(ffound, starts[j]), truth_runs[j]) for j in range(len(starts))}
        worst = sorted(gaps, key=lambda j: -gaps[j])[:3]
        rest = [j for j in std if j not in worst][:3]
        pick_ = worst + rest
        for r_, j in enumerate(worst):
            labels[j] = f"worst {r_ + 1} ({'inside' if j < 10 else 'outside'})"
    else:
        pick_ = std
    runs = []
    for j in pick_:
        x0 = starts[j]
        runs.append({"inside": j < 10, "label": labels.get(j, "inside" if j < 10 else "outside (1.5-2x)"),
                     "true": run(ftrue, x0), "found": run(ffound, x0), "ref": run(fref, x0)})
    pieces = sorted({LD.piece_of(DR.role_key(k, i, d), d) for i, eq in enumerate(truth) for k in eq}, key=lambda v: (v is None, v or 0))
    same = [bool(a) and sorted(a) == sorted(b) for a, b in zip(sol_eq, truth)]
    return {"case": {"t": tt, "lo": B.min(0), "hi": B.max(0), "runs": runs}, "kind": kind, "rung": rung, "id": sid,
            "arm": arm, "seed": s, "round": rnd, "d": d, "pieces": [SR.PIECES.get(p, "other") for p in pieces],
            "true": [str(e) for e in true_eqs], "found": [None if f is None else str(f) for f in found_syms],
            "found_given": [e is not None for e in sol_eq], "found_exact": found_exact, "same_terms": same,
            "row": SR.row_of(rung, arm, s, rnd, sid)}


def page(pdf, c):
    import matplotlib.pyplot as plt
    import sympy as sp
    case, d, row = c["case"], c["d"], c["row"] or {}
    runs = case["runs"]
    fig = plt.figure(figsize=(11, 13))
    num = lambda v: "-" if v is None else ("blows up" if v == float("inf") else f"{v:.1e}")
    if c["kind"] == "solved":
        verdict = "SOLVED"
    elif c["kind"] == "look-alike":
        fails = []
        if row.get("recordings_exact") is False:
            fails.append("the refit does not match the recordings")
        if row.get("one_step_max") is not None and row["one_step_max"] > row.get("bar_one_step", 0):
            fails.append("one step at the 20 starts")
        if row.get("one_step_dense_max") is not None and row["one_step_dense_max"] > row.get("bar_one_step_dense", 0):
            fails.append("one step at the 2,000 states")
        if row.get("rollout_max") is None or row["rollout_max"] > row.get("bar_rollout", 0):
            fails.append("the rollouts")
        verdict = "NOT SOLVED (look-alike: exact on the recordings in the search; fails " + "; ".join(fails) + ")"
    else:
        verdict = "NOT SOLVED (miss: no exact structure for " + ", ".join(
            f"dx{i + 1}/dt" for i, g in enumerate(c["found_given"]) if not g) + ")"
    arm_name = {"blend": "blend", "net": "network", "fresh": "fresh", "hind": "hindsight", "match": "matched"}[c["arm"]]
    head = [f"Level {c['rung']}  -  held-out system {c['id']}  -  {d} variables  -  {arm_name} arm, seed {c['seed']}, round {c['round']}",
            "Pieces in the true system: " + ", ".join(c["pieces"]), "", "True equations:"]
    S = lambda s_: sp.sympify(s_)
    head += [f"   dx{i + 1}/dt = {SR.fmt(S(e), 4)}" for i, e in enumerate(c["true"])]
    head += ["", "Found equations (refitted from the recordings, as the check refits them):"]
    for i, f in enumerate(c["found"]):
        if not c["found_given"][i]:
            head.append(f"   dx{i + 1}/dt = (no exact structure found)")
            continue
        notes = [] if c["same_terms"][i] else ["different terms from the truth"]
        if not c["found_exact"][i]:
            notes.append("this refit does NOT match the recordings")
        head.append(f"   dx{i + 1}/dt = {SR.fmt(S(f), 4) if f else '(refit failed)'}" + (f"   [{'; '.join(notes)}]" if notes else ""))
    if row:
        head += ["", f"Verdict: {verdict}.", f"   One step {num(row.get('one_step_max'))} (bar {num(row.get('bar_one_step'))}); 2,000 states "
                 f"{num(row.get('one_step_dense_max'))} (bar {num(row.get('bar_one_step_dense'))}); rollouts {num(row.get('rollout_max'))} "
                 f"(bar {num(row.get('bar_rollout'))}); the true equation refitted to the same recordings: one step "
                 f"{num(row.get('ref_one_step_max'))}, rollouts {num(row.get('ref_rollout_max'))}.",
                 "   (Relative errors against the exact true system; each bar is max(30 x the true equation refitted to the same "
                 "recordings, 1e-12 one step / 1e-9 rollouts).)"]
    else:
        head += ["", f"Verdict: {verdict}."]
    if c["kind"] == "look-alike":
        head.append("   Columns 1-3: the look-alike's worst starts (largest rollout gap of the 20 test starts); columns 4-6: the usual draw.")
    fig.text(0.02, 0.988, "\n".join(head), va="top", ha="left", fontsize=8.2, family="DejaVu Sans", wrap=True)
    top = 0.988 - 0.0148 * len(head) - 0.02
    gs = fig.add_gridspec(d + 1, 6, left=0.06, right=0.99, bottom=0.06, top=top, hspace=0.35, wspace=0.3)
    bar = row.get("bar_rollout") or 1e-9
    for k, r in enumerate(runs):
        tt = case["t"]
        for v in range(d):
            ax = fig.add_subplot(gs[v, k])
            ax.axhspan(case["lo"][v], case["hi"][v], color="#BBBBBB", alpha=0.35, lw=0)
            for key, col, lw, ls_ in (("true", PR.C_TRUE, 1.6, "-"), ("ref", PR.C_REF, 1.1, (0, (1, 1.5))),
                                      ("found", PR.C_FOUND, 1.1, (0, (4, 2)))):
                if r[key] is not None:
                    ax.plot(tt, r[key][v], color=col, lw=lw, ls=ls_, rasterized=True)
            ax.tick_params(labelsize=6)
            if k == 0:
                ax.set_ylabel(f"x{v + 1}", fontsize=8)
            if v == 0:
                ax.set_title(r["label"], fontsize=7.2)
            ax.set_xticklabels([])
        ax = fig.add_subplot(gs[d, k])
        yt = r["true"]
        if yt is not None:
            den = np.nanmax(np.abs(yt)) + 1e-300
            for key, col, ls_ in (("ref", PR.C_REF, (0, (1, 1.5))), ("found", PR.C_FOUND, (0, (4, 2)))):
                if r[key] is not None:
                    ax.semilogy(tt, np.maximum(np.nanmax(np.abs(r[key] - yt), 0) / den, 1e-17), color=col, lw=1.1, ls=ls_, rasterized=True)
        ax.axhline(bar, color=PR.C_BAR, lw=1.0, ls="--")
        ax.set_ylim(1e-17, 1e1)
        ax.tick_params(labelsize=6)
        ax.set_xlabel("time", fontsize=7)
        if k == 0:
            ax.set_ylabel("gap from true", fontsize=8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=PR.C_TRUE, lw=1.6, label="true system"),
               Line2D([], [], color=PR.C_FOUND, lw=1.1, ls=(0, (4, 2)), label="found law, refitted"),
               Line2D([], [], color=PR.C_REF, lw=1.1, ls=(0, (1, 1.5)), label="true equation, refitted to the same recordings"),
               Patch(color="#BBBBBB", alpha=0.35, label="recorded range"),
               Line2D([], [], color=PR.C_BAR, lw=1.0, ls="--", label="rollout pass threshold")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    pdf.savefig(fig, dpi=110)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from matplotlib.backends.backend_pdf import PdfPages
    import pickle
    import matplotlib.pyplot as plt
    workers, out = int(sys.argv[1]), Path(sys.argv[2])
    cache = LD.G2H / "plot_q43r_v2_cases.pkl"
    if cache.exists():
        cases = pickle.loads(cache.read_bytes())
    else:
        entries = PQ.pick_per_arm()
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            cases = list(ex.map(case_job, [(RUNG, e) for e in entries]))
        cache.write_bytes(pickle.dumps(cases))
    PR.ARMS = PQ.ARMS5
    with PdfPages(out) as pdf:
        lines = ["q43r trajectory plots (redone 6 December 2026 in the standing format). Cases drawn at random with a fixed seed per arm.",
                 "Each page: true and found equations, the verdict with its numbers, then trajectories: true (black), found law refitted",
                 "(orange dashed), true equation refitted to the same recordings (blue dotted); recorded range shaded; bottom row: gap",
                 "from the true trajectory on a log scale, rollout pass threshold dashed red. Look-alikes: 3 worst starts first.", ""]
        for i, c in enumerate(cases):
            lines.append(f"page {i + 2}: {c['kind']:10s} {c['id']:20s} {c['arm']:6s} seed {c['seed']} round {c['round']}")
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.03, 0.97, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
        for c in cases:
            page(pdf, c)
    print(f"wrote {out} ({out.stat().st_size / 2 ** 20:.1f} MB, {len(cases) + 1} pages)")


if __name__ == "__main__":
    main()
