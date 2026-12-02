"""Showcase pages of the re-climb (owner, 2 Dec, side task for slides): plot pages that explain themselves and show the
range of systems solved. Same plots as plot_reclimb.py; above them, the level and the pieces the system uses, the true
equations and the found ones in readable math (constants to 4 significant figures), the found ones simplified when the
search wrote them differently, and the verdict with its deciding numbers. A markdown table holds the same equations
with full-precision constants.

Cases (a fixed seed; no hand-picking): solved: 3 at 2 variables and 3 at 3 variables (3 different levels each), 3 at
4 variables (q41r); 2 look-alikes, one that drifts in the rollouts and one that fails only the one-step check (20 starts
or 2,000 states); and the owner's two oscillating cases, e12r-s1-test-6 (solved) and q23r-s2-test-9 (look-alike).
The found equations come from the same refit the check makes (the reference first, then the found structure, with the
same fitter and seed), so they are the equations the verdict judged.
Usage: showcase_reclimb.py <workers> <out.pdf> <out.md>"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402
import plot_reclimb as PR                                        # noqa: E402

PIECES = {1: "x", 2: "x·y", 3: "x²", 4: "x³", 5: "1/(K+x)", 6: "x/(K+x)", 7: "1/(K+x²)", 8: "x/(K+x²)", 9: "constant",
          10: "Hill x²/(K+x²)", None: "other"}
D_OF = {"cL5s": 2, "cL6s": 2, "cL7s": 2, "a1wr": 2, "a2r": 2, "p8r": 2, "p10r": 2, "q23r": 2,
        "br": 3, "cr": 3, "e12r": 3, "q31r": 3, "q33gr": 3, "q41r": 4}
SPECIAL = {"e12r-s1-test-6": ("e12r", "solved"), "q23r-s2-test-9": ("q23r", "look-alike")}


def row_of(rung, arm, s, rnd, sid):
    p = LD.OUT / rung / f"{arm}-s{s}" / f"r{rnd}_rollout.json"
    return next((r for r in (json.loads(p.read_text()) if p.exists() else []) if r["id"] == sid and r.get("tag") not in (None, "reference")), None)


def choose():
    rng = np.random.default_rng(LD.stable("showcase", "2 Dec"))
    pools = {r: PR.pools(r) for r in D_OF}
    chosen = []
    for d, n_lv in ((2, 3), (3, 3)):
        levels = [r for r in D_OF if D_OF[r] == d]
        for r in [levels[int(i)] for i in rng.choice(len(levels), n_lv, replace=False)]:
            cand = [p for p in pools[r] if p[0] == "solved" and p[4] not in SPECIAL]
            chosen.append((r, cand[int(rng.integers(len(cand)))], "solved"))
    cand = [p for p in pools["q41r"] if p[0] == "solved"]
    seen = set()
    for i in rng.permutation(len(cand)):
        if cand[int(i)][4] not in seen:
            seen.add(cand[int(i)][4])
            chosen.append(("q41r", cand[int(i)], "solved"))
        if len(seen) == 3:
            break
    drifts, one_step = [], []
    for r in D_OF:
        for p in pools[r]:
            if p[0] != "look-alike" or p[4] in SPECIAL:
                continue
            row = row_of(r, p[1], p[2], p[3], p[4])
            if row is None or not row["recordings_exact"]:
                continue
            if row["rollout_max"] is not None and row["rollout_max"] > row["bar_rollout"]:
                drifts.append((r, p))
            elif row["one_step_max"] > row["bar_one_step"] or (row.get("one_step_dense_max") or 0) > row["bar_one_step_dense"]:
                one_step.append((r, p))
    for pool, tag in ((drifts, "look-alike: drifts"), (one_step, "look-alike: fails only the one-step check")):
        r, p = pool[int(rng.integers(len(pool)))]
        chosen.append((r, p, tag))
    for sid, (r, kind) in SPECIAL.items():
        cand = [p for p in pools[r] if p[4] == sid and p[0] == kind]
        chosen.append((r, cand[int(rng.integers(len(cand)))], kind + " (owner's oscillating case)"))
    return chosen


def normalize(term, xs):
    """A rational term with its denominator's leading coefficient set to 1 (the highest-degree term whose coefficient is
    not negligible, above 1e-8 of the largest), so found constants read like the true ones."""
    import sympy as sp
    num, den = sp.fraction(sp.together(term))
    if not (den.free_symbols & set(xs)):
        return sp.expand(term)
    try:
        P = sp.Poly(sp.expand(den), *xs)
    except sp.PolynomialError:                                   # e.g. a fitted non-integer exponent: left as it is
        return term
    terms = sorted(P.terms(), key=lambda t: -sum(t[0]))
    mx = max(abs(float(c)) for _, c in terms)
    lc = next(float(c) for _, c in terms if abs(float(c)) >= 1e-8 * mx)
    return sp.expand(num / lc) / sp.expand(den / lc)


def normalize_all(expr, xs):
    import sympy as sp
    return sp.Add(*[normalize(t, xs) for t in sp.Add.make_args(sp.expand(expr, power_exp=False, log=False, mul=False))])


def fmt(expr, digits):
    """Readable math: x1..xd, constants to `digits` significant figures, ² ³, a middle dot for products."""
    import sympy as sp
    e = expr.replace(lambda u: u.is_Pow and u.exp.is_Float and float(u.exp) == round(float(u.exp)),
                     lambda u: sp.Pow(u.base, sp.Integer(int(round(float(u.exp))))))     # a snapped exponent: 2.0 -> 2
    e = e.xreplace({f: (sp.Integer(int(round(float(f)))) if abs(abs(float(f)) - 1) < 1e-12 else sp.Float(f, digits))
                    for f in e.atoms(sp.Float)})
    s = sp.sstr(e)
    for a, b in (("**2", "²"), ("**3", "³"), ("**4", "⁴"), ("*", "·")):
        s = s.replace(a, b)
    return s


def equations_job(args):
    """Trajectories (plot_reclimb's case) and the symbolic true, found and simplified equations."""
    rung, entry, tag = args
    import warnings
    warnings.filterwarnings("ignore")
    import sympy as sp
    import torch
    torch.set_num_threads(1)
    import domains_g1 as DG
    import dream_g2 as DR
    import fitter_g1 as FG
    import gen_wide as GW
    import language_g1 as LG
    import precise_fit as PF
    import search_g1 as SG
    case = PR.case_job((rung, entry))
    kind, arm, s, rnd, sid, sol = entry
    rec = {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{rung}-s{s}.json").read_text())["test"]}[sid]
    desc, d = rec["desc"], rec["desc"]["d"]
    dt = float(GW.rebuild_wide(desc).ref.sys.dt)
    x0s = sp.symbols(" ".join(f"x{j}" for j in range(d)))
    xs = sp.symbols(" ".join(f"x{j + 1}" for j in range(d)))
    true_eqs = [normalize_all(sp.sympify(e).xreplace(dict(zip(x0s, xs))), xs) for e in DG.numeric_rhs(desc)]
    truth = [e["keys"] if isinstance(e, dict) else e for e in rec["structure"]]
    ctx = SG.system_context(np.array(rec["bursts"]), seed=s)
    fitter = FG.make_fitter(ctx, seed=s)
    sig = np.asarray(ctx["view"]["sig"], float)
    X = LG.variables(4)[:d]
    K = [sp.Symbol(f"K{a}", real=True) for a in range(3)]

    def symbolic(keys_per_eq):
        models = []
        for i, keys in enumerate(keys_per_eq):
            nd = FG.evaluate_structure(tuple(keys), ctx, i, fitter)
            if not nd["exact"]:
                return None
            models.append((nd["terms"], np.asarray(nd["coefs"], float)))
        tpe = [[(t.key, tuple(t.theta)) for t in terms] for terms, _ in models]
        _, _, _, _, pm, pp = PF.precise(tpe, [c for _, c in models], rec["bursts"], sig, dt)
        out = []
        for i, ((c, th), eq) in enumerate(zip(pm.unpack(pp), tpe)):
            terms = []
            for ck, t, (key, _) in zip(c, th, eq):
                e = LG.expr_of(key).xreplace({X[j]: xs[j] / sig[j] for j in range(d)})
                e = e.xreplace({K[a]: sp.Float(float(v)) for a, v in enumerate(t)})
                terms.append(normalize(sp.cancel(sp.Float(float(sig[i] / dt * ck)) * e), xs))
            out.append(terms)
        return out
    ref_terms = symbolic(truth)                                  # the reference first, as the check does
    found_terms = symbolic(sol) if sol and all(sol) and not kind == "miss" else None
    pieces = sorted({LD.piece_of(DR.role_key(k, i, d), d) for i, eq in enumerate(truth) for k in eq}, key=lambda v: (v is None, v or 0))
    same = [sorted(a or []) == sorted(b) for a, b in zip(sol or [], truth)]
    found, simplified = [], []
    for i in range(d):
        if found_terms is None:
            found.append(None)
            simplified.append(None)
            continue
        f = sp.Add(*found_terms[i])
        found.append(f)
        simp = normalize(sp.cancel(sp.together(f)), xs)
        simplified.append(None if same[i] else simp)
    return {"case": case, "tag": tag, "rung": rung, "id": sid, "arm": arm, "seed": s, "round": rnd, "d": d,
            "pieces": [PIECES.get(p, "other") for p in pieces], "true": [str(e) for e in true_eqs],
            "found": [None if f is None else str(f) for f in found], "simplified": [None if f is None else str(f) for f in simplified],
            "same_terms": same, "row": row_of(rung, arm, s, rnd, sid)}


def page(pdf, c):
    import matplotlib.pyplot as plt
    import sympy as sp
    case, d = c["case"], c["d"]
    runs = case["runs"]
    fig = plt.figure(figsize=(11, 12.5))
    row = c["row"] or {}
    num = lambda v: "–" if v is None else ("blows up" if v == float("inf") else f"{v:.1e}")
    if c["tag"].startswith("solved"):
        verdict = "SOLVED"
    elif row:
        verdict = "NOT SOLVED (look-alike: exact on the recordings, fails " + (
            "the rollouts)" if row["rollout_max"] is None or row["rollout_max"] > row["bar_rollout"] else "the one-step check)")
    else:
        verdict = "NOT SOLVED"
    head = [f"Level {c['rung']}  ·  held-out system {c['id']}  ·  {c['d']} variables  ·  found by the {PR.ARMS[c['arm']]} arm, seed {c['seed']}, round {c['round']}",
            "Pieces in the true system: " + ", ".join(c["pieces"]), "", "True equations:"]
    S = lambda s_: sp.sympify(s_)
    head += [f"   dx{i + 1}/dt = {fmt(S(e), 4)}" for i, e in enumerate(c["true"])]
    head += ["", "Found equations (refitted from the recordings, as the check judged them):"]
    for i, f in enumerate(c["found"]):
        if f is None:
            head.append(f"   dx{i + 1}/dt = (no exact structure found)")
            continue
        mark = "" if c["same_terms"][i] else "   [different terms from the truth]"
        head.append(f"   dx{i + 1}/dt = {fmt(S(f), 4)}{mark}")
        if c["simplified"][i] is not None and fmt(S(c["simplified"][i]), 4) != fmt(S(f), 4):
            head.append(f"      simplified: {fmt(S(c['simplified'][i]), 4)}")
    if row:
        head += ["", f"Verdict: {verdict}.  One step {num(row['one_step_max'])} (bar {num(row['bar_one_step'])}); 2,000 states "
                     f"{num(row.get('one_step_dense_max'))} (bar {num(row['bar_one_step_dense'])}); rollouts {num(row['rollout_max'])} "
                     f"(bar {num(row['bar_rollout'])}); the true equation refitted to the same recordings: rollouts {num(row['ref_rollout_max'])}.",
             "(Errors are relative, against the exact true system; each bar is max(30 x the true equation refitted to the same recordings, "
             "1e-12 one step / 1e-9 rollouts). Solved = every bar met and every recording check passed.)"]
    text = "\n".join(head)
    fig.text(0.02, 0.985, text, va="top", ha="left", fontsize=8.6, family="DejaVu Sans", wrap=True)
    n_lines = len(head)
    top = 0.985 - 0.0155 * n_lines - 0.02
    gs = fig.add_gridspec(d + 1, 6, left=0.06, right=0.99, bottom=0.06, top=top, hspace=0.35, wspace=0.3)
    bar = row.get("bar_rollout") or 1e-9
    for k, r in enumerate(runs):
        tt = case["t"]
        for v in range(d):
            ax = fig.add_subplot(gs[v, k])
            ax.axhspan(case["lo"][v], case["hi"][v], color="#BBBBBB", alpha=0.35, lw=0)
            if r["true"] is not None:
                ax.plot(tt, r["true"][v], color=PR.C_TRUE, lw=1.6, rasterized=True)
            if r["ref"] is not None:
                ax.plot(tt, r["ref"][v], color=PR.C_REF, lw=1.1, ls=(0, (1, 1.5)), rasterized=True)
            if r["found"] is not None:
                ax.plot(tt, r["found"][v], color=PR.C_FOUND, lw=1.1, ls=(0, (4, 2)), rasterized=True)
            ax.tick_params(labelsize=6)
            if k == 0:
                ax.set_ylabel(f"x{v + 1}", fontsize=8)
            if v == 0:
                ax.set_title(("inside" if r["inside"] else "outside (1.5–2x)") + f" start {k % 3 + 1}", fontsize=7.5)
            ax.set_xticklabels([])
        ax = fig.add_subplot(gs[d, k])
        yt = r["true"]
        if yt is not None:
            den = np.nanmax(np.abs(yt)) + 1e-300
            for key, col, ls_ in (("ref", PR.C_REF, (0, (1, 1.5))), ("found", PR.C_FOUND, (0, (4, 2)))):
                if r[key] is not None:
                    gap = np.nanmax(np.abs(r[key] - yt), 0) / den
                    ax.semilogy(tt, np.maximum(gap, 1e-17), color=col, lw=1.1, ls=ls_, rasterized=True)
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


def table(cases):
    import sympy as sp
    full = lambda s_: fmt(sp.sympify(s_), 17)
    lines = ["# Showcase: re-climb held-out systems, true and found equations", "",
             "Full-precision constants (17 significant figures). The plots are in `docs/figures/showcase_equations.pdf`; "
             "made by `experiments/accumulating_learner/showcase_reclimb.py` (cases chosen at random with a fixed seed within "
             "the owner's groups, plus the owner's two oscillating cases). Found equations: refitted from the recordings "
             "exactly as the check judged them.", ""]
    for c in cases:
        row = c["row"] or {}
        lines += [f"## {c['rung']} · {c['id']} · {c['tag']}", "",
                  f"{c['d']} variables; found by the {PR.ARMS[c['arm']]} arm, seed {c['seed']}, round {c['round']}; pieces: "
                  f"{', '.join(c['pieces'])}." + (f" Check: one step {row['one_step_max']:.3e} (bar {row['bar_one_step']:.3e}), 2,000 states "
                  f"{row['one_step_dense_max']:.3e} (bar {row['bar_one_step_dense']:.3e}), rollouts {row['rollout_max']:.3e} "
                  f"(bar {row['bar_rollout']:.3e}); passes: {row['passes']}." if row else ""), "",
                  "| | True | Found | Found, simplified (if the terms differ) |", "|---|---|---|---|"]
        for i in range(c["d"]):
            f = c["found"][i]
            sm = c["simplified"][i]
            lines.append(f"| dx{i + 1}/dt | `{full(c['true'][i])}` | {'`' + full(f) + '`' if f else '(none)'} | "
                         f"{'`' + full(sm) + '`' if sm else ''} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    import matplotlib
    matplotlib.use("Agg")
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from matplotlib.backends.backend_pdf import PdfPages
    workers, out_pdf, out_md = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    chosen = choose()
    print("\n".join(f"{r} {p[4]} {p[1]}-s{p[2]} r{p[3]}: {t}" for r, p, t in chosen), flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        cases = list(ex.map(equations_job, chosen))
    with PdfPages(out_pdf) as pdf:
        for c in cases:
            page(pdf, c)
    out_md.write_text(table(cases))
    print(f"wrote {out_pdf} ({out_pdf.stat().st_size / 2 ** 20:.1f} MB, {len(cases)} pages) and {out_md}")


if __name__ == "__main__":
    main()
