"""Trajectory plots of the re-climb (owner, 1 Dec, item 3): see the matches rather than take a summary.

Per re-climb level, held-out cases drawn at random with a fixed seed (no hand-picking) from every lineage's results:
4 judged solved (last round, distinct systems), up to 2 look-alikes (exact on the recordings, failing option B), up to
2 misses (no exact structure for some equation). For each case, from 3 new starting states inside the recorded range
and 3 outside it (1.5-2x its half-width; drawn with a fixed seed from the system's stored test starts), over the full
horizon (10 time constants): the true system, the found law refitted on the recordings (shooting fit, as the check
does) and the true structure refitted on the same recordings (the reference), each variable against time, with the
recorded range shaded; below, the gap from the true trajectory, max over variables of |x - x_true| divided by the
largest |x_true| on that trajectory, on a log scale, with the rollout pass threshold (max(30 x the reference's rollout
error, 1e-9)) marked. A miss has no found law to simulate: its page shows the truth and the reference. A last page
plots the training systems solved on the first search per level, learners against fresh.
Usage: plot_reclimb.py <workers> <out.pdf>"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

RUNGS = ["cL5s", "cL6s", "cL7s", "a1wr", "a2r", "br", "cr", "e12r", "p8r", "p10r", "q23r", "q31r", "q33gr", "q41r"]
PLOT_RUNGS = [r for r in os.environ.get("PLOT_RUNGS", "").split(",") if r] or RUNGS
ARMS = {"blend": "blend", "net": "network", "fresh": "fresh"}
NPTS = 240
C_TRUE, C_FOUND, C_REF, C_BAR = "#000000", "#E69F00", "#0072B2", "#D55E00"


def pools(rung):
    """Entries (kind, arm, seed, round, system id, solution) from every lineage of the rung."""
    out = []
    for arm in ARMS:
        for s in LD.SEEDS:
            lin = json.loads((LD.OUT / rung / f"{arm}-s{s}.json").read_text())
            last = lin["rounds"][-1]["round"]
            for R in lin["rounds"]:
                rp = LD.OUT / rung / f"{arm}-s{s}" / f"r{R['round']}_rollout.json"
                passes = {r["id"]: bool(r.get("passes")) for r in (json.loads(rp.read_text()) if rp.exists() else [])
                          if r.get("tag") not in (None, "reference")}
                for y in R["test"]:
                    sol = [e["solution"] for e in sorted(y["equations"], key=lambda e: int(e["eq"]))] if y["status"] == "done" else None
                    if passes.get(y["id"]):
                        kind = "solved" if R["round"] == last else None
                    elif y["status"] == "done" and all(e["first_exact"] is not None for e in y["equations"]):
                        kind = "look-alike"
                    else:
                        kind = "miss"
                    if kind:
                        out.append((kind, arm, s, R["round"], y["id"], sol))
    return out


def pick(rung):
    rng = np.random.default_rng(LD.stable(rung, "trajectory plots"))
    P = pools(rung)
    chosen = []
    for kind, n in (("solved", 4), ("look-alike", 2), ("miss", 2)):
        cand = [p for p in P if p[0] == kind]
        rng.shuffle(cand)
        seen = set()
        for p in cand:
            if p[4] in seen:
                continue
            seen.add(p[4])
            chosen.append(p)
            if len(seen) == n:
                break
    return chosen


def case_job(args):
    rung, (kind, arm, s, rnd, sid, sol) = args
    import warnings
    warnings.filterwarnings("ignore")
    import sympy as sp
    import torch
    torch.set_num_threads(1)
    from scipy.integrate import solve_ivp
    import domains_g1 as DG
    import fitter_g1 as FG
    import gen_wide as GW
    import precise_fit as PF
    import search_g1 as SG
    rec = {r["id"]: r for r in json.loads((LD.OUT / "gen" / f"{rung}-s{s}.json").read_text())["test"]}[sid]
    desc, d = rec["desc"], rec["desc"]["d"]
    dt = float(GW.rebuild_wide(desc).ref.sys.dt)
    xs = sp.symbols(" ".join(f"x{j}" for j in range(d)))
    f_ = sp.lambdify(xs, DG.numeric_rhs(desc), "numpy")
    ftrue = lambda x: np.array([float(v) for v in f_(*x)])
    ctx = SG.system_context(np.array(rec["bursts"]), seed=s)
    fitter = FG.make_fitter(ctx, seed=s)
    sig = np.asarray(ctx["view"]["sig"], float)

    def model(keys_per_eq):
        models = []
        for i, keys in enumerate(keys_per_eq):
            nd = FG.evaluate_structure(tuple(keys), ctx, i, fitter)
            if not nd["exact"]:
                return None
            models.append((nd["terms"], np.asarray(nd["coefs"], float)))
        tpe = [[(t.key, tuple(t.theta)) for t in terms] for terms, _ in models]
        _, _, _, _, pm, pp = PF.precise(tpe, [c for _, c in models], rec["bursts"], sig, dt)
        return lambda x: pm.rhs(np.asarray(x, float)[None, :], pp)[0]
    truth = [e["keys"] if isinstance(e, dict) else e for e in rec["structure"]]
    fref = model(truth)
    ffound = model(sol) if kind != "miss" and sol and all(sol) else None
    starts = np.asarray(rec["test_starts"], float)
    rs = np.random.default_rng(LD.stable(sid, "plot starts"))
    pick_ = list(rs.choice(10, 3, replace=False)) + list(10 + rs.choice(10, 3, replace=False))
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
            sol_ = solve_ivp(g, (0, T), x0, method="DOP853", rtol=1e-13, atol=1e-14 * scale, t_eval=tt)
            y = sol_.y
            if y.shape[1] < NPTS:                               # stopped early: pad with NaN
                y = np.concatenate([y, np.full((d, NPTS - y.shape[1]), np.nan)], 1)
            return y
        except Exception:
            return None
    runs = []
    for j in pick_:
        x0 = starts[j]
        runs.append({"inside": j < 10, "true": run(ftrue, x0), "found": run(ffound, x0), "ref": run(fref, x0)})
    roll = LD.OUT / rung / f"{arm}-s{s}" / f"r{rnd}_rollout.json"
    row = next((r for r in (json.loads(roll.read_text()) if roll.exists() else []) if r["id"] == sid and r.get("tag") not in (None, "reference")), None)
    keep = ("passes", "one_step_max", "bar_one_step", "one_step_dense_max", "bar_one_step_dense", "rollout_max", "bar_rollout",
            "ref_rollout_max", "ref_one_step_max")
    return {"rung": rung, "kind": kind, "arm": arm, "seed": s, "round": rnd, "id": sid, "d": d, "T": T, "t": tt,
            "lo": B.min(0), "hi": B.max(0), "runs": runs, "row": {k: row.get(k) for k in keep} if row else None,
            "found_keys": sol, "true_keys": truth}


def page(pdf, c):
    import matplotlib.pyplot as plt
    d, runs = c["d"], c["runs"]
    fig, axes = plt.subplots(d + 1, 6, figsize=(11, 8.5), sharex=True, squeeze=False)
    row = c["row"] or {}
    fmt = lambda v: "–" if v is None else f"{v:.1e}"
    verdict = ("solved" if row.get("passes") else "fails") if c["kind"] != "miss" else "miss (no exact structure for some equation)"
    head = (f"{c['rung']}  ·  {c['kind']}  ·  held-out {c['id']}  ·  {ARMS[c['arm']]} seed {c['seed']}, round {c['round']}  ·  "
            f"under option B: {verdict}")
    sub = (f"one step {fmt(row.get('one_step_max'))} (bar {fmt(row.get('bar_one_step'))}); 2,000 states {fmt(row.get('one_step_dense_max'))} "
           f"(bar {fmt(row.get('bar_one_step_dense'))}); rollout {fmt(row.get('rollout_max'))} (bar {fmt(row.get('bar_rollout'))}); "
           f"reference rollout {fmt(row.get('ref_rollout_max'))}") if row else "no check row (a miss is not checked)"
    fig.suptitle(head + "\n" + sub, fontsize=8.5, x=0.01, ha="left")
    bar = row.get("bar_rollout") or 1e-9
    for k, r in enumerate(runs):
        tt = c["t"]
        for v in range(d):
            ax = axes[v][k]
            ax.axhspan(c["lo"][v], c["hi"][v], color="#BBBBBB", alpha=0.35, lw=0)
            if r["true"] is not None:
                ax.plot(tt, r["true"][v], color=C_TRUE, lw=1.6, label="true", rasterized=True)
            if r["ref"] is not None:
                ax.plot(tt, r["ref"][v], color=C_REF, lw=1.1, ls=(0, (1, 1.5)), label="true, refitted", rasterized=True)
            if r["found"] is not None:
                ax.plot(tt, r["found"][v], color=C_FOUND, lw=1.1, ls=(0, (4, 2)), label="found, refitted", rasterized=True)
            ax.tick_params(labelsize=6)
            if k == 0:
                ax.set_ylabel(f"x{v + 1}", fontsize=8)
            if v == 0:
                ax.set_title(("inside" if r["inside"] else "outside (1.5–2x)") + f" start {k % 3 + 1}", fontsize=7.5)
        ax = axes[d][k]
        yt = r["true"]
        if yt is not None:
            den = np.nanmax(np.abs(yt)) + 1e-300
            for key, col, ls_ in (("ref", C_REF, (0, (1, 1.5))), ("found", C_FOUND, (0, (4, 2)))):
                if r[key] is not None:
                    gap = np.nanmax(np.abs(r[key] - yt), 0) / den
                    ax.semilogy(tt, np.maximum(gap, 1e-17), color=col, lw=1.1, ls=ls_, rasterized=True)
        ax.axhline(bar, color=C_BAR, lw=1.0, ls="--")
        ax.set_ylim(1e-17, 1e1)
        ax.tick_params(labelsize=6)
        ax.set_xlabel("time", fontsize=7)
        if k == 0:
            ax.set_ylabel("gap from true", fontsize=8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=C_TRUE, lw=1.6, label="true system"),
               Line2D([], [], color=C_FOUND, lw=1.1, ls=(0, (4, 2)), label="found law, refitted"),
               Line2D([], [], color=C_REF, lw=1.1, ls=(0, (1, 1.5)), label="true equation, refitted to the same recordings"),
               Patch(color="#BBBBBB", alpha=0.35, label="recorded range"),
               Line2D([], [], color=C_BAR, lw=1.0, ls="--", label="rollout pass threshold")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    pdf.savefig(fig, dpi=110)
    plt.close(fig)


def summary_page(pdf):
    import matplotlib.pyplot as plt
    fw = {}
    for rung in RUNGS:
        for arm in ARMS:
            v = []
            for s in LD.SEEDS:
                r = json.loads((LD.OUT / rung / f"{arm}-s{s}.json").read_text())
                v.append(sum(1 for y in r["rounds"][0]["wake"] if y.get("status") == "done"
                             and all(e["first_exact"] is not None for e in y["equations"])))
            fw[(rung, arm)] = v
    fig, ax = plt.subplots(figsize=(11, 8.5))
    x = np.arange(len(RUNGS))
    for k, (arm, col, lab) in enumerate((("blend", "#0072B2", "blend (learner)"), ("net", "#009E73", "network alone (learner)"),
                                         ("fresh", "#E69F00", "fresh network (no history)"))):
        m = [np.mean(fw[(r, arm)]) for r in RUNGS]
        ax.plot(x + (k - 1) * 0.12, m, color=col, lw=2, marker="o", ms=5, label=lab)
        for i, r in enumerate(RUNGS):
            ax.scatter([x[i] + (k - 1) * 0.12] * 3, fw[(r, arm)], color=col, s=10, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(RUNGS, fontsize=9)
    ax.set_ylim(-2, 52)
    ax.set_ylabel("training systems solved on the first search (of 50)", fontsize=10)
    ax.set_title("Re-climb: training systems solved on each level's first search, before any training on that level\n"
                 "(lines: mean of 3 seeds; dots: each seed)", fontsize=11)
    ax.grid(axis="y", color="#DDDDDD", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def contents_page(pdf, cases):
    import matplotlib.pyplot as plt
    lines = ["Re-climb trajectory plots (1 December 2026). Cases drawn at random with a fixed seed per level; no hand-picking.",
             "Each page: true (black), found law refitted (orange dashed), true equation refitted to the same recordings (blue dotted);",
             "recorded range shaded; bottom row: gap from the true trajectory on a log scale, rollout pass threshold dashed red.", ""]
    for c in cases:
        row = c["row"] or {}
        v = "miss" if c["kind"] == "miss" else ("solved" if row.get("passes") else "fails")
        lines.append(f"{c['rung']:6s} {c['kind']:10s} {c['id']:22s} {ARMS[c['arm']]:8s} seed {c['seed']} round {c['round']}: {v}")
    for start in range(0, len(lines), 62):
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.03, 0.97, "\n".join(lines[start:start + 62]), va="top", ha="left", family="monospace", fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from matplotlib.backends.backend_pdf import PdfPages
    workers, out = int(sys.argv[1]), Path(sys.argv[2])
    jobs = [(rung, p) for rung in PLOT_RUNGS for p in pick(rung)]
    print(f"{len(jobs)} cases: " + ", ".join(f"{r} {sum(1 for j in jobs if j[0] == r)}" for r in PLOT_RUNGS), flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        cases = list(ex.map(case_job, jobs))
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        contents_page(pdf, cases)
        summary_page(pdf)
        for c in cases:
            page(pdf, c)
    print(f"wrote {out} ({out.stat().st_size / 2 ** 20:.1f} MB, {len(cases) + 2} pages or more)")


if __name__ == "__main__":
    main()
