"""The made-up-systems control for the final exam (step g; design approved by the owner on 8 December 2026, research log
6 December, "Proposal: the final exam"). CLAUDE.md requires made-up systems as the control for any transfer claim.

A fresh network of the same architecture, trained for the same number of updates as the blend lineage of the same seed
over its whole history, stage by stage in the same order: curriculum levels 1-3 (2 variables, 1-2 terms per equation,
500 updates each), then every re-climb rung from cL5s to q43r (the rung's number of variables and terms per equation;
4,500 updates per round the blend lineage ran on that rung). Its experience is made-up systems only: each equation's
terms drawn from the whole vocabulary by the size prior (every term size equally likely, then every term of that size;
the made-up-systems control's rule since Stage 2a, dream_g2), constants, coefficients and starting states as the
ladder's generator draws them, simulated and turned into training examples exactly as practice problems are
(dream_g2.prescreen, domains_g1.build, dream_g2.make_examples). Per stage:
  - "solved" made-up systems: as many as the blend lineage solved in that stage (per seed); they play the part of its
    solved systems: replayed in every later training phase (weighted to 30% of the examples where the blend's were) and
    replayed in the exam, and their true structures make its library;
  - made-up practice problems: as many per training phase as the blend had (50 fantasies per curriculum level; 1,000
    own plus 1,000 teacher practice problems per re-climb round), drawn once per stage, shared by the three seeds and
    reused by the stage's training phases (as the ladder shared its teacher problems).
The control's state for the exam (ctrl_base/ctrl-s<seed>.state.json): its made-up solved systems (records and their
replay examples), its network, and its library (confidence blend, as the blend arm's): the same canonical forms and
library grammar as the blend's library, from its made-up systems' true structures (as many equations as the blend's).
Usage: exam_ctrl.py <workers> <plan|cost|build> (EXAM_SMOKE=1: tiny counts)"""

import json
import math
import os
import pickle
import sys
import threading
import time
from collections import Counter
from pathlib import Path

SMOKE = os.environ.get("EXAM_SMOKE") == "1"
os.environ.setdefault("G2H_RUN", "ladder")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder as LD                                              # noqa: E402

BASE = LD.G2H / ("exam_smoke" if SMOKE else "exam") / "ctrl_base"
SEEDS = (1, 2, 3) if not SMOKE else (1,)
CHAIN = ["cL5s", "cL6s", "cL7s", "a1wr", "a2r", "br", "cr", "e12r", "p8r", "p10r", "q23r", "q31r", "q33gr", "q41r", "q43r"]
_PROBS = {}
_LOCK = threading.Lock()


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ctrl: {msg}"
    print(line, flush=True)
    BASE.mkdir(parents=True, exist_ok=True)
    with _LOCK, open(BASE / "progress.log", "a") as f:
        f.write(line + "\n")


def stage_of(sid, s):
    for lv in (1, 2, 3):
        if sid.startswith(f"s{s}-L{lv}-"):
            return f"L{lv}"
    return sid.split("-s", 1)[0]


def plan(s):
    """The blend lineage's history for seed s, stage by stage: variables, terms per equation, training phases, updates
    per phase, practice problems per phase, solved systems, and whether replay was weighted to 30%."""
    import curriculum_check as CC
    import curriculum_pilot as CP
    st = json.loads((LD.OUT / "q43r" / f"blend-s{s}.state.json").read_text())
    solved = Counter(stage_of(sid, s) for sid in st["sols"])
    out = [{"stage": f"L{lv}", "d": 2, "terms": list(CC.TRAIN_TERMS), "learns": 1, "steps": CP.STEPS, "practice": CP.N_FANT,
            "solved": solved[f"L{lv}"], "weighted": False} for lv in (1, 2, 3)]
    for rung in CHAIN:
        R = LD.RUNGS[rung]
        rounds = len(json.loads((LD.OUT / rung / f"blend-s{s}.json").read_text())["rounds"])
        out.append({"stage": rung, "d": R["d"], "terms": list(R["terms"]), "learns": rounds, "steps": R["steps"],
                    "practice": R["own_dreams"] + R["rung_dreams"], "solved": solved[rung], "weighted": True})
    assert sum(solved.values()) == sum(x["solved"] for x in out), "a solved system outside the known stages"
    if SMOKE:
        out = [dict(x, practice=3, solved=min(x["solved"], 2), steps=10) for x in out[:2] + out[-1:]]
    return out


def madeup_draw(seed, order, probs, d, n_terms):
    """dream_g2.draw_fantasy (the made-up control's draw) with the stage's number of terms per equation."""
    import numpy as np
    import sympy as sp
    import torch
    import domains_g1 as DG
    import fitter_g1 as FG
    import language_g1 as LG
    rng = DG.rng_of(seed)
    Y, X = DG.Y4, LG.variables(4)
    params, rhs = {}, []
    ic = [float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.5)) for _ in range(d)]
    for i in range(d):
        n = int(rng.integers(n_terms[0], n_terms[1] + 1))
        picks = []
        while len(picks) < n:
            g = int(rng.choice(len(order), p=probs))
            if g not in picks:
                picks.append(g)
        actual = [i] + [j for j in range(d) if j != i]
        e = 0
        for t, g in enumerate(picks):
            key = order[g]
            expr = LG.expr_of(key).xreplace({X[r]: Y[actual[r]] for r in range(d)})
            inf = FG.info(key)
            sub = {}
            if inf.k:
                Wp = torch.tensor(np.asarray(ic) * rng.uniform(0.5, 1.5, (64, d)))
                th = FG.natural_thetas(inf, rng.random((1, inf.k)), Wp[:, actual])[0]
                if not np.all(np.isfinite(th)):
                    th = np.ones(inf.k)
                for a in range(inf.k):
                    name = f"c{i}_{t}_{a}"
                    params[name] = float(th[a])
                    sub[sp.Symbol(f"K{a}", real=True)] = sp.Symbol(name)
            cname = f"a{i}_{t}"
            params[cname] = float(rng.choice([-1.0, 1.0]) * math.exp(rng.uniform(math.log(0.1), math.log(2.0))))
            e = e + sp.Symbol(cname) * expr.xreplace(sub)
        rhs.append(e)
    return {"seed": seed, "domain": "fantasy", "form": "madeup", "d": d, "rhs": [sp.srepr(e) for e in rhs],
            "params": params, "ic": ic, "positive": False}


def madeup_job(args):
    """One accepted made-up system: its training examples (a practice problem), or its record (a "solved" system:
    recordings and true structure). (result, CPU seconds, draws)."""
    prefix, k, d, n_terms, record = args
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import domains_g1 as DG
    import dream_g1 as D1
    import dream_g2 as DR
    import search_g1 as SG
    c0 = time.process_time()
    if d not in _PROBS:
        order = SG.vocabulary_order(d)
        V = json.loads((SG.G1_DIR / f"vocab_d{d}.json").read_text())["terms"]
        _PROBS[d] = (order, D1.size_prior(order, V))
    order, probs = _PROBS[d]
    for r in range(200):
        seed = f"{prefix}-{k}" if r == 0 else f"{prefix}-{k}-r{r}"
        desc = madeup_draw(seed, order, probs, d, n_terms)
        if DR.prescreen(desc) is not None:
            continue
        try:
            syn = DG.build(desc)
            b8 = syn.bursts(8)
            keys = [eq["keys"] for eq in syn.structure]
            if record:
                out = {"id": f"{prefix}-{k}", "bursts": np.asarray(b8).tolist(), "structure": keys, "desc": desc, "d": d}
            else:
                out = DR.make_examples(b8, keys, seed=10_000 + k)
                if not out:
                    continue
            return out, time.process_time() - c0, r + 1
        except Exception:
            continue
    return None, time.process_time() - c0, 200


def made_map(jobs, workers):
    """madeup_job over jobs in fresh pools (compiled systems: ladder.dream_map's reason), DREAM_CHUNK jobs per pool."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    out = []
    for c in range(0, len(jobs), LD.DREAM_CHUNK):
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            out += list(ex.map(madeup_job, jobs[c:c + LD.DREAM_CHUNK]))
    return out


def accepted(prefix, stage, target, record, workers):
    """Draw made-up systems (madeup_job, each up to 200 draws, as practice problems are drawn) in batches until `target`
    are accepted: the first `target` accepted in the order of their index k (so the set does not depend on batching).
    Matched in number to the blend's: at 4 variables and 3 terms most made-up systems blow up (cost check, 8 Dec: 2 of 12
    accepted within 200 draws), and drawing only as many jobs would leave the control a sixth of the blend's problems."""
    got, k0, cpu, n_jobs = [], 0, 0.0, 0
    while len(got) < target:
        need = target - len(got)
        rate = len(got) / n_jobs if n_jobs else 1.0
        n = min(max(need, int(math.ceil(1.15 * need / max(rate, 0.05)))), 20 * target + 100)
        res = made_map([(prefix, k, stage["d"], stage["terms"], record) for k in range(k0, k0 + n)], workers)
        got += [(k0 + j, x) for j, (x, _, _) in enumerate(res) if x]
        cpu += sum(c for _, c, _ in res)
        k0 += n
        n_jobs += n
        if n_jobs > 50 * target + 500:
            raise RuntimeError(f"{prefix}: only {len(got)} of {target} accepted after {n_jobs} jobs")
    got = sorted(got)[:target]
    return [x for _, x in got], {"jobs": n_jobs, "accepted": target, "cpu": cpu}


def practice(stage, workers):
    """The stage's made-up practice problems (shared by the seeds): a list of examples, kept in memory only (disk space;
    the draws are seeded, so a restart draws the same ones)."""
    t0 = time.time()
    got, st = accepted(f"exam-ctrl-{stage['stage']}-practice", stage, stage["practice"], False, workers)
    ex = [e for x in got for e in x]
    log(f"{stage['stage']}: {stage['practice']} made-up practice problems accepted of {st['jobs']} drawn ({len(ex)} examples; "
        f"{st['cpu']:.0f} CPU-s, {st['cpu'] / max(1, stage['practice']):.1f} per accepted problem) in {time.time() - t0:.0f}s")
    return ex


def solved(s, stage, workers):
    """The seed's made-up "solved" systems of the stage: records, and their replay examples (as ladder's examples_job)."""
    p = BASE / f"solved_s{s}_{stage['stage']}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    t0 = time.time()
    recs, st = accepted(f"exam-ctrl-s{s}-{stage['stage']}-solved", stage, stage["solved"], True, workers) if stage["solved"] \
        else ([], {"jobs": 0, "cpu": 0.0})
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        exs = list(ex.map(LD.examples_job, [(r["bursts"], r["structure"], LD.stable(r["id"], "examples", list(range(r["d"]))))
                                             for r in recs]))
    out = {"records": recs, "examples": {r["id"]: {"eqs": list(range(r["d"])), "ex": e} for r, e in zip(recs, exs)}}
    log(f"s{s} {stage['stage']}: {len(recs)} made-up solved systems accepted of {st['jobs']} drawn ({sum(len(e) for e in exs)} "
        f"replay examples; {st['cpu']:.0f} CPU-s) in {time.time() - t0:.0f}s")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(p)
    return out


SHARE = int(os.environ.get("EXAM_SHARE_GPUS", "2"))           # owner, 4 Nov, standing (reconfirmed 8 Dec): share 1-2 GPUs
SHARE_FREE_MB, SHARE_MAX_UTIL = 12000, 60                        # when none is free: 12 GB free (a training peaks near 10 GB)


class FreeGPUs:
    """The owner's GPU rules: never train on the CPU; one training of ours per GPU; completely free GPUs first (no other
    process: utilization under 10% and under 1,000 MiB used). If none is free, share a GPU another user is using
    (owner, 4 November, standing; reconfirmed 8 December: "share GPUs if there's space; this is the standing rule"): at
    most SHARE (2) shared at once across all my processes, each with at least 12 GB free and at most 60% utilization,
    the least used first. Never touches another user's processes. nvidia-smi is read before each training and again once
    the GPU is held. Lock files (flock) keep my processes to one training per GPU and count the shared ones.
    run(fn) returns fn(g), as ladder.GPUs.run does."""

    LOCKS = Path(os.environ.get("LADDER_TMP", "/home/alex/ladder_tmp"))

    def __init__(self, exclude=(), say=None):
        self.exclude, self.say = set(exclude), say or log

    def _lock(self, name):
        import fcntl
        self.LOCKS.mkdir(parents=True, exist_ok=True)
        fh = open(self.LOCKS / name, "w")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except OSError:
            fh.close()
            return None

    @staticmethod
    def _unlock(fh):
        import fcntl
        if fh is not None:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()

    def run(self, fn, what=""):
        waited = 0
        while True:
            rows = LD.GPUs.rows()
            free = [gi for gi, (_, u, m, tot) in sorted(rows.items()) if u < 10 and m < 1000 and gi not in self.exclude]
            shared = [] if free or SHARE <= 0 else sorted(
                (gi for gi, (_, u, m, tot) in rows.items() if u <= SHARE_MAX_UTIL and tot - m >= SHARE_FREE_MB and gi not in self.exclude),
                key=lambda gi: (rows[gi][1], rows[gi][2]))
            for gi, share in [(g, False) for g in free] + [(g, True) for g in shared]:
                gl = self._lock(f"gpu{gi}.lock")
                if gl is None:                                    # my own training holds it
                    continue
                sl = None
                if share:
                    sl = next((x for x in (self._lock(f"share{k}.lock") for k in range(SHARE)) if x is not None), None)
                    if sl is None:                                # already sharing SHARE GPUs
                        self._unlock(gl)
                        break
                _, u2, m2, tot2 = LD.GPUs.rows()[gi]            # still as required once held
                ok = (u2 <= SHARE_MAX_UTIL and tot2 - m2 >= SHARE_FREE_MB) if share else (u2 < 10 and m2 < 1000)
                if not ok:
                    self._unlock(sl)
                    self._unlock(gl)
                    continue
                if share:
                    self.say(f"{what or 'a training'}: no GPU completely free; sharing GPU {gi} with another user's job "
                             f"({u2}% used, {(tot2 - m2) / 1024:.1f} GB free)")
                try:
                    return fn(gi)
                finally:
                    self._unlock(sl)
                    self._unlock(gl)
            if waited % 3600 == 0:
                self.say(f"{what or 'a training'}: no GPU free and none with room to share; waiting")
            time.sleep(60)
            waited += 60


def train(data, prev, out, steps, seed, gpus, what, tmp_dir):
    """One training phase on a free GPU (ladder.train_net_job in its own process, as ladder.Lineage.train_phase): the
    examples file written only once the GPU is held, with 2 GB to spare on its disk, and deleted after."""
    import shutil
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    p = Path(tmp_dir) / f"{Path(out).name}_{seed}_examples.pkl"

    def job(g):
        blob = pickle.dumps(data)
        while shutil.disk_usage(p.parent).free < len(blob) + 2 * 2 ** 30:
            log(f"{what}: waiting for disk space on {p.parent}")
            time.sleep(120)
        p.write_bytes(blob)
        del blob
        try:
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as one:
                return one.submit(LD.train_net_job, ([str(p)], prev, out, g, seed, steps)).result(), g
        finally:
            p.unlink(missing_ok=True)
    t0 = time.time()
    info, g = gpus.run(job, what)
    log(f"{what}: {steps} updates on {info['examples']} examples on GPU {g} in {time.time() - t0:.0f}s (last loss {info['last_loss']})")
    return info


def phase_path(s, st, j):
    return str(BASE / f"ctrl-s{s}" / f"{st['stage']}_learn{j + 1}")


def trained(s, st):
    return all(Path(phase_path(s, st, j) + ".pt").exists() for j in range(st["learns"]))


def history(s, stages, store, gpus, tmp_dir):
    """One seed's matched history: every stage's training phases in order, from a new network."""
    (BASE / f"ctrl-s{s}").mkdir(parents=True, exist_ok=True)
    prev, replay = None, []
    for st in stages:
        sv = store.get(("solved", s, st["stage"]))
        replay += [e for x in sv["examples"].values() for e in x["ex"]]
        for j in range(st["learns"]):
            out = phase_path(s, st, j)
            if not Path(out + ".pt").exists():
                prac = store.get(("practice", st["stage"]))
                if st["weighted"] and replay:
                    m = max(1, round(LD.SHARE_REAL * len(prac) / ((1 - LD.SHARE_REAL) * len(replay))))
                else:
                    m = 1
                train(replay * m + prac, prev, out, st["steps"], LD.stable("exam-ctrl", s, st["stage"], j), gpus,
                      f"s{s} {st['stage']} phase {j + 1} of {st['learns']} ({len(replay)} replay x {m}, {len(prac)} practice)", tmp_dir)
            prev = out
        store.done(s, st["stage"])
    return prev


class Store:
    """Made-up systems by stage, drawn ahead of the trainings (at most two stages ahead), freed when every seed is done."""

    def __init__(self, stages_by_seed, workers):
        self.stages = stages_by_seed
        self.workers = workers
        self.items, self.cv = {}, threading.Condition()
        self.left = {}
        names = [st["stage"] for st in stages_by_seed[SEEDS[0]]]
        for n in names:
            self.left[n] = set(SEEDS)
        self.order = names
        threading.Thread(target=self.draw_all, daemon=True).start()

    def draw_all(self):
        for i, n in enumerate(self.order):
            with self.cv:
                while sum(1 for m in self.order[:i] if self.left[m]) >= 2:      # memory: at most two stages ahead
                    self.cv.wait(60)
            st0 = self.stages[SEEDS[0]][i]
            ex = [] if all(trained(s, self.stages[s][i]) for s in SEEDS) else practice(st0, self.workers)
            with self.cv:
                self.items[("practice", n)] = ex
                self.cv.notify_all()
            for s in SEEDS:
                sv = solved(s, self.stages[s][i], self.workers)
                with self.cv:
                    self.items[("solved", s, n)] = sv
                    self.cv.notify_all()

    def get(self, key):
        with self.cv:
            while key not in self.items:
                self.cv.wait(60)
            return self.items[key]

    def done(self, s, n):
        with self.cv:
            self.left[n].discard(s)
            if not self.left[n]:
                self.items.pop(("practice", n), None)               # memory: a stage's practice problems are not kept
            self.cv.notify_all()


def library_and_state(s, net, workers):
    """The control's state for the exam: its made-up solved systems, network and library (canonical forms and library
    grammar as ladder.Lineage.rebuild_library builds the blend's), tables for 2, 3 and 4 variables."""
    import canon_check as CN
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    recs, examples = [], {}
    for st in plan(s):
        sv = pickle.loads((BASE / f"solved_s{s}_{st['stage']}.pkl").read_bytes())
        recs += sv["records"]
        examples.update(sv["examples"])
    sols = {r["id"]: {i: list(k) for i, k in enumerate(r["structure"])} for r in recs}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        canon = list(ex.map(CN.canon_job, [(r, {str(i): k for i, k in sols[r["id"]].items()}) for r in recs]))
        eqs = [(int(eq), e["canon_plus"]) for c in canon for eq, e in c["equations"].items()]
        tables = {}
        for d in (2, 3, 4):
            p = BASE / f"ctrl-s{s}" / f"library_d{d}.npy"
            if not p.exists():
                ex.submit(LD.table_job, (eqs, str(p), d)).result()
            tables[d] = str(p)
    rf = BASE / f"ctrl-s{s}_records.json"
    rf.write_text(json.dumps({"train": recs, "test": []}))
    ep = BASE / f"ctrl-s{s}_examples.pkl"
    ep.write_bytes(pickle.dumps(examples))
    st_ = {"sols": sols, "tried": [r["id"] for r in recs], "net": net, "tables": tables, "record_files": [str(rf)],
           "examples": str(ep), "library_equations": len(eqs)}
    (BASE / f"ctrl-s{s}.state.json").write_text(json.dumps(st_))
    log(f"s{s}: state written: {len(recs)} made-up solved systems, {len(eqs)} library equations, network {net}")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    BASE.mkdir(parents=True, exist_ok=True)
    stages = {s: plan(s) for s in SEEDS}
    if step == "plan":
        for s in SEEDS:
            print(f"seed {s}: {sum(x['learns'] * x['steps'] for x in stages[s])} updates in {sum(x['learns'] for x in stages[s])} "
                  f"training phases; {sum(x['solved'] for x in stages[s])} made-up solved systems "
                  f"({sum(x['solved'] * x['d'] for x in stages[s])} equations)")
            for x in stages[s]:
                print(f"   {x['stage']:6s} d={x['d']} terms={x['terms']} phases={x['learns']} x {x['steps']} updates; "
                      f"practice {x['practice']} per phase; solved {x['solved']}")
        print(f"made-up practice problems to draw (shared by the seeds): {sum(x['practice'] for x in stages[SEEDS[0]])}")
        return
    if step == "cost":                                           # a few made-up systems per stage size: CPU per accepted one
        groups = sorted({(x["d"], tuple(x["terms"])) for x in stages[SEEDS[0]]})
        for d, terms in groups:
            t0 = time.time()
            res = made_map([(f"exam-ctrl-cost-d{d}-t{terms[0]}{terms[1]}", k, d, list(terms), False) for k in range(workers)], workers)
            ok = [x for x in res if x[0]]
            print(f"d={d} terms={terms}: {len(ok)} of {len(res)} accepted; CPU per problem median "
                  f"{sorted(c for _, c, _ in res)[len(res) // 2]:.1f}s, max {max(c for _, c, _ in res):.1f}s; mean draws "
                  f"{sum(n for _, _, n in res) / len(res):.1f}; examples per problem {sum(len(x) for x, _, _ in ok) / max(1, len(ok)):.1f}; "
                  f"{time.time() - t0:.0f}s", flush=True)
        return
    if step == "build":
        tmp_dir = os.environ.get("LADDER_TMP", str(BASE))
        gpus = FreeGPUs()
        store = Store(stages, workers)
        nets = {}

        def one(s):
            nets[s] = history(s, stages[s], store, gpus, tmp_dir)
        threads = [threading.Thread(target=one, args=(s,), name=f"ctrl-s{s}") for s in SEEDS]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for s in SEEDS:
            library_and_state(s, nets[s], workers)
        log("made-up control histories done")


if __name__ == "__main__":
    main()
