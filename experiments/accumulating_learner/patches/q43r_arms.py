"""q43r with five arms (owner, 1 Dec, approved with changes): blend, network, fresh, hindsight, matched; 3 seeds; 30
held-out systems per seed (mastery: 80% of them); hindsight and matched start from the q41r blend checkpoints and share
blend's first search and first training; after the usual training each gets N_EXTRA more updates (hindsight: on
hindsight dreams from its training searches' failures; matched: on more of its normal mix). Also: training searches
keep up to KEEP_FAILURES failed candidates per equation where hindsight needs them; every look-alike is logged as same
terms or different terms. Apply only when no running job imports ladder.py or search_g1.py.
Usage: python patches/q43r_arms.py [<directory holding ladder.py and search_g1.py>]"""

import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent


def patch(name, pairs):
    p = ROOT / name
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (name, s.count(old), old[:90])
        s = s.replace(old, new)
    p.write_text(s)


# --------------------------------------------------------------------------------------------------------- search_g1
patch("search_g1.py", [
    ('''def search_system(bursts, prior_fn, budget=1000, thorough_cap=200, time_cap=float("inf"), seed=1, ctx=None, probes=None,
                  truth=None):''',
     '''def failures_of(se, truth_keys, k, rng):
    """Up to k failed candidates of a finished equation search, at random (owner, 1 Dec: hindsight dreams): evaluated,
    not plausibly exact, finite fitted constants, not degenerate, not the true structure."""
    out = []
    for n in se.table.values():
        if n["exact"] or not n["keys"] or n["coefs"] is None or n["degenerate"]:
            continue
        c = [float(v) for v in n["coefs"]]
        th = [[float(v) for v in t.theta] for t in n["terms"]]
        if not all(math.isfinite(v) for v in c) or not all(math.isfinite(v) for t in th for v in t):
            continue
        if truth_keys is not None and sorted(n["keys"]) == sorted(truth_keys):
            continue
        out.append({"keys": list(n["keys"]), "thetas": th, "coefs": c, "k": int(n["k"]),
                    "rel_rate": float(n["res"] / se.yn) if n["res"] is not None and math.isfinite(n["res"]) else None})
    if len(out) > k:
        out = [out[int(j)] for j in sorted(rng.choice(len(out), k, replace=False))]
    return out


def search_system(bursts, prior_fn, budget=1000, thorough_cap=200, time_cap=float("inf"), seed=1, ctx=None, probes=None,
                  truth=None, keep_failures=0):'''),
    ('''    out = {"setup_seconds": setup, "vocabulary": ctx["vocab"].V, "equations": []}''',
     '''    out = {"setup_seconds": setup, "vocabulary": ctx["vocab"].V, "equations": [], "sig": [float(v) for v in ctx["view"]["sig"]]}'''),
    ('''        if truth is not None:
            rec["truth"] = truth_record(se, ctx, truth[i])''',
     '''        if truth is not None:
            rec["truth"] = truth_record(se, ctx, truth[i])
        if keep_failures:
            rec["failures"] = failures_of(se, truth[i] if truth is not None else None, keep_failures, np.random.default_rng([seed, i, 7]))'''),
])

# ------------------------------------------------------------------------------------------------------------ ladder
patch("ladder.py", [
    # the two new arms, the per-rung test size and mastery
    ('''ARM_NAMES = {"blend": "confidence blend", "net": "network alone", "fresh": "fresh network"}''',
     '''ARM_NAMES = {"blend": "confidence blend", "net": "network alone", "fresh": "fresh network", "hind": "hindsight",
             "match": "matched"}
BLEND_LIKE = ("blend", "hind", "match")                          # the confidence-weighted blend prior, library rebuilt
LEARNER_ARMS = ("blend", "net", "hind", "match")
N_EXTRA = 1500                                                   # owner, 1 Dec: hindsight's and matched's extra updates
N_HINDSIGHT, KEEP_FAILURES = 300, 25                             # hindsight dreams per round; failures kept per equation


def arms_of(rung):
    return RUNGS[rung].get("arms", ARMS)


def n_test_of(rung):
    return RUNGS[rung].get("n_test", 10) if not SMOKE else 2


def mastery_of(rung):
    """Owner, 1 Dec: at least 80% of the judgeable held-out systems (8 of 10; 24 of 30)."""
    return math.ceil(0.8 * n_test_of(rung)) if not SMOKE else 1'''),
    ('''    "q43r": dict(_RS, d=4, terms=(3, 3), levels=_ALL, after="q41r", change="re-climb: q43 (all ten pieces, 4 variables, 3 terms), strict")})''',
     '''    "q43r": dict(_RS, d=4, terms=(3, 3), levels=_ALL, after="q41r", change="re-climb: q43 (all ten pieces, 4 variables, 3 terms), strict")})
RUNGS["q43r"].update(arms=("blend", "net", "fresh", "hind", "match"), n_test=30,          # owner, 1 Dec
                     change="q43 (all ten pieces, 4 variables, 3 terms), strict; five arms with hindsight and matched; 30 held-out per seed")'''),
    ('''            for s in SEEDS for split, n in (("train", R.get("n_train", N_TRAIN)), ("test", N_TEST)) for k in range(n)]''',
     '''            for s in SEEDS for split, n in (("train", R.get("n_train", N_TRAIN)), ("test", n_test_of(rung))) for k in range(n)]'''),
    ('''    want = {"train": R.get("n_train", N_TRAIN), "test": N_TEST}''',
     '''    want = {"train": R.get("n_train", N_TRAIN), "test": n_test_of(rung)}'''),
    ('''        short = {s: N_TEST - len(out[s]["test"]) for s in SEEDS}''',
     '''        short = {s: n_test_of(rung) - len(out[s]["test"]) for s in SEEDS}'''),
    ('''            mastered = ok >= MASTERY''', '''            mastered = ok >= mastery_of(self.rung)'''),
    # hindsight and matched start from blend's state and use the blend prior
    ('''            st = json.loads((G2H / "ladder" / prev / f"{self.name}.state.json").read_text())   # the ladder's own folder''',
     '''            src = f"blend-s{self.seed}" if self.arm in ("hind", "match") else self.name    # owner, 1 Dec: from blend's state
            st = json.loads((G2H / "ladder" / prev / f"{src}.state.json").read_text())   # the ladder's own folder'''),
    ('''        if self.arm == "blend":
            return ("confidence", self.net, self.tables)''',
     '''        if self.arm in BLEND_LIKE:
            return ("confidence", self.net, self.tables)'''),
    # searches: blend's first search shared with hindsight and matched; failures kept where hindsight needs them
    ('''    def search(self, path, recs, budget, cap):
        if path.exists():
            return json.loads(path.read_text())
        spec = self.spec()
        res = list(self.pool.map(search_job, [(r, spec, self.seed, budget, cap) for r in recs]))
        path.write_text(json.dumps(res, default=float))
        return res''',
     '''    def search(self, path, recs, budget, cap, keep=0, shared=None):
        if path.exists():
            return json.loads(path.read_text())
        fpath = path.with_name(path.stem + "_failures.json")
        if shared is not None:                                   # owner, 1 Dec: blend's first search, shared
            while not shared.exists():
                time.sleep(30)
            sf = shared.with_name(shared.stem + "_failures.json")
            if sf.exists():
                fpath.write_text(sf.read_text())
            res = json.loads(shared.read_text())
            path.write_text(json.dumps(res, default=float))
            return res
        spec = self.spec()
        res = list(self.pool.map(search_job, [(r, spec, self.seed, budget, cap, keep) for r in recs]))
        if keep:                                                 # failed candidates kept apart (hindsight dreams)
            fails = {y["id"]: {"sig": y.pop("sig", None), "equations": [e.pop("failures", None) for e in y.get("equations", [])]}
                     for y in res}
            fpath.write_text(json.dumps(fails, default=float))
        for y in res:
            y.pop("sig", None)
        path.write_text(json.dumps(res, default=float))
        return res'''),
    ('''            w = self.search(self.dir / f"r{rnd}_wake.json", [self.recs[s] for s in todo], budget, cap)''',
     '''            keep = KEEP_FAILURES if (self.arm == "hind" or (self.arm == "blend" and rnd == 1 and "hind" in arms_of(self.rung))) else 0
            shared = (OUT / self.rung / f"blend-s{self.seed}" / "r1_wake.json") if (rnd == 1 and self.arm in ("hind", "match")) else None
            w = self.search(self.dir / f"r{rnd}_wake.json", [self.recs[s] for s in todo], budget, cap, keep=keep, shared=shared)'''),
    # training: one phase as before; hindsight and matched add a second
    ('''            p = (Path(TMP_TRAIN) / f"{self.rung}-{self.name}-{tag}_examples.pkl") if TMP_TRAIN else self.dir / f"{tag}_examples.pkl"

            def train(g):
                """The examples file is written only once a GPU slot is held (21 Nov: at 4 variables each is ~2 GB); with
                LADDER_TMP, on that disk, and only with 2 GB to spare after it (22 Nov)."""
                import shutil
                from concurrent.futures import ProcessPoolExecutor
                from multiprocessing import get_context
                blob = pickle.dumps(data)
                while shutil.disk_usage(p.parent).free < len(blob) + 2 * 2 ** 30:
                    log(f"{self.rung} {self.name} {tag}: waiting for disk space on {p.parent}")
                    time.sleep(120)
                p.write_bytes(blob)
                del blob
                try:
                    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as one:
                        return one.submit(train_net_job, ([str(p)], self.net, out, g, stable(self.name, self.rung, tag), steps)).result(), g
                finally:
                    p.unlink(missing_ok=True)
            info, g = self.gpus.run(train)
            log(f"{self.rung} {self.name} {tag}: trained {steps} steps on {len(data)} examples ({len(replay)} replay, {len(fant)} {'own (piece-balanced)' if R.get('own_dreams') else 'general'} dream"
                f"{', with rung dreams' if R.get('rung_dreams') else ''}) on GPU {g}")
        self.net = out
        if self.arm == "blend":
            self.rebuild_library(tag)''',
     '''            what = (f"trained {steps} steps on {len(data)} examples ({len(replay)} replay, {len(fant)} "
                    f"{'own (piece-balanced)' if R.get('own_dreams') else 'general'} dream{', with rung dreams' if R.get('rung_dreams') else ''})")
            base = out + "_base" if self.arm in ("hind", "match") else out
            if self.arm in ("hind", "match") and self.n_learn == 1:
                # owner, 1 Dec: round 1 starts from the same search as blend; its first training is blend's
                base = str(OUT / self.rung / f"blend-s{self.seed}" / "learn1")
                while not Path(base + ".pt").exists():
                    time.sleep(30)
                log(f"{self.rung} {self.name} {tag}: usual training shared with blend-s{self.seed} (round 1)")
            elif not Path(base + ".pt").exists():
                self.train_phase(data, self.net, base, steps, tag, what)
            n_x = N_EXTRA if not SMOKE else 10
            if self.arm == "match":                              # owner, 1 Dec: N more updates of its normal mix
                self.train_phase(data, base, out, n_x, tag + "x", f"matched: {n_x} more updates of its normal mix ({len(data)} examples)")
            elif self.arm == "hind":                             # owner, 1 Dec: N more updates on hindsight dreams
                hx = self.hindsight_examples(tag)
                if not hx:
                    if not SMOKE:
                        raise RuntimeError(f"{self.rung} {self.name} {tag}: no usable hindsight dream")
                    hx = data
                self.train_phase(hx, base, out, n_x, tag + "x", f"hindsight: {n_x} more updates on {len(hx)} hindsight-dream examples")
        self.net = out
        if self.arm in BLEND_LIKE:
            self.rebuild_library(tag)

    def train_phase(self, data, prev, out, steps, tag, what):
        """One training phase from prev on data; the examples file is written only once a GPU slot is held (21 Nov: at 4
        variables each is ~2 GB); with LADDER_TMP, on that disk, and only with 2 GB to spare after it (22 Nov)."""
        p = (Path(TMP_TRAIN) / f"{self.rung}-{self.name}-{tag}_examples.pkl") if TMP_TRAIN else self.dir / f"{tag}_examples.pkl"

        def train(g):
            import shutil
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context
            blob = pickle.dumps(data)
            while shutil.disk_usage(p.parent).free < len(blob) + 2 * 2 ** 30:
                log(f"{self.rung} {self.name} {tag}: waiting for disk space on {p.parent}")
                time.sleep(120)
            p.write_bytes(blob)
            del blob
            try:
                with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as one:
                    return one.submit(train_net_job, ([str(p)], prev, out, g, stable(self.name, self.rung, tag), steps)).result(), g
            finally:
                p.unlink(missing_ok=True)
        info, g = self.gpus.run(train)
        log(f"{self.rung} {self.name} {tag}: {what} on GPU {g}")

    def hindsight_examples(self, tag):
        """Owner, 1 Dec: the round's hindsight dreams (hindsight.py) from its wake searches' failures (training systems
        only, never held-out): a piece-balanced choice of up to 4 x N_HINDSIGHT failures, tried in chunks until
        N_HINDSIGHT are usable (bounded, judgeable, not equivalent to the true equation, no duplicates)."""
        import numpy as np
        import hindsight as HS
        rnd = self.n_learn
        fp = self.dir / f"r{rnd}_wake_failures.json"
        fails = json.loads(fp.read_text()) if fp.exists() else {}
        entries = [(sid, eq, c, len(self.recs[sid]["structure"])) for sid, f in fails.items() if sid in self.recs
                   for eq, cands in enumerate(f["equations"]) for c in (cands or [])]
        target = N_HINDSIGHT if not SMOKE else 4
        order = HS.select(entries, 4 * target, np.random.default_rng(stable(self.name, self.rung, tag, "hindsight")))
        ex, verdicts, used = [], Counter(), 0
        for c0 in range(0, len(order), DREAM_CHUNK):
            if used >= target:
                break
            jobs = [(self.recs[entries[i][0]], entries[i][1], entries[i][2], fails[entries[i][0]]["sig"], i) for i in order[c0:c0 + DREAM_CHUNK]]
            for e_, v in hindsight_map(jobs):
                verdicts[v] += 1
                if e_ and used < target:
                    ex += e_
                    used += 1
        (self.dir / f"r{rnd}_hindsight.json").write_text(json.dumps({"failures": len(entries), "tried": sum(verdicts.values()),
                                                                     "usable": used, "verdicts": dict(verdicts)}))
        log(f"{self.rung} {self.name} {tag}: {used} hindsight dreams from {sum(verdicts.values())} failures tried of {len(entries)} "
            f"({dict(verdicts)}); {len(ex)} examples")
        return ex'''),
    ('''def table_job(args):''',
     '''def hindsight_map(jobs):
    """hindsight.dream_job over jobs in a fresh pool (compiled systems, as dream_map)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import hindsight as HS
    with _DREAM_SEM:
        with ProcessPoolExecutor(DREAM_WORKERS, mp_context=get_context("spawn")) as ex:
            return list(ex.map(HS.dream_job, jobs))


def table_job(args):'''),
    # round 1 of the hindsight arm: blend's first training, then the hindsight phase (no normal mix needed)
    ('''        if not Path(out + ".pt").exists():
            usage = {}''',
     '''        if not Path(out + ".pt").exists() and self.arm == "hind" and self.n_learn == 1:
            base = str(OUT / self.rung / f"blend-s{self.seed}" / "learn1")        # owner, 1 Dec: shared with blend
            while not Path(base + ".pt").exists():
                time.sleep(30)
            log(f"{self.rung} {self.name} {tag}: usual training shared with blend-s{self.seed} (round 1)")
            n_x = N_EXTRA if not SMOKE else 10
            hx = self.hindsight_examples(tag)
            if not hx:
                if not SMOKE:
                    raise RuntimeError(f"{self.rung} {self.name} {tag}: no usable hindsight dream")
                hx = [e for s in self.sols for e in self.examples[s]["ex"]]
            self.train_phase(hx, base, out, n_x, tag + "x", f"hindsight: {n_x} more updates on {len(hx)} hindsight-dream examples")
        elif not Path(out + ".pt").exists():
            usage = {}'''),
    # the search job keeps failures when asked
    ('''    rec, spec, seed, budget, cap = args
    import signal''', '''    rec, spec, seed, budget, cap = args[:5]
    keep = args[5] if len(args) > 5 else 0
    import signal'''),
    ('''        res = SG.search_system(np.array(rec["bursts"]), make_prior(spec), budget=budget, thorough_cap=cap, time_cap=C.TIME_CAP, seed=seed,
                               truth=truth)''',
     '''        res = SG.search_system(np.array(rec["bursts"]), make_prior(spec), budget=budget, thorough_cap=cap, time_cap=C.TIME_CAP, seed=seed,
                               truth=truth, keep_failures=keep)'''),
    ('''                             "truth": e.get("truth")}
                            for e in res["equations"]]''',
     '''                             "truth": e.get("truth"), **({"failures": e.get("failures")} if keep else {})}
                            for e in res["equations"]]
        if keep:
            out["sig"] = res.get("sig")'''),
    # look-alikes: same terms or different terms (owner, 1 Dec)
    ('''        cls = "; ".join(sorted(set(unsolved))) if unsolved else ("c: look-alike" if any(q["class"].startswith("c:") for q in eqs)
                                                                   else "true structure, failed the check")''',
     '''        cls = "; ".join(sorted(set(unsolved))) if unsolved else ("c: look-alike, different terms" if any(q["class"].startswith("c:") for q in eqs)
                                                                   else "c: look-alike, same terms (constants differ)")'''),
    # the run and the report: arms per rung
    ('''            for arm in ARMS:
                if not (OUT / rung / f"{arm}-s{s}.json").exists():''',
     '''            for arm in arms_of(rung):
                if not (OUT / rung / f"{arm}-s{s}.json").exists():'''),
    ('''    lines = [f"== Ladder rung {rung} ({RUNGS[rung]['change']}): held-out systems solved per round (of {N_TEST}); mastery at {MASTERY}"]
    verdict = {}
    for arm in ARMS:''',
     '''    lines = [f"== Ladder rung {rung} ({RUNGS[rung]['change']}): held-out systems solved per round (of {n_test_of(rung)}); mastery at {mastery_of(rung)}"]
    verdict = {}
    for arm in arms_of(rung):'''),
    ('''        lines.append("   held-out equations solved in the final round: with a new-piece term / without" + ("; Hill equations solved with a Hill term" if hill else ""))
        for arm in ARMS:''',
     '''        lines.append("   held-out equations solved in the final round: with a new-piece term / without" + ("; Hill equations solved with a Hill term" if hill else ""))
        for arm in arms_of(rung):'''),
    ('''    drop = not (verdict.get("blend") or verdict.get("net"))
    lines.append(f"== Rung {rung}: {'DROP-OFF: neither learner arm masters it (stop and report)' if drop else 'mastered by ' + ', '.join(ARM_NAMES[a] for a in ('blend', 'net') if verdict.get(a))}")''',
     '''    drop = not any(verdict.get(a) for a in LEARNER_ARMS)
    lines.append(f"== Rung {rung}: {'DROP-OFF: no learner arm masters it (stop and report)' if drop else 'mastered by ' + ', '.join(ARM_NAMES[a] for a in LEARNER_ARMS if verdict.get(a))}")'''),
])
print(f"patched {ROOT}/search_g1.py and {ROOT}/ladder.py for q43r's five arms")
