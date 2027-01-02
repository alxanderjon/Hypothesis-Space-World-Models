"""The exam continued with no cap on experience (owner, 19 Dec 2026; design, stopping rule and test spacing in the
research log). The 24 exam lineages (blend, network alone, made-up control, fresh network; 3 seeds; both fields) resume
from their saved state at 30 tasks and keep working through the field's training tasks in their own order (the exam's
seeded draw extended to all 100; more are drawn from the field's generator if a lineage runs out while still improving).
Every round, for every arm alike: 10 new training tasks searched (3,000 tries, cap 600); learning (replay and 1,000 own
practice problems, 4,500 updates; the library rebuilt for blend-like arms); Reanalyse (unsolved tasks, 1,000 tries).
Test after every SPACING training systems (40 systems, 3,000 tries): reaction networks on test3, judged as in the exam;
flows on confirmation set A (owner, 22 Dec 2026: 40 newly drawn flows systems that all stay bounded, judged with the
horizon as written, so every test follows today's definition; test3's flows scores are kept as history). Each flows
lineage first re-tests the exam's 30-task network on set A; that score starts its learning curve. A lineage stops after
three tests in a row without a new best (best counted from the judged results: for reaction networks including the
exam's tests at 10 and 30 tasks, for flows from the set-A score at 30 tasks). When a lineage first reaches 32 of 40 on
its test set (or again after a failed confirmation), it is tested once on the next confirmation set of its field it has
not seen (reaction networks A, B, C, ...; flows B, C, ...: 40 newly drawn systems from test3's generator, bounded and
judgeable, judged with the full horizon); 32 or more confirms the bar. Reaching the bar does not stop a lineage.
Owner, 2 Jan 2027: flows is tested on set A plus a new set E (40 more systems drawn the same way, in the quick pool):
80 systems, bar 64 of 80. Each flows lineage gets a starting score on the 80 from one network: a lineage whose last
round ended with a test has that network tested on E (its set-A score plus its set-E score); a lineage in the middle
of a test round gets it from that round's test. From then on the stopping rule's best counts only scores on the 80
(the set-A scores before the switch are kept as history). A pass of 64 or more on the 80 is confirmed on 40 new systems
that lineage has not seen (E is never a confirmation set), bar 32. Reaction networks are unchanged.
Outputs in g2h/exam_cont/ (the exam's own outputs are read, never written).
Usage: exam_continue.py <workers> <sets|run|report|quick>   (SPACING in the environment, default 10)"""
import json
import os
import pickle
import random
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exam as XM                                                # noqa: E402  (sets ROLLOUT_FULL=0 for test3)
LD = XM.LD

QUICK = os.environ.get("EXAM_CONT_QUICK") == "1"
CONT = LD.G2H / ("exam_cont_quick" if QUICK else "exam_cont")
SPACING = int(os.environ.get("SPACING", "10"))
BAR, N_SET, MAX_SINCE = (0, 2, 3) if QUICK else (32, 40, 3)          # quick check: any score triggers a confirmation
TEST_SET = {"reactions_L1": "test3", "flows_L1": "A"}                # owner, 22 Dec: flows is tested on set A
EXTRA_TEST = {"flows_L1": "E"}                                   # owner, 2 Jan 2027: ... plus set E (80 systems)
TEST_BAR = {"reactions_L1": BAR, "flows_L1": 2 * BAR}                # the same share: 32 of 40, 64 of 80
SWITCH = "2 Jan 2027"
_SETS_LOCK, _TRAIN_LOCK = threading.Lock(), threading.Lock()


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    CONT.mkdir(parents=True, exist_ok=True)
    with open(CONT / "progress.log", "a") as f:
        f.write(line + "\n")


LD.log = log
XM.log = log


def judged_score(path):
    rows = json.loads(Path(path).read_text()) if Path(path).exists() else []
    return len({r["id"] for r in rows if r.get("passes") and r.get("tag") != "reference"})


# ---------------------------------------------------------------------------------------------------------------------
# confirmation sets: test3's generator, new names, fresh against every saved set, bounded and judgeable
# ---------------------------------------------------------------------------------------------------------------------

def confirm_judge_job(args):
    """The rollout check with the horizon as written (newly drawn, bounded sets). The worker's setting is restored
    afterwards: the same workers judge test3 with the retroactive rule (ROLLOUT_FULL=0)."""
    import rollout_check as RC
    old, RC.FULL = RC.FULL, True
    try:
        return RC.check_job(args)
    finally:
        RC.FULL = old


def saved_keys():
    """Every saved set (confirm_mastery.all_keys) plus every confirmation and test set of the continued exam and of its
    quick checks (22 Dec: the 19 Dec quick check's sets were missing here), and (2 Jan 2027) the training systems the
    continued exam drew from the fields' generators (train_extra), so a new set is fresh against every lineage's data."""
    import confirm_mastery as CM
    keys = CM.all_keys()
    for p in sorted(LD.G2H.glob("exam_cont*/confirm/*.json")) + sorted(LD.G2H.glob("exam_cont*/train_extra/*.json")):
        keys |= {LD.data_key(r["bursts"]) for r in json.loads(p.read_text())}
    return keys


def draw_set(field, name, pool, n=N_SET, what="confirmation set"):
    """Confirmation set `name` (A, B, C, ...) of a field: drawn, fresh, vetted (bounded from all 20 test starts, judgeable).
    Flows' test set E (owner, 2 Jan 2027) is drawn the same way (what="test set")."""
    import g2h_draw as GD
    p = CONT / "confirm" / f"{field}-{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    p.parent.mkdir(parents=True, exist_ok=True)
    old, kept, k0, t0 = saved_keys(), [], 0, time.time()
    stats = {"drawn": 0, "none accepted": 0, "clash": 0, "unbounded or unjudgeable": 0}
    while len(kept) < n:
        ks = list(range(k0, k0 + (n - len(kept)) + (n - len(kept) + 3) // 4))
        k0 = ks[-1] + 1
        recs = list(pool.map(GD.job, [(f"{'quick' if QUICK else 'confirm'}3{name}", field, k) for k in ks]))
        stats["drawn"] += len(recs)
        cand = []
        for r in recs:
            if r.get("status") != "accepted":
                stats["none accepted"] += 1
                continue
            key = LD.data_key(r["bursts"])
            if key in old:
                stats["clash"] += 1
                continue
            old.add(key)
            cand.append(r)
        rows = list(pool.map(confirm_judge_job, [(r, f"exam-{field}", 1, int(r["k"]), {}, {"reference": True}) for r in cand]))
        for r, rs in zip(cand, rows):
            ref = [x for x in rs if x.get("tag") == "reference"]
            if not ref or ref[0].get("unjudgeable") or not ref[0].get("system_bounded"):
                stats["unbounded or unjudgeable"] += 1
                continue
            if len(kept) < n:
                kept.append(r)
    tmp = p.with_name(p.name + ".tmp")                           # written whole, then renamed: a reader never sees half
    tmp.write_text(json.dumps(kept))
    tmp.replace(p)
    log(f"{what} {field}-{name}: {len(kept)} systems kept; {stats} ({time.time() - t0:.0f}s)")
    return kept


# ---------------------------------------------------------------------------------------------------------------------
# the continued lineage
# ---------------------------------------------------------------------------------------------------------------------

class ContinueLineage(XM.ExamLineage):
    def __init__(self, arm, seed, field, pool, gpus):
        super().__init__(arm, seed, field, pool, gpus)
        self.src = XM.EXAM / field / self.name                  # the exam's own files: read only
        self.dir = CONT / field / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.examples_path = self.dir / "examples.pkl"

    def learn(self):
        """The exam's learning step, then (owner, 25 Dec 2026) a memory clean-up: Python's garbage collection and the C
        library asked to hand freed memory back to the system (malloc_trim), with the main process's memory logged
        before and after. It changes no result."""
        super().learn()
        before = rss_gb()
        import gc
        gc.collect()
        _LIBC.malloc_trim(0)
        log(f"exam_cont {self.field} {self.name} learn{self.n_learn}: main process memory {before:.2f} GB, after the "
            f"clean-up {rss_gb():.2f} GB")

    def save(self):
        (self.dir.parent / f"{self.name}.json").write_text(json.dumps(self.rec, default=float))
        st = {"sols": self.sols, "tried": self.tried, "net": self.net, "tables": self.tables, "record_files": self.rec_files,
              "n_learn": self.n_learn}
        (self.dir.parent / f"{self.name}.state.json").write_text(json.dumps(st))

    def setup(self):
        """The state the exam left at 30 tasks (or this continuation's own, when resuming), and the training examples."""
        mine = self.dir.parent / f"{self.name}.state.json"
        st = json.loads((mine if mine.exists() else XM.EXAM / self.field / f"{self.name}.state.json").read_text())
        self.sols = {k: {int(e): v for e, v in d.items()} for k, d in st["sols"].items()}
        self.tried, self.net = list(st["tried"]), st["net"]
        self.tables = {int(k): v for k, v in st["tables"].items()}
        self.n_learn = int(st.get("n_learn", 2))                  # the exam learned twice (learn1, learn2)
        for f in st["record_files"]:
            self.add_records(f)
        if not self.examples_path.exists():
            if (self.src / "examples.pkl").exists():
                shutil.copy(self.src / "examples.pkl", self.examples_path)
            else:                                                # nothing solved yet in the exam: no own examples
                self.examples_path.write_bytes(pickle.dumps({}))
        base = XM.base_examples(self.arm, self.seed) if self.arm != "fresh" else {}
        self.examples = XM.Examples(pickle.loads(self.examples_path.read_bytes()), base)
        cp = CONT / "canon" / f"{self.arm}-s{self.seed}.pkl"           # canonical forms of solved equations, kept
        if cp.exists() and not self.canon:
            self.canon.update(pickle.loads(cp.read_bytes()))
        rp = self.dir.parent / f"{self.name}.json"
        if rp.exists():
            self.rec = json.loads(rp.read_text())
        else:
            exam_tests = [{"tasks": 10, "solved": judged_score(self.src / "r1_rollout.json"), "from": "exam"},
                          {"tasks": 30, "solved": judged_score(self.src / "r2_rollout.json"), "from": "exam"}]
            own = TEST_SET[self.field] == "test3"
            self.rec = {"arm": self.arm, "seed": self.seed, "field": self.field, "spacing": SPACING, "rounds": [],
                        "test_set": TEST_SET[self.field],
                        "tests": exam_tests if own else [],              # flows: filled by start_score (set A at 30)
                        "test3_history": None if own else [dict(x, set="test3") for x in exam_tests],
                        "confirmations": [], "stopped": None}

    def test_records(self):
        """The field's test set: test3's first 40 (reaction networks) or confirmation set A (flows, owner 22 Dec)."""
        if TEST_SET[self.field] == "test3":
            return LD.C.records("test3", self.field)[:XM.N_TEST]
        return json.loads((CONT / "confirm" / f"{self.field}-{TEST_SET[self.field]}.json").read_text())

    def test_name(self):
        """The field's test set: test3, or (flows, owner 2 Jan 2027) A+E."""
        base = TEST_SET[self.field]
        return f"{base}+{EXTRA_TEST[self.field]}" if self.field in EXTRA_TEST else base

    def test_label(self):
        return "test3" if TEST_SET[self.field] == "test3" else f"test {self.test_name()}"

    def test_names(self):
        """The field's test sets among the lettered sets (flows: A and E), never used as confirmation sets."""
        return {TEST_SET[self.field], EXTRA_TEST.get(self.field)} - {"test3", None}

    def curve(self):
        """The tests the stopping rule counts: reaction networks every test on test3 (with the exam's at 10 and 30
        tasks); flows (owner, 2 Jan 2027) only the scores on A plus E, the set-A scores before the switch kept as
        history in the same list (no "of")."""
        if self.field in EXTRA_TEST:
            return [x for x in self.rec["tests"] if x.get("set") == self.test_name()]
        return self.rec["tests"]

    def extra_records(self):
        """Flows' set E (owner, 2 Jan 2027): 40 systems drawn the same way as set A (bounded from all 20 test starts,
        judgeable, fresh against every saved set and every lineage's training systems), drawn once, in the quick pool."""
        name = EXTRA_TEST[self.field]
        p, t0 = CONT / "confirm" / f"{self.field}-{name}.json", time.time()
        if p.exists():
            recs = json.loads(p.read_text())
        else:
            with _SETS_LOCK:
                recs = draw_set(self.field, name, self.quick(), what="test set")
            log(f"exam_cont {self.field} {self.name}: test set {name} ready after {(time.time() - t0) / 60:.1f} min")
        for r in recs:
            self.recs[r["id"]] = r
        return recs

    def search_parts(self, parts, budget):
        """Several searches at once (flows' A and E halves), each cached in its own file: [(path, records), ...]."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(parts)) as tp:
            futs = [tp.submit(self.search, path, recs, *budget) for path, recs in parts]
            return [f.result() for f in futs]

    def start_80(self):
        """Owner, 2 Jan 2027: flows' starting score on A plus E, from one network. A lineage whose last round ended with a
        test still has that round's network (the state is saved at the end of a round): it is tested on E, and its
        set-A score plus its set-E score starts the curve on the 80. A lineage in the middle of a test round gets its
        first score on the 80 from that round's test, at the end of the round. If the start is 64 or more, it is
        confirmed as any pass (unless that network already had its confirmation at that round, or the bar is confirmed)."""
        last = self.rec["rounds"][-1] if self.rec["rounds"] else None
        if last is None or "test_solved" not in last:
            nxt = (last or {}).get("tasks", XM.POINTS[-1]) + 10
            log(f"exam_cont {self.field} {self.name}: moves to {self.test_label()} (owner, {SWITCH}); its first score on the "
                f"80 comes from the test at the end of this round ({nxt} training systems)")
            return
        rnd, tasks, a = last["round"], last["tasks"], last["test_solved"]
        E = self.extra_records()
        name = EXTRA_TEST[self.field]
        tE, = self.search_parts([(self.dir / f"r{rnd}_test{name}.json", E)], XM.TEST)
        e = self.judge_full(self.dir / f"r{rnd}_rollout{name}.json", tE, E, f"{rnd}{name}")
        n_a = len(self.test_records())
        ok, of = a + e, n_a + len(E)
        self.rec["tests"].append({"tasks": tasks, "solved": ok, "of": of, "set": self.test_name(), "A": a, name: e,
                                  "round": rnd, "cpu_hours": cpu_of(tE),
                                  "from": f"owner, {SWITCH}: the network of the round-{rnd} test (on A) tested on set {name}"})
        self.rec["test_switch"] = {"owner": SWITCH, "at_tasks": tasks, "round": rnd, "test_set": self.test_name(),
                                   "bar": TEST_BAR[self.field], "of": of}
        self.save_rec()
        log(f"exam_cont {self.field} {self.name}: starting score on {self.test_name()} {ok} of {of} at {tasks} training "
            f"systems (A {a} of {n_a}, {name} {e} of {len(E)}; the network of the round-{rnd} test)")
        confirmed = any(c["confirmed"] for c in self.rec["confirmations"])
        tried_here = [c for c in self.rec["confirmations"] if c["round"] == rnd]
        if ok >= TEST_BAR[self.field] and not confirmed and not tried_here:
            self.confirm(rnd, tasks)
            self.save_rec()

    def save_rec(self):
        (self.dir.parent / f"{self.name}.json").write_text(json.dumps(self.rec, default=float))

    def judge_full(self, path, t, recs, tag):
        """Option B with the horizon as written, one answer per system (the search's), cached in `path`: flows' test set
        and every confirmation set (newly drawn, all bounded). Returns the number of systems that pass."""
        if path.exists():
            rows = json.loads(path.read_text())
        else:
            by = {r["id"]: r for r in recs}
            jobs = []
            for y in t:
                if y["solved"]:
                    sol = [None] * len(by[y["id"]]["structure"])
                    for e in y["equations"]:
                        sol[int(e["eq"])] = e["solution"]
                    jobs.append((by[y["id"]], self.rung, self.seed, int(by[y["id"]]["k"]), {(self.name, tag): sol}))
            rows = [x for part in self.quick().map(confirm_judge_job, jobs) for x in part]   # owner, 28 Dec: quick pool
            path.write_text(json.dumps(rows, default=float))
        passed = {r["id"] for r in rows if r.get("passes") and r.get("tag") != "reference"}
        for y in t:
            y["solved_strict"] = y["id"] in passed
        return len(passed)

    def start_score(self, test):
        """Owner, 22 Dec 2026: the exam's 30-task network (and library) re-tested on the field's new test set; the score
        starts the learning curve, and the stopping rule's best counts from it. Runs before the continuation's first
        round is done, so the lineage's prior is still the exam's at 30 tasks."""
        assert not self.rec["rounds"], "the start score needs the exam's 30-task state"
        name = TEST_SET[self.field]
        t = self.search(self.dir / f"r2{name}_test.json", test, *XM.TEST)
        ok = self.judge_full(self.dir / f"r2{name}_rollout.json", t, test, f"start{name}")
        self.rec["tests"].append({"tasks": XM.POINTS[-1], "solved": ok, "set": name, "cpu_hours": cpu_of(t),
                                  "from": "the exam's 30-task network re-tested"})
        self.save_rec()
        log(f"exam_cont {self.field} {self.name}: {self.test_label()} {ok} of {len(test)} at {XM.POINTS[-1]} training systems "
            f"(the exam's 30-task network re-tested: the new starting point; test3 at 30 was {self.rec['test3_history'][-1]['solved']})")
        if ok >= BAR:                                            # the mastery rule: a first pass is confirmed on new systems
            self.confirm(2, XM.POINTS[-1])
            self.save_rec()

    def all_tasks(self):
        allt = LD.C.records("train", self.field)
        order = random.Random(f"step2-{self.field}-s{self.seed}").sample(allt, len(allt))
        if not QUICK:
            first = random.Random(f"step2-{self.field}-s{self.seed}").sample(allt, XM.POINTS[-1])
            assert [r["id"] for r in order[:len(first)]] == [r["id"] for r in first], "the exam's 30 tasks must come first"
        extra = CONT / "train_extra" / f"{self.field}.json"
        if extra.exists():
            more = json.loads(extra.read_text())
            order += random.Random(f"extra-{self.field}-s{self.seed}").sample(more, len(more))
        return order

    def more_tasks(self, n=50):
        """The field's training tasks are used up while the lineage still improves: n more from the field's generator."""
        import g2h_draw as GD
        with _TRAIN_LOCK:
            p = CONT / "train_extra" / f"{self.field}.json"
            have = json.loads(p.read_text()) if p.exists() else []
            if len(have) >= n * (1 + len(have) // n) and have:
                return
            old = saved_keys()
            k0 = 100 + len(have)
            recs = [r for r in self.quick().map(GD.job, [("train", self.field, k) for k in range(k0, k0 + n)])
                    if r.get("status") == "accepted" and LD.data_key(r["bursts"]) not in old]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(have + recs))
            log(f"exam_cont {self.field}: {len(recs)} more training systems drawn from the field's generator")

    def confirm(self, rnd, tasks):
        seen = {c["set"] for c in self.rec["confirmations"]} | self.test_names()   # flows: A and E are the test set
        name = next(chr(c) for c in range(ord("A"), ord("Z") + 1) if chr(c) not in seen)
        p, t0 = CONT / "confirm" / f"{self.field}-{name}.json", time.time()
        if p.exists():                                           # owner, 28 Dec: a saved set is read at once, no lock
            recs, how = json.loads(p.read_text()), "saved"
        else:                                                    # only a set that must be drawn takes the lock;
            with _SETS_LOCK:                                     # drawn and vetted in the quick pool (owner, 28 Dec)
                recs = draw_set(self.field, name, self.quick())
            how = f"ready after {(time.time() - t0) / 60:.1f} min"
        log(f"exam_cont {self.field} {self.name}: confirmation on set {name} started at {tasks} training systems "
            f"(set {how})")
        for r in recs:
            self.recs[r["id"]] = r
        t = self.search(self.dir / f"confirm{name}_test.json", recs, *XM.TEST)
        n = self.judge_full(self.dir / f"confirm{name}_rollout.json", t, recs, f"confirm{name}")
        c = {"set": name, "round": rnd, "tasks": tasks, "solved": n, "of": len(recs), "confirmed": n >= BAR}
        self.rec["confirmations"].append(c)
        log(f"exam_cont {self.field} {self.name}: confirmation set {name} at {tasks} training systems: {n} of {len(recs)} "
            f"-> {'BAR CONFIRMED' if n >= BAR else 'not confirmed; it keeps training'}")

    def run_continue(self):
        try:
            self._run_continue()
        except Exception as ex:
            import traceback
            log(f"exam_cont {self.field} {self.name}: ERROR {type(ex).__name__}: {ex}\n{traceback.format_exc()}")
            raise

    def _run_continue(self):
        self.setup()
        if self.rec.get("stopped"):
            log(f"exam_cont {self.field} {self.name}: already stopped ({self.rec['stopped']})")
            return
        test = self.test_records()
        for r in LD.C.records("train", self.field) + self.all_tasks() + test:   # every record a solved system may need
            self.recs[r["id"]] = r
        if not self.rec["tests"]:                                # flows (owner, 22 Dec): the 30-task network on set A first
            self.start_score(test)
        if self.field in EXTRA_TEST and not self.curve():        # flows (owner, 2 Jan 2027): the start on A plus E
            self.start_80()
        rnd = 2 + len(self.rec["rounds"])
        while True:
            tasks = self.all_tasks()
            lo = XM.POINTS[-1] + 10 * (rnd - 2)
            if lo + 10 > len(tasks):
                self.more_tasks()
                tasks = self.all_tasks()
            if self.arm in LEARNER_ARMS:
                GATE.learner_started(self.field, self.seed, self.arm, lo + 10)
            else:                                                # owner, 20 Dec: the reference arms follow the learners
                go = GATE.reference_next(self.field, self.seed, lo + 10)
                if go != "go":
                    self.rec["stopped"] = (f"the last learner arm of {self.field} s{self.seed} stopped at {go[1]} training "
                                           f"systems; this reference arm ran the same")
                    self.rec["stopped_at"] = lo
                    self.save()
                    log(f"exam_cont {self.field} {self.name}: STOPPED: {self.rec['stopped']}")
                    return
            rnd += 1
            t_round = time.time()
            batch = tasks[lo:lo + 10]
            for r in tasks[:lo + 10]:
                self.recs[r["id"]] = r
            for r in batch:
                if r["id"] not in self.tried:
                    self.tried.append(r["id"])
            mine = [r["id"] for r in tasks[:lo + 10]]
            w = self.search(self.dir / f"r{rnd}_wake.json", batch, *XM.WAKE)
            self.add(w)
            self.learn()
            if self.canon:
                cp = CONT / "canon" / f"{self.arm}-s{self.seed}.pkl"
                cp.parent.mkdir(parents=True, exist_ok=True)
                tmp = cp.with_name(cp.name + f".{self.field}.tmp")
                tmp.write_bytes(pickle.dumps(dict(self.canon)))
                tmp.replace(cp)
            pool_ = self.unsolved(mine)
            before = {(s, i) for s in pool_ for i in self.sols.get(s, {})}
            ra = self.search(self.dir / f"r{rnd}_reanalyse.json", [self.recs[s] for s in pool_], *XM.REANALYSE) if pool_ else []
            self.add(ra)
            new_eq = sum(1 for s in pool_ for i in self.sols.get(s, {}) if (s, i) not in before)
            n_tasks = lo + 10
            rec = {"round": rnd, "tasks": n_tasks, "wake_solved": sum(y["solved"] for y in w), "wake": len(w),
                   "reanalyse": {"re_searched": len(pool_), "new_equations": new_eq},
                   "cpu_hours": {"wake": cpu_of(w), "reanalyse": cpu_of(ra)}}
            if (n_tasks - XM.POINTS[-1]) % SPACING == 0:
                ok, new_best, cpu, since, parts = self.run_test(rnd, n_tasks, test)
                rec.update(test_solved=ok, new_best=new_best, tests_without_new_best=since, test_set=self.test_name(),
                           test_of=self.curve()[-1].get("of", len(test)), **parts)
                rec["cpu_hours"]["test"] = cpu
            rec["seconds"] = time.time() - t_round
            self.rec["rounds"].append(rec)
            self.save()
            split = ", ".join(f"{k} {rec[k]}" for k in ("A", EXTRA_TEST.get(self.field)) if k and k in rec)
            log(f"exam_cont {self.field} {self.name} round {rnd} ({n_tasks} training systems): training solved "
                f"{rec['wake_solved']} of {rec['wake']}; Reanalyse {len(pool_)} re-searched, {new_eq} equations newly solved"
                + (f"; {self.test_label()} {rec['test_solved']} of {rec['test_of']}{f' ({split})' if split else ''}"
                   f"{' (new best)' if rec['new_best'] else ''}; tests without a new best {rec['tests_without_new_best']}"
                   if "test_solved" in rec else "; no test this round"))
            if self.arm in LEARNER_ARMS and rec.get("tests_without_new_best", 0) >= MAX_SINCE:
                self.rec["stopped"] = f"three tests in a row without a new best (at {n_tasks} training systems)"
                self.rec["stopped_at"] = n_tasks
                self.save()
                GATE.learner_stopped(self.field, self.seed, self.arm, n_tasks)
                log(f"exam_cont {self.field} {self.name}: STOPPED: {self.rec['stopped']}")
                return
            if QUICK:
                return

    def run_test(self, rnd, n_tasks, test):
        """One test on the field's test set: searched, judged (one answer per system), a confirmation if the lineage
        first reaches the bar, and the tests since the last new best on that test set. Flows (owner, 2 Jan 2027): A and
        E searched at once, each half cached and judged in its own files, the score is their sum (of 80, bar 64).
        (score, new best?, CPU hours, tests since, {half: score})"""
        parts, halves = [(self.dir / f"r{rnd}_test.json", test)], {}
        if self.field in EXTRA_TEST:
            name = EXTRA_TEST[self.field]
            E = self.extra_records()
            parts.append((self.dir / f"r{rnd}_test{name}.json", E))
        res = self.search_parts(parts, XM.TEST)
        t = res[0]
        if TEST_SET[self.field] == "test3":
            ok = self.strict(rnd, t, test)                       # as in the exam (retroactive rule; all bounded)
        else:
            ok = self.judge_full(self.dir / f"r{rnd}_rollout.json", t, test, rnd)
        entry = {"tasks": n_tasks, "solved": ok, "round": rnd}
        if self.field in EXTRA_TEST:
            e = self.judge_full(self.dir / f"r{rnd}_rollout{name}.json", res[1], E, f"{rnd}{name}")
            halves = {TEST_SET[self.field]: ok, name: e}
            entry = {"tasks": n_tasks, "solved": ok + e, "of": len(test) + len(E), "set": self.test_name(), **halves,
                     "round": rnd}
        cur = self.curve()
        best = max([x["solved"] for x in cur] or [-1])
        self.rec["tests"].append(entry)
        score = entry["solved"]
        confirmed = any(c["confirmed"] for c in self.rec["confirmations"])
        tried_since = [c for c in self.rec["confirmations"] if c["round"] == rnd]
        if score >= TEST_BAR[self.field] and not confirmed and not tried_since:
            self.confirm(rnd, n_tasks)
        cur = self.curve()
        since = 0
        for i in range(len(cur) - 1, -1, -1):
            if cur[i]["solved"] > max([y["solved"] for y in cur[:i]] or [-1]):
                break
            since += 1
        return score, score > best, sum(cpu_of(x) for x in res), since, halves


def rss_gb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 2 ** 20
    return 0.0


import ctypes                                                    # noqa: E402
_LIBC = ctypes.CDLL("libc.so.6")
QUICK_WORKERS = int(os.environ.get("EXAM_QUICK_WORKERS", "4"))    # owner, 27 Dec: examples, canonical forms, tables
SLOT_HOLD = 0 if QUICK else 600                                  # owner, 25 Dec: resumed batches queue in their waiting order


def cpu_of(res):
    return sum((e.get("cpu_seconds") or 0) for y in res for e in y.get("equations", [])) / 3600


LEARNER_ARMS, REFERENCE_ARMS = ("blend", "net"), ("ctrl", "fresh")


class GroupGate:
    """Owner, 20 Dec 2026: only the learner arms (blend, network alone) decide when to stop, by the logged rule. The fresh
    network and the made-up control of the same field and seed run the same training systems, on the same test schedule,
    and stop when the last learner arm of that field and seed stops, so every arm is compared at the same experience. A
    reference arm starts the round that brings it to n training systems only once a learner arm of its field and seed has
    started that round (so it never runs past the learners), or, once both learner arms have stopped, if n is at most the
    later stopping point."""

    def __init__(self):
        self.cv = threading.Condition()
        self.reached, self.stopped = {}, {}

    def load(self, field, seed, arm, rec):
        """Resume: a learner arm's progress from its saved record."""
        with self.cv:
            n = max([XM.POINTS[-1]] + [x["tasks"] for x in rec.get("rounds", [])])
            self.reached.setdefault((field, seed), {})[arm] = n
            if rec.get("stopped_at") is not None:
                self.stopped.setdefault((field, seed), {})[arm] = int(rec["stopped_at"])
            self.cv.notify_all()

    def learner_started(self, field, seed, arm, n):
        with self.cv:
            d = self.reached.setdefault((field, seed), {})
            d[arm] = max(n, d.get(arm, 0))
            self.cv.notify_all()

    def learner_stopped(self, field, seed, arm, n):
        with self.cv:
            self.stopped.setdefault((field, seed), {})[arm] = n
            self.cv.notify_all()

    def reference_next(self, field, seed, n, poll=300):
        """'go' or ('stop', the later learner's stopping point); waits until one of them is decided."""
        with self.cv:
            while True:
                r, st = self.reached.get((field, seed), {}), self.stopped.get((field, seed), {})
                if any(v >= n for v in r.values()):
                    return "go"
                if all(a in st for a in LEARNER_ARMS):
                    last = max(st[a] for a in LEARNER_ARMS)
                    return "go" if n <= last else ("stop", last)
                self.cv.wait(timeout=poll)


GATE = GroupGate()


def report():
    import statistics as stt
    print(f"== The exam continued: held-out systems solved after every {SPACING} training systems; reaction networks on "
          f"test3 (of 40, bar {TEST_BAR['reactions_L1']}), flows on set A (of 40, 22 Dec to {SWITCH}) and then on A+E (of 80, "
          f"bar {TEST_BAR['flows_L1']}; owner, {SWITCH}: the switch is marked '|'); test3 history in brackets")
    for f in XM.FIELDS:
        for arm in XM.ARMS:
            for s in XM.SEEDS:
                p = CONT / f / f"{arm}-s{s}.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                if not r["tests"]:
                    continue
                now = [x for x in r["tests"] if x.get("set") == "A+E"] if f in EXTRA_TEST else r["tests"]
                before = [x for x in r["tests"] if x not in now]
                curve = " ".join(f"{x['tasks']}:{x['solved']}" for x in before)
                if f in EXTRA_TEST:
                    curve = (f"A {curve} | A+E " + " ".join(f"{x['tasks']}:{x['solved']} (A {x['A']}, E {x['E']})" for x in now)
                             if now else f"A {curve} | A+E not yet")
                old = " ".join(f"{x['tasks']}:{x['solved']}" for x in r.get("test3_history") or [])
                hist = f" [test3 {old}]" if old else ""
                counted = now or before
                best = max(counted, key=lambda x: (x["solved"], -x["tasks"]))
                bar_at = TEST_BAR[f] if (f not in EXTRA_TEST or now) else BAR
                bar = next((x["tasks"] for x in counted if x["solved"] >= bar_at), None)
                conf = next((c["tasks"] for c in r["confirmations"] if c["confirmed"]), None)
                print(f"{f} {arm}-s{s}: {curve}{hist}; best {best['solved']} at {best['tasks']}; bar {bar_at} on the test set at "
                      f"{bar}; bar confirmed at {conf}; confirmations {[(c['set'], c['solved']) for c in r['confirmations']]}; "
                      f"{r['stopped'] or 'running'}")


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers, step = int(sys.argv[1]), sys.argv[2]
    if step in ("run", "quick"):
        if step == "quick":
            assert QUICK, "run the quick check with EXAM_CONT_QUICK=1 (its own output folder)"
        gpus = XM.XC.FreeGPUs(say=log)
        if SLOT_HOLD:                                            # resumed batches queue first, by when they began waiting
            LD._DREAM_SEM.hold_until(time.time() + SLOT_HOLD)
        log(f"exam_cont{' (QUICK)' if QUICK else ''}: fields {XM.FIELDS}, arms {XM.ARMS}, seeds {XM.SEEDS}; test every {SPACING} "
            f"training systems; stop after {MAX_SINCE} tests without a new best; bar {BAR} (confirmed on new sets); wake "
            f"{XM.WAKE}, test {XM.TEST}, Reanalyse {XM.REANALYSE}; time limit {LD.C.TIME_CAP:.0f} CPU-s per system; workers {workers} "
            f"(and {QUICK_WORKERS} for quick jobs)")
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool, \
                ProcessPoolExecutor(QUICK_WORKERS, mp_context=get_context("spawn")) as quick_pool:
            if step == "quick":
                lins = [ContinueLineage(a, 1, os.environ.get("QUICK_FIELD", "reactions_L1"), pool, gpus)
                        for a in os.environ.get("QUICK_ARMS", "net").split(",")]
            else:
                lins = [ContinueLineage(arm, s, f, pool, gpus) for f in XM.FIELDS for s in XM.SEEDS for arm in XM.ARMS]
            for x in lins:                                       # owner, 27 Dec: quick jobs in a pool of their own
                x.quick_pool = quick_pool
            for x in lins:                                       # resume: the learner arms' progress, for the gate
                rp = CONT / x.field / f"{x.name}.json"
                if x.arm in LEARNER_ARMS and rp.exists():
                    GATE.load(x.field, x.seed, x.arm, json.loads(rp.read_text()))
            threads = [threading.Thread(target=x.run_continue, name=f"{x.field}-{x.name}") for x in lins]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        log("exam_cont: all lineages finished")
    elif step == "sets":
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            for f in XM.FIELDS:
                for name in ("A", "B"):
                    draw_set(f, name, pool, n=2 if QUICK else N_SET)
    elif step == "report":
        report()


if __name__ == "__main__":
    main()
