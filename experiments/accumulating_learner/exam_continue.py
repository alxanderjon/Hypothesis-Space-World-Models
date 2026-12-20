"""The exam continued with no cap on experience (owner, 19 Dec 2026; design, stopping rule and test spacing in the
research log). The 24 exam lineages (blend, network alone, made-up control, fresh network; 3 seeds; both fields) resume
from their saved state at 30 tasks and keep working through the field's training tasks in their own order (the exam's
seeded draw extended to all 100; more are drawn from the field's generator if a lineage runs out while still improving).
Every round, for every arm alike: 10 new training tasks searched (3,000 tries, cap 600); learning (replay and 1,000 own
practice problems, 4,500 updates; the library rebuilt for blend-like arms); Reanalyse (unsolved tasks, 1,000 tries).
Test on test3 (40 systems, 3,000 tries, judged as in the exam) after every SPACING training systems. A lineage stops after
three tests in a row without a new best (best counted from the judged results, including the exam's tests at 10 and 30
tasks). When a lineage first reaches 32 of 40 on test3 (or again after a failed confirmation), it is tested once on the
next confirmation set of its field it has not seen (A, B, C, ...: 40 newly drawn systems from test3's generator, bounded
and judgeable, judged with the full horizon); 32 or more confirms the bar. Reaching the bar does not stop a lineage.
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
    import rollout_check as RC
    RC.FULL = True                                               # newly drawn and bounded: the horizon as written
    return RC.check_job(args)


def saved_keys():
    import confirm_mastery as CM
    keys = CM.all_keys()
    for p in sorted((CONT / "confirm").glob("*.json")) if (CONT / "confirm").exists() else []:
        keys |= {LD.data_key(r["bursts"]) for r in json.loads(p.read_text())}
    return keys


def draw_set(field, name, pool, n=N_SET):
    """Confirmation set `name` (A, B, C, ...) of a field: drawn, fresh, vetted (bounded from all 20 test starts, judgeable)."""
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
        recs = list(pool.map(GD.job, [(f"confirm3{name}", field, k) for k in ks]))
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
    p.write_text(json.dumps(kept))
    log(f"confirmation set {field}-{name}: {len(kept)} systems kept; {stats} ({time.time() - t0:.0f}s)")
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
            self.rec = {"arm": self.arm, "seed": self.seed, "field": self.field, "spacing": SPACING, "rounds": [],
                        "tests": [{"tasks": 10, "solved": judged_score(self.src / "r1_rollout.json"), "from": "exam"},
                                  {"tasks": 30, "solved": judged_score(self.src / "r2_rollout.json"), "from": "exam"}],
                        "confirmations": [], "stopped": None}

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
            recs = [r for r in self.pool.map(GD.job, [("train", self.field, k) for k in range(k0, k0 + n)])
                    if r.get("status") == "accepted" and LD.data_key(r["bursts"]) not in old]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(have + recs))
            log(f"exam_cont {self.field}: {len(recs)} more training systems drawn from the field's generator")

    def confirm(self, rnd, tasks):
        seen = {c["set"] for c in self.rec["confirmations"]}
        name = next(chr(c) for c in range(ord("A"), ord("Z") + 1) if chr(c) not in seen)
        with _SETS_LOCK:
            recs = draw_set(self.field, name, self.pool)
        for r in recs:
            self.recs[r["id"]] = r
        t = self.search(self.dir / f"confirm{name}_test.json", recs, *XM.TEST)
        jobs = []
        for y in t:
            if y["solved"]:
                sol = [None] * len(self.recs[y["id"]]["structure"])
                for e in y["equations"]:
                    sol[int(e["eq"])] = e["solution"]
                jobs.append((self.recs[y["id"]], self.rung, self.seed, int(self.recs[y["id"]]["k"]), {(self.name, f"confirm{name}"): sol}))
        rows = [x for part in self.pool.map(confirm_judge_job, jobs) for x in part]
        (self.dir / f"confirm{name}_rollout.json").write_text(json.dumps(rows, default=float))
        n = len({r["id"] for r in rows if r.get("passes") and r.get("tag") != "reference"})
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
        test = LD.C.records("test3", self.field)[:XM.N_TEST]
        for r in LD.C.records("train", self.field) + self.all_tasks() + test:   # every record a solved system may need
            self.recs[r["id"]] = r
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
                t = self.search(self.dir / f"r{rnd}_test.json", test, *XM.TEST)
                ok = self.strict(rnd, t, test)
                best = max(x["solved"] for x in self.rec["tests"])
                self.rec["tests"].append({"tasks": n_tasks, "solved": ok, "round": rnd})
                rec.update(test_solved=ok, new_best=ok > best)
                rec["cpu_hours"]["test"] = cpu_of(t)
                confirmed = any(c["confirmed"] for c in self.rec["confirmations"])
                tried_since = [c for c in self.rec["confirmations"] if c["round"] == rnd]
                if ok >= BAR and not confirmed and not tried_since:
                    self.confirm(rnd, n_tasks)
                since = 0
                for x in self.rec["tests"][::-1]:
                    if x["solved"] > max([y["solved"] for y in self.rec["tests"][:self.rec["tests"].index(x)]] or [-1]):
                        break
                    since += 1
                rec["tests_without_new_best"] = since
            rec["seconds"] = time.time() - t_round
            self.rec["rounds"].append(rec)
            self.save()
            log(f"exam_cont {self.field} {self.name} round {rnd} ({n_tasks} training systems): training solved "
                f"{rec['wake_solved']} of {rec['wake']}; Reanalyse {len(pool_)} re-searched, {new_eq} equations newly solved"
                + (f"; test3 {rec['test_solved']} of {XM.N_TEST}{' (new best)' if rec['new_best'] else ''}; tests without a new "
                   f"best {rec['tests_without_new_best']}" if "test_solved" in rec else "; no test this round"))
            if self.arm in LEARNER_ARMS and rec.get("tests_without_new_best", 0) >= MAX_SINCE:
                self.rec["stopped"] = f"three tests in a row without a new best (at {n_tasks} training systems)"
                self.rec["stopped_at"] = n_tasks
                self.save()
                GATE.learner_stopped(self.field, self.seed, self.arm, n_tasks)
                log(f"exam_cont {self.field} {self.name}: STOPPED: {self.rec['stopped']}")
                return
            if QUICK:
                return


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
    print(f"== The exam continued: held-out test3 systems solved (of 40) after every {SPACING} training systems")
    for f in XM.FIELDS:
        for arm in XM.ARMS:
            for s in XM.SEEDS:
                p = CONT / f / f"{arm}-s{s}.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                curve = " ".join(f"{x['tasks']}:{x['solved']}" for x in r["tests"])
                best = max(r["tests"], key=lambda x: (x["solved"], -x["tasks"]))
                bar = next((x["tasks"] for x in r["tests"] if x["solved"] >= BAR), None)
                conf = next((c["tasks"] for c in r["confirmations"] if c["confirmed"]), None)
                print(f"{f} {arm}-s{s}: {curve}; best {best['solved']} at {best['tasks']}; bar on test3 at {bar}; "
                      f"bar confirmed at {conf}; confirmations {[(c['set'], c['solved']) for c in r['confirmations']]}; "
                      f"{r['stopped'] or 'running'}")


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers, step = int(sys.argv[1]), sys.argv[2]
    if step in ("run", "quick"):
        if step == "quick":
            assert QUICK, "run the quick check with EXAM_CONT_QUICK=1 (its own output folder)"
        gpus = XM.XC.FreeGPUs(say=log)
        log(f"exam_cont{' (QUICK)' if QUICK else ''}: fields {XM.FIELDS}, arms {XM.ARMS}, seeds {XM.SEEDS}; test every {SPACING} "
            f"training systems; stop after {MAX_SINCE} tests without a new best; bar {BAR} (confirmed on new sets); wake "
            f"{XM.WAKE}, test {XM.TEST}, Reanalyse {XM.REANALYSE}; time limit {LD.C.TIME_CAP:.0f} CPU-s per system; workers {workers}")
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            if step == "quick":
                lins = [ContinueLineage(a, 1, "reactions_L1", pool, gpus) for a in os.environ.get("QUICK_ARMS", "net").split(",")]
            else:
                lins = [ContinueLineage(arm, s, f, pool, gpus) for f in XM.FIELDS for s in XM.SEEDS for arm in XM.ARMS]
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
