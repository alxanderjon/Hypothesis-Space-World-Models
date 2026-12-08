"""The final exam (step g of the ladder plan of 15 November). Design, pass rule and cost: research log, 6 December,
"Proposal: the final exam (step g)"; approved by the owner on 8 December 2026 with: test set test3 (40 systems per field,
used before only by step 2); own practice problems only (each arm trains on its solved equations and its own practice
problems built from the pieces it has solved; no teacher problems from the ladder or from the fields' generators); 1,000
practice problems per round; both tests at the full 3,000 tries; the checker's and the search's retry rules in place;
every free resource used as it frees up.

How it measures the end goal: whole held-out systems solved under the definition of solved in CLAUDE.md (option B;
test3 was drawn before 23 November, so it is judged retroactively: each test start counts while the true system stays
bounded, for at least one time constant), at 10 and at 30 training tasks, per arm and seed. Accumulation: the learner
arms against a fresh network and against the made-up-systems control (pass rule in the log). Equations solved, 3- and
4-term equations, systems solved within 300 tries, misses by type and tries per solve are reported too (proxies).

Fields: reaction networks and flows (4 variables; equations of 3 or 4 terms). Arms, 3 seeds each, a lineage per field:
  blend - the confidence blend (network and library) from its final q43r state (seed s from seed s);
  net   - the network alone from its final q43r state;
  ctrl  - the made-up-systems control (exam_ctrl.py: a history matched to the blend's, on made-up systems), blend-like;
  fresh - a fresh network (the size grammar until its first training).
Per lineage: its seed's own 30 of the field's 100 training tasks, in its own order (step 2's draw; seed 3 by the same
rule). Round 1: tasks 1-10 searched (3,000 tries per equation, thorough cap 600); learning (its solved equations
replayed and 1,000 of its own piece-balanced practice problems with 3-4 terms per equation; 4,500 updates, every arm the
same); library rebuild (blend-like arms); Reanalyse (the field's tasks it has not solved, 1,000 tries, cap 200); test on
the 40 test3 systems (3,000 tries, cap 600), judged under option B. Round 2: tasks 11-30, the same; test at 30 tasks.
Afterwards, separately: the 28-system forgetting test on the 24 final checkpoints.
Usage: exam.py <workers> <run|report>   (EXAM_SMOKE=1: smoke test, 1 field, 1 seed, tiny budgets)"""

import collections
import json
import os
import pickle
import random
import sys
import threading
import time
from pathlib import Path

SMOKE = os.environ.get("EXAM_SMOKE") == "1"
os.environ.setdefault("G2H_RUN", "ladder")
os.environ["ROLLOUT_FULL"] = "0"                                 # test3: drawn before 23 November (retroactive rule)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder as LD                                              # noqa: E402
import exam_ctrl as XC                                           # noqa: E402

EXAM = LD.G2H / ("exam_smoke" if SMOKE else "exam")
FIELDS = ("reactions_L1", "flows_L1") if not SMOKE else ("reactions_L1",)
ARMS = ("blend", "net", "ctrl", "fresh")
ARM_NAMES = {"blend": "confidence blend", "net": "network alone", "ctrl": "made-up control", "fresh": "fresh network"}
SEEDS = (1, 2, 3) if not SMOKE else (1,)
POINTS = (10, 30) if not SMOKE else (1, 2)
WAKE, TEST, REANALYSE = ((3000, 600), (3000, 600), (1000, 200)) if not SMOKE else ((100, 20), (50, 10), (20, 4))
N_TEST = 40 if not SMOKE else 2
for _f in ("reactions_L1", "flows_L1"):                         # the settings ladder.Lineage.learn reads
    LD.RUNGS[f"exam-{_f}"] = {"d": 4, "terms": (3, 4), "levels": LD._ALL, "own_dreams": 1000 if not SMOKE else 4,
                              "steps": 4500 if not SMOKE else 10, "after": "q43r", "n_test": N_TEST,
                              "change": f"the final exam: {_f}, own practice problems only"}
_LOG = threading.Lock()
_BASE_EX, _CANON, _CANON_LOCKS, _BLOCK = {}, {}, collections.defaultdict(threading.Lock), threading.Lock()


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    EXAM.mkdir(parents=True, exist_ok=True)
    with _LOG, open(EXAM / "progress.log", "a") as f:
        f.write(line + "\n")


LD.log = log                                                     # the lineages' messages go to the exam's log


class Examples(collections.ChainMap):
    """A lineage's training examples: its own (saved in its examples.pkl) over those of the history it starts from
    (read only, shared by the arm's two field lineages)."""

    def __reduce__(self):
        return (dict, (dict(self.maps[0]),))


def base_examples(arm, s):
    with _BLOCK:
        if (arm, s) not in _BASE_EX:
            p = Path(json.loads((XC.BASE / f"ctrl-s{s}.state.json").read_text())["examples"]) if arm == "ctrl" \
                else LD.OUT / "q43r" / f"{arm}-s{s}" / "examples.pkl"
            _BASE_EX[(arm, s)] = pickle.loads(p.read_bytes())
        return _BASE_EX[(arm, s)]


class ExamLineage(LD.Lineage):
    def __init__(self, arm, seed, field, pool, gpus):
        self.arm, self.seed, self.field, self.pool, self.gpus = arm, seed, field, pool, gpus
        self.rung, self.d, self.name = f"exam-{field}", 4, f"{arm}-s{seed}"
        self.dir = EXAM / field / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sols, self.recs, self.tried = {}, {}, []
        self.net, self.tables, self.n_learn = None, {}, 0
        self.canon = _CANON.setdefault((arm, seed), {})       # canonical forms: shared by the arm's two field lineages
        self.rec_files = []
        self.examples_path = self.dir / "examples.pkl"
        self.examples = None
        self.rec = {"arm": arm, "seed": seed, "field": field, "rounds": []}

    def setup(self):
        """The starting state (ctrl: waits for its made-up history) and the training examples."""
        base = {}
        if self.arm != "fresh":
            if self.arm == "ctrl":
                p = XC.BASE / f"ctrl-s{self.seed}.state.json"
                while not p.exists():
                    time.sleep(300)
                st = json.loads(p.read_text())
            else:
                st = json.loads((LD.OUT / "q43r" / f"{self.arm}-s{self.seed}.state.json").read_text())
            self.sols = {k: {int(e): v for e, v in d.items()} for k, d in st["sols"].items()}
            self.tried, self.net = list(st["tried"]), st["net"]
            self.tables = {int(k): v for k, v in st["tables"].items()}
            for f in st["record_files"]:
                self.add_records(f)
            base = base_examples(self.arm, self.seed)
        own = pickle.loads(self.examples_path.read_bytes()) if self.examples_path.exists() else {}
        self.examples = Examples(own, base)
        self.rec["start"] = self.start_info()

    def tasks(self):
        allt = LD.C.records("train", self.field)
        return allt[:POINTS[-1]] if SMOKE else random.Random(f"step2-{self.field}-s{self.seed}").sample(allt, POINTS[-1])

    def spec(self):
        if self.net is None:
            return ("grammar", self.size_tables())
        if self.arm in ("blend", "ctrl"):                       # the made-up control runs blend-like (ladder.BLEND_LIKE
            return ("confidence", self.net, self.tables)        # does not name it)
        return ("net", self.net)

    def learn(self):
        if not self.sols:                                        # nothing solved yet (a fresh network): nothing to train on
            self.n_learn += 1
            log(f"exam {self.field} {self.name} learn{self.n_learn}: nothing solved yet, so no examples; no training this round")
            return
        super().learn()
        if self.arm == "ctrl":                                   # blend-like: its library rebuilt after each learning
            self.rebuild_library(f"learn{self.n_learn}")

    def rebuild_library(self, tag):
        with _CANON_LOCKS[(self.arm, self.seed)]:              # the arm's two field lineages share canonical forms
            super().rebuild_library(tag)

    def save(self):
        (self.dir.parent / f"{self.name}.json").write_text(json.dumps(self.rec, default=float))
        st = {"sols": self.sols, "tried": self.tried, "net": self.net, "tables": self.tables, "record_files": self.rec_files}
        (self.dir.parent / f"{self.name}.state.json").write_text(json.dumps(st))

    def run_exam(self):
        try:
            self._run_exam()
        except Exception as ex:                                  # one lineage's failure stops only that lineage
            import traceback
            log(f"exam {self.field} {self.name}: ERROR {type(ex).__name__}: {ex}\n{traceback.format_exc()}")
            raise

    def _run_exam(self):
        self.setup()
        tasks = self.tasks()
        test = LD.C.records("test3", self.field)[:N_TEST]
        for r in tasks + test:
            self.recs[r["id"]] = r
        mine = []
        for rnd, (lo, hi) in enumerate(((0, POINTS[0]), (POINTS[0], POINTS[1])), start=1):
            t_round = time.time()
            batch = tasks[lo:hi]
            for r in batch:
                if r["id"] not in self.tried:
                    self.tried.append(r["id"])
            mine += [r["id"] for r in batch]
            w = self.search(self.dir / f"r{rnd}_wake.json", batch, *WAKE)
            self.add(w)
            self.learn()                                         # own practice problems, replay, 4,500 updates; library
            pool_ = self.unsolved(mine)                          # Reanalyse: the field's unsolved tasks, newest prior
            before = {(s, i) for s in pool_ for i in self.sols.get(s, {})}
            ra = self.search(self.dir / f"r{rnd}_reanalyse.json", [self.recs[s] for s in pool_], *REANALYSE) if pool_ else []
            self.add(ra)
            new_eq = sum(1 for s in pool_ for i in self.sols.get(s, {}) if (s, i) not in before)
            new_sys = sum(1 for s in pool_ if s not in self.unsolved([s]))
            t = self.search(self.dir / f"r{rnd}_test.json", test, *TEST)
            ok_rec = sum(y["solved"] for y in t)
            ok = self.strict(rnd, t, test)                       # option B (retroactive rule), with the retry rule
            solved_ids = {y["id"] for y in t if y.get("solved_strict")}
            misses = LD.classify_misses(t, {r["id"]: r for r in test}, solved_ids)
            (self.dir / f"r{rnd}_misses.json").write_text(json.dumps(misses, default=float))
            miss_counts = dict(collections.Counter(m["class"] for m in misses))
            self.rec["rounds"].append({"round": rnd, "tasks": POINTS[rnd - 1], "wake_solved": sum(y["solved"] for y in w),
                                       "wake": len(w), "test_solved": ok, "test_solved_recordings": ok_rec,
                                       "reanalyse": {"re_searched": len(pool_), "new_equations": new_eq, "new_systems": new_sys},
                                       "misses": miss_counts, "seconds": time.time() - t_round})
            self.save()
            log(f"exam {self.field} {self.name} round {rnd} ({POINTS[rnd - 1]} tasks): training solved {sum(y['solved'] for y in w)} "
                f"of {len(w)}; Reanalyse {len(pool_)} re-searched, {new_eq} equations and {new_sys} systems newly solved; held-out "
                f"{ok} of {len(t)} under the definition ({ok_rec} on the recordings); misses {miss_counts or 'none'}")
        log(f"exam {self.field} {self.name}: done")


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers, step = int(sys.argv[1]), sys.argv[2]
    if step == "run":
        gpus = XC.FreeGPUs(say=log)
        log(f"the final exam{' (SMOKE)' if SMOKE else ''}: fields {FIELDS}, arms {ARMS}, seeds {SEEDS}; tasks {POINTS}; wake "
            f"{WAKE}, test {TEST}, Reanalyse {REANALYSE}; time limit {LD.C.TIME_CAP:.0f} CPU-s per system; workers {workers}; "
            f"checker retries {os.environ.get('CHECK_RETRIES', '5')}, search order retries {os.environ.get('SEARCH_ORDER_RETRIES', '2')}")
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            lins = [ExamLineage(arm, s, f, pool, gpus) for f in FIELDS for s in SEEDS for arm in ARMS]
            threads = [threading.Thread(target=x.run_exam, name=f"{x.field}-{x.name}") for x in lins]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        log("the final exam: all lineages finished")
    elif step == "report":
        import exam_report
        exam_report.main(EXAM)


if __name__ == "__main__":
    main()
