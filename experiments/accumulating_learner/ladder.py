"""The ladder (owner, 15 November; research log "Owner: build up slowly (a ladder, one change per rung)", and each rung's
design and mastery criterion, set before its run): rungs that each change one thing, starting from the mastered
curriculum. Arms: the confidence-weighted blend and the network alone, each continuing that seed's lineage (from the
curriculum, then from the previous rung), and a fresh network; 3 seeds; up to 3 rounds per rung (300, then retries at
1,000 and 3,000 structures per equation); after each round: learning, the held-out test, then Reanalyse (the standing
rule). Searches and networks are cached, so a restart resumes.
Usage: ladder.py <workers> <rung> <gen|run|report>   (environment: LADDER_SMOKE=1 for the smoke test)"""

import hashlib
import json
import math
import os
import pickle
import sys
import threading
import time
from collections import Counter
from pathlib import Path

SMOKE = os.environ.get("LADDER_SMOKE") == "1"
os.environ.setdefault("G2H_RUN", "ladder_smoke" if SMOKE else "ladder")
os.environ.setdefault("G2H_SHORTLIST", "2048")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import curriculum_check as CC                                    # noqa: E402  (the curriculum's pieces)
import curriculum_pilot as CP                                    # noqa: E402  (GrammarPrior)

C = CC.C
G2H = C.ROOT / "outputs/accumulating_learner/g2h"
OUT = C.RUN
RUNGS = {"a": {"d": 2, "terms": (3, 3), "levels": (1, 2, 3, 5, 6, 7), "change": "3 terms per equation", "after": None},
         "a1": {"d": 2, "terms": (3, 3), "levels": (1, 2, 3), "change": "3 terms per equation, only x, x*y, x^2", "after": None},
         "a1w": {"d": 2, "terms": (3, 3), "levels": (1, 2, 3), "change": "3 terms, only x, x*y, x^2; wake pool of 50", "after": None, "n_train": 50},
         "a2": {"d": 2, "terms": (3, 3), "levels": (1, 2, 3, 5, 6, 7), "change": "the rational pieces back (after a1w)", "after": "a1w",
                "n_train": 50, "rung_dreams": 1000},
         "b": {"d": 3, "terms": (1, 2), "levels": (1, 2, 3, 5, 6, 7), "change": "3 variables, 1-2 terms per equation (after a2)", "after": "a2",
               "n_train": 50, "rung_dreams": 1000, "steps": 4500},       # owner, 16 Nov: the same training updates for every arm
         "c": {"d": 3, "terms": (3, 3), "levels": (1, 2, 3, 5, 6, 7), "change": "3 variables, 3 terms per equation (after b)", "after": "b",
               "n_train": 50, "rung_dreams": 1000, "steps": 4500, "own_dreams": 1000}}   # owner, 16 Nov: piece-balanced own dreams replace the general ones
CONSTANT, HILL = 9, 10                                           # piece groups beyond the curriculum's levels 1-8
_E = (1, 2, 3, 5, 6, 7)
RUNGS.update({                                                   # owner, 17 Nov: the harder fields' pieces, one sub-rung each (e1+e2 combined)
    "e12": {"d": 3, "terms": (3, 3), "levels": _E + (4, CONSTANT), "new": (4, CONSTANT), "change": "the constant and x^3 (after c)",
            "after": "c", "n_train": 50, "rung_dreams": 1000, "steps": 4500, "own_dreams": 1000},
    "e3": {"d": 3, "terms": (3, 3), "levels": _E + (4, CONSTANT, 8), "new": (8,), "change": "x/(K+x^2) (after e12)",
           "after": "e12", "n_train": 50, "rung_dreams": 1000, "steps": 4500, "own_dreams": 1000},
    "e4": {"d": 3, "terms": (3, 3), "levels": _E + (4, CONSTANT, 8, HILL), "new": (HILL,), "change": "Hill activation x^2/(K+x^2) (after e3)",
           "after": "e3", "n_train": 50, "rung_dreams": 1000, "steps": 4500, "own_dreams": 1000}})
_ALL = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
_R = {"n_train": 50, "rung_dreams": 1000, "steps": 4500, "own_dreams": 1000}
RUNGS.update({                                                   # owner, 20 Nov: new pieces first at 2 variables, 1-2 terms; then climb
    "p8": dict(_R, d=2, terms=(1, 2), levels=(1, 2, 3, 4, 5, 6, 7, 9, 8), new=(8,), change="x/(K+x^2) at 2 variables, 1-2 terms (after e12)", after="e12"),
    "p10": dict(_R, d=2, terms=(1, 2), levels=_ALL, new=(HILL,), change="Hill x^2/(K+x^2) at 2 variables, 1-2 terms (after p8)", after="p8"),
    "q23": dict(_R, d=2, terms=(3, 3), levels=_ALL, change="all ten pieces, 2 variables, 3 terms (after p10)", after="p10"),
    "q31": dict(_R, d=3, terms=(1, 2), levels=_ALL, change="all ten pieces, 3 variables, 1-2 terms (after q23)", after="q23"),
    "q33": dict(_R, d=3, terms=(3, 3), levels=_ALL, change="all ten pieces, 3 variables, 3 terms (after q31)", after="q31"),
    "q41": dict(_R, d=4, terms=(1, 2), levels=_ALL, change="all ten pieces, 4 variables, 1-2 terms (after q33)", after="q33"),
    "q43": dict(_R, d=4, terms=(3, 3), levels=_ALL, change="all ten pieces, 4 variables, 3 terms (after q41)", after="q41")})
_GB = {"budgets": ((3000, 600), (3000, 600), (3000, 600)), "test_budget": (3000, 600), "reanalyse": (1000, 200)}
RUNGS["q41"].update(_GB, after="q33g", change="all ten pieces, 4 variables, 1-2 terms, generous budgets (after q33g)")   # owner, 21 Nov
RUNGS["q43"].update(_GB, change="all ten pieces, 4 variables, 3 terms, generous budgets (after q41)")
_G = {"budgets": ((3000, 600), (3000, 600), (3000, 600)), "test_budget": (3000, 600), "reanalyse": (1000, 200)}   # owner, 20 Nov: generous budgets
RUNGS.update({
    "q33g": dict(_R, **_G, d=3, terms=(3, 3), levels=_ALL, change="all ten pieces, 3 variables, 3 terms, generous budgets (after q31)", after="q31"),
    "q33a": dict(_R, **_G, d=3, terms=(3, 3), levels=_ALL, max_k=1, change="3 variables, 3 terms, at most one K term per equation, generous budgets (after q31)", after="q31"),
    "q33h": dict(_R, **_G, d=3, terms=(3, 3), levels=_ALL, change="all ten pieces, 3 variables, 3 terms, generous budgets (after q33a)", after="q33a")})
RUNGS["q43s"] = dict(_R, **_G, d=4, terms=(3, 3), levels=_ALL, strict=True, after="q41c",
                     change="q43 rerun under the strict rules: 4 variables, 3 terms, wide recordings, bounded systems, from q41's cleaned states")
_CS = dict(_R, **_G, d=2, terms=(1, 2), strict=True)            # owner, 25 Nov: the re-climb, curriculum levels as rungs
RUNGS.update({
    "cL5s": dict(_CS, levels=(1, 2, 3, 5), new=(5,), after="cL3",
                 change="re-climb: curriculum level 5, 1/(K+x), 2 variables, 1-2 terms, strict rules (from the end of level 3)"),
    "cL6s": dict(_CS, levels=(1, 2, 3, 5, 6), new=(6,), after="cL5s",
                 change="re-climb: curriculum level 6, x/(K+x), 2 variables, 1-2 terms, strict rules (after cL5s)"),
    "cL7s": dict(_CS, levels=(1, 2, 3, 5, 6, 7), new=(7,), after="cL6s",
                 change="re-climb: curriculum level 7, 1/(K+x^2), 2 variables, 1-2 terms, strict rules (after cL6s)")})
_RS = dict(_R, **_G, strict=True)                               # the re-climb's later rungs: the originals, strict
_E3 = _E + (4, CONSTANT)
RUNGS.update({
    "a1wr": dict(_RS, d=2, terms=(3, 3), levels=(1, 2, 3), after="cL7s", change="re-climb: a1w (2 variables, 3 terms, x, x*y, x^2), strict"),
    "a2r": dict(_RS, d=2, terms=(3, 3), levels=(1, 2, 3, 5, 6, 7), after="a1wr", change="re-climb: a2 (the rational pieces back), strict"),
    "br": dict(_RS, d=3, terms=(1, 2), levels=(1, 2, 3, 5, 6, 7), after="a2r", change="re-climb: b (3 variables, 1-2 terms), strict"),
    "cr": dict(_RS, d=3, terms=(3, 3), levels=(1, 2, 3, 5, 6, 7), after="br", change="re-climb: c (3 variables, 3 terms), strict"),
    "e12r": dict(_RS, d=3, terms=(3, 3), levels=_E3, new=(4, CONSTANT), after="cr", change="re-climb: e12 (the constant and x^3), strict"),
    "p8r": dict(_RS, d=2, terms=(1, 2), levels=(1, 2, 3, 4, 5, 6, 7, 9, 8), new=(8,), after="e12r",
                change="re-climb: p8 (x/(K+x^2) at 2 variables, 1-2 terms), strict"),
    "p10r": dict(_RS, d=2, terms=(1, 2), levels=_ALL, new=(HILL,), after="p8r", change="re-climb: p10 (Hill x^2/(K+x^2) at 2 variables), strict"),
    "q23r": dict(_RS, d=2, terms=(3, 3), levels=_ALL, after="p10r", change="re-climb: q23 (all ten pieces, 2 variables, 3 terms), strict"),
    "q31r": dict(_RS, d=3, terms=(1, 2), levels=_ALL, after="q23r", change="re-climb: q31 (all ten pieces, 3 variables, 1-2 terms), strict"),
    "q33gr": dict(_RS, d=3, terms=(3, 3), levels=_ALL, after="q31r", change="re-climb: q33g (all ten pieces, 3 variables, 3 terms), strict"),
    "q41r": dict(_RS, d=4, terms=(1, 2), levels=_ALL, after="q33gr", change="re-climb: q41 (all ten pieces, 4 variables, 1-2 terms), strict"),
    "q43r": dict(_RS, d=4, terms=(3, 3), levels=_ALL, after="q41r", change="re-climb: q43 (all ten pieces, 4 variables, 3 terms), strict")})
RUNGS["q43r"].update(arms=("blend", "net", "fresh", "hind", "match"), n_test=30,          # owner, 1 Dec
                     change="q43 (all ten pieces, 4 variables, 3 terms), strict; five arms with hindsight and matched; 30 held-out per seed")
OTHER = 99                                                       # piece type of the learner's terms that are no curriculum piece
SHARE_REAL = 0.30                                                # real solutions' share of training when rung dreams are used
SEEDS = (1, 2, 3) if not SMOKE else (1,)
ARMS = ("blend", "net", "fresh")
ARM_NAMES = {"blend": "confidence blend", "net": "network alone", "fresh": "fresh network", "hind": "hindsight",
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
    return math.ceil(0.8 * n_test_of(rung)) if not SMOKE else 1
N_TRAIN, N_TEST = (10, 10) if not SMOKE else (2, 2)
BUDGETS = ((300, 60), (1000, 200), (3000, 600)) if not SMOKE else ((20, 4), (30, 6), (40, 8))
TEST_BUDGET = BUDGETS[0]
REANALYSE = (100, 20) if not SMOKE else (10, 2)
MASTERY = 8 if not SMOKE else 1
N_FANT, STEPS = (50, 500) if not SMOKE else (2, 10)
DIMS = (2, 3, 4)
TOP, SHARE_TOP = 100, 0.95
CURRIC = {("blend", 1): ("cblend", "net-blend-s1", "cpilot/gen/systems-s1.json"),
          ("blend", 2): ("cblend", "net-blend-s2", "cpilot/gen/systems-s2.json"),
          ("blend", 3): ("cseed3", "net-blend-s3", "cseed3/gen/systems-s3.json"),
          ("net", 1): ("cpilot", "net-s1", "cpilot/gen/systems-s1.json"),
          ("net", 2): ("cpilot", "net-s2", "cpilot/gen/systems-s2.json"),
          ("net", 3): ("cseed3", "net-s3", "cseed3/gen/systems-s3.json")}
EARLIER = ["cpilot/gen", "curriculum/gen", "curriculum2/gen", "cseed3/gen"]
_LOCK = threading.Lock()
# Dreams are built in short-lived pools (rung c, 17 Nov): every simulated system loads a compiled library (compile_artifact)
# that is never unloaded, and long-lived workers hit the kernel's 65,530 memory-map limit, after which every build failed
# silently. A pool is replaced every DREAM_CHUNK dreams; at most DREAM_POOLS pools run at once.
DREAM_WORKERS = int(os.environ.get("LADDER_DREAM_WORKERS", "8"))   # 22 Nov: sized to what is free
DREAM_POOLS = int(os.environ.get("LADDER_DREAM_POOLS", "3"))
DREAM_CHUNK = 100
TMP_TRAIN = os.environ.get("LADDER_TMP")                        # 22 Nov: training files on another disk (owner: use both disks)
class FifoSemaphore:
    """A counting semaphore that serves waiting threads in the order they started waiting (owner, 17 Dec 2026). A released
    slot is handed straight to the longest-waiting thread, so the thread that released it cannot take it back first.
    threading.Semaphore allows that: in the exam one lineage kept a practice slot for its whole 1,000-problem batch
    (released and re-taken every 100 problems) while others waited 25-45 h. Since 22 Dec (owner) dream_map holds a slot
    for a whole batch, taken once in waiting order."""

    def __init__(self, value):
        self._lock = threading.Lock()
        self._free = value
        self._waiting = []                                       # heap of (since, n, event)
        self._n = 0
        self._open_at = 0.0

    def hold_until(self, t):
        """Owner, 25 Dec: after a restart, grant no slot before time t, so every resumed batch has queued with the time
        it first started waiting; then slots go in that order."""
        with self._lock:
            self._open_at = t
        threading.Timer(max(0.0, t - time.time()), self._grant).start()

    def _grant(self):
        import heapq
        with self._lock:
            while self._free > 0 and self._waiting and time.time() >= self._open_at:
                self._free -= 1
                heapq.heappop(self._waiting)[2].set()

    def acquire(self, since=None):
        """since: when this waiter first started waiting (a restarted batch passes its saved time); default now."""
        import heapq
        with self._lock:
            if self._free > 0 and not self._waiting and time.time() >= self._open_at:
                self._free -= 1
                return True
            turn = threading.Event()
            self._n += 1
            heapq.heappush(self._waiting, (time.time() if since is None else float(since), self._n, turn))
        turn.wait()                                              # the slot is already ours when this returns
        return True

    def release(self):
        import heapq
        with self._lock:
            if self._waiting and time.time() >= self._open_at:
                heapq.heappop(self._waiting)[2].set()            # hand the slot to the longest waiter
            else:
                self._free += 1

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


_DREAM_SEM = FifoSemaphore(DREAM_POOLS)
TRAIN_ATTEMPTS, TRAIN_RETRY_WAIT = 5, 120                        # owner, 25 Dec: a training pushed off its GPU tries again
MIN_EXAMPLES_PER_DREAM = 2.0                                     # below this a dream batch is treated as broken: stop loudly
SHARE_TEACHER_FROM = ("d", "e", "e12", "e3", "e4", "f", "g", "p8", "p10", "q23", "q31", "q33", "q41", "q43", "q43s", "cL5s", "cL6s", "cL7s", "a1wr", "a2r", "br", "cr", "e12r", "p8r", "p10r",
                      "q23r", "q31r", "q33gr", "q41r", "q43r")                # owner, 17 Nov: one teacher-dream set per round, shared by every lineage
_TEACHER, _TEACHER_LOCKS = {}, {}


def log(msg):
    with _LOCK:
        C.log(msg)


def shared_teacher(rung, rnd, allowed, terms, d, n, new=None, max_k=None):
    """The round's teacher dreams: built once by the first lineage to need them, then given to every lineage in that
    round (and saved, so a restarted run reuses them). A new set every round."""
    with _LOCK:
        lock = _TEACHER_LOCKS.setdefault((rung, rnd), threading.Lock())
    with lock:
        if (rung, rnd) not in _TEACHER:
            p = OUT / rung / f"teacher_round{rnd}.pkl"
            if p.exists():
                _TEACHER[(rung, rnd)] = pickle.loads(p.read_bytes())
                log(f"{rung} round {rnd}: shared teacher dreams loaded ({len(_TEACHER[(rung, rnd)])} examples)")
            else:
                t0 = time.time()
                ex, ok = dream_map([(f"ladder-{rung}-round{rnd}-teacher", k, allowed, terms, d, new, False, max_k) for k in range(n)],
                                   f"{rung} round {rnd} shared teacher dreams")
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_bytes(pickle.dumps(ex))
                tmp.replace(p)
                _TEACHER[(rung, rnd)] = ex
                log(f"{rung} round {rnd}: {n} shared teacher dreams built ({ok} with examples; {len(ex)} examples) in {time.time() - t0:.0f}s")
    return _TEACHER[(rung, rnd)]


def _chunk_paths(save, c):
    return Path(f"{save}_chunk{c:05d}.pkl"), Path(f"{save}_chunk{c:05d}.json")


def drop_chunks(save):
    """Delete a batch's saved chunks (once the training that used them is saved)."""
    for p in Path(save).parent.glob(Path(save).name + "_chunk*"):
        p.unlink(missing_ok=True)


def dream_map(jobs, what, save=None):
    """rung_dream_job over jobs in fresh pools of DREAM_WORKERS, replaced every DREAM_CHUNK jobs; checks the yield.
    Owner, 22 Dec 2026: a batch keeps its practice slot from its first problem to its last (the pool is still replaced
    every DREAM_CHUNK problems); batches waiting for a slot are served in the order they started waiting. (17-22 Dec the
    slot was handed on after every DREAM_CHUNK problems, so all waiting batches advanced together and finished together.)
    Owner, 25 Dec 2026: with `save` (a path prefix), every finished chunk is saved (<save>_chunkNNNNN.pkl: its examples
    in order; then <save>_chunkNNNNN.json, which marks it finished), and a restarted batch reuses its finished chunks
    and builds only the rest; a batch whose chunks are all saved needs no slot. The result is the same list either way
    (chunks in order, problems in order within a chunk). drop_chunks(save) deletes them once the training is saved."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    starts = list(range(0, len(jobs), DREAM_CHUNK))
    done = {}
    for c in starts:
        if save is not None and _chunk_paths(save, c)[1].exists():
            meta = json.loads(_chunk_paths(save, c)[1].read_text())
            done[c] = (pickle.loads(_chunk_paths(save, c)[0].read_bytes()), meta["with_examples"])
    todo = [c for c in starts if c not in done]
    t_wait = t0 = time.time()
    since = None
    if save is not None:                                         # when this batch first started waiting, kept across restarts
        wp = Path(f"{save}_chunkwait.json")
        if wp.exists():
            since = float(json.loads(wp.read_text())["since"])
        else:
            wp.write_text(json.dumps({"since": t_wait}))
            since = t_wait
    if todo:
        _DREAM_SEM.acquire(since=since)
        try:
            t0 = time.time()
            for c in todo:
                with ProcessPoolExecutor(DREAM_WORKERS, mp_context=get_context("spawn")) as ex:
                    part = list(ex.map(rung_dream_job, jobs[c:c + DREAM_CHUNK]))
                flat, ok_c = [e for x in part for e in x], sum(bool(x) for x in part)
                if save is not None:
                    pk, js = _chunk_paths(save, c)
                    tmp = pk.with_name(pk.name + ".tmp")
                    tmp.write_bytes(pickle.dumps(flat))
                    tmp.replace(pk)
                    tmp = js.with_name(js.name + ".tmp")
                    tmp.write_text(json.dumps({"problems": len(part), "with_examples": ok_c, "examples": len(flat)}))
                    tmp.replace(js)
                done[c] = (flat, ok_c)
        finally:
            _DREAM_SEM.release()
    if jobs:
        waited = t0 - (since if since is not None else t_wait)
        log(f"{what}: practice slot after {waited / 3600:.2f} h of waiting; {len(jobs)} problems in "
            f"{(time.time() - t0) / 3600:.2f} h on {DREAM_WORKERS} workers"
            + (f" ({len(starts) - len(todo)} of {len(starts)} chunks saved before a restart)" if len(todo) < len(starts) else ""))
    out = [e for c in starts for e in done[c][0]]
    ok = sum(done[c][1] for c in starts)
    if jobs and len(out) < MIN_EXAMPLES_PER_DREAM * len(jobs):
        raise RuntimeError(f"{what}: {len(out)} examples from {len(jobs)} dreams ({ok} with examples): broken dream batch")
    return out, ok


# ---------------------------------------------------------------------------------------------------------------------
# the generator: the curriculum's (curriculum_check.draw), for d variables and no forced new piece
# ---------------------------------------------------------------------------------------------------------------------

def piece_keys(d):
    import library_ops as L
    import search_g1 as SG
    pats = {lv: {CC.canon(p) for p in CC.patterns(lv)} for lv in CC.LEVELS}
    out = {lv: [] for lv in CC.LEVELS}
    for key in SG.vocabulary_order(d):
        c = CC.canon(L.tree(key, 0))
        for lv in CC.LEVELS:
            if c in pats[lv]:
                out[lv].append(key)
    # rung e (owner, 17 Nov): the constant (inflow) and Hill activation x^2/(K+x^2), beyond the curriculum's levels
    out[CONSTANT] = [k for k in SG.vocabulary_order(d) if k == "Integer(1)"]
    out[HILL] = [k for k in SG.vocabulary_order(d) if k.startswith("Mul(Pow(Symbol") and k.count("Symbol('x") == 2
                 and "Integer(2)), Pow(Add(Symbol('K0', real=True), Pow(" in k and k.split("Pow(Symbol(")[1][:4] == k.split("Pow(Symbol(")[2][:4]]
    return out


K_SHIFT = {5: "x", 6: "x", 7: "x2", 8: "x2", 10: "x2"}        # pieces with K inside: the quantity K is added to
_OF = {}


def piece_of(key, d):
    if d not in _OF:
        _OF[d] = {k: lv for lv, ks in piece_keys(d).items() for k in ks}
    return _OF[d].get(key)


def shifted_var(key):
    """The (1-based) variable inside the K-shifted denominator of a key: Add(K0, x_j) or Add(K0, Pow(x_j, 2))."""
    import re
    m = re.search(r"Add\(Symbol\('K0', real=True\), (?:Pow\()?Symbol\('x(\d)'", key)
    return int(m.group(1)) if m else None


def k_ok(desc, bursts):
    """The K rule's check on the recordings (owner, 19 Nov): every K-term's K lies between the 25th and 90th percentiles of
    its shifted quantity (|x| or x^2) over the recorded bursts."""
    import numpy as np
    b = np.asarray(bursts, dtype=float)
    for i, j, K, kind in desc.get("kterms", []):
        x = b[..., j].ravel()
        q = np.abs(x) if kind == "x" else x ** 2
        lo, hi = np.percentile(q, 25), np.percentile(q, 90)
        if not (lo <= K <= hi):
            return False
    return True


def draw(seed, allowed, n_terms, d, krule=False, max_k=None):
    """krule (owner, 19 Nov; rung e3k on): a piece with K inside gets a positive K drawn log-uniformly between the 25th and
    90th percentiles of its shifted quantity (|x| or x^2) over the starting region; k_ok checks it on the recordings."""
    import numpy as np
    import sympy as sp
    import torch
    import domains_g1 as DG
    import fitter_g1 as FG
    import language_g1 as LG
    rng = DG.rng_of(seed)
    Y, X = DG.Y4, LG.variables(4)
    params, rhs, kterms = {}, [], []
    ic = [float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.5)) for _ in range(d)]
    for i in range(d):
        n = int(rng.integers(n_terms[0], n_terms[1] + 1))
        picks, nk = [], 0
        while len(picks) < n:
            lv = int(rng.choice(sorted(allowed)))
            if max_k is not None and lv in K_SHIFT and nk >= max_k:   # q33a: at most max_k terms with K inside per equation
                continue
            key = allowed[lv][int(rng.integers(len(allowed[lv])))]
            if key not in picks:
                picks.append(key)
                nk += lv in K_SHIFT
        actual = [i] + [j for j in range(d) if j != i]
        e = 0
        for t, key in enumerate(picks):
            expr = LG.expr_of(key).xreplace({X[r]: Y[actual[r]] for r in range(d)})
            inf = FG.info(key)
            sub = {}
            if inf.k:
                Wp = torch.tensor(np.asarray(ic) * rng.uniform(0.5, 1.5, (64, d)))
                th = FG.natural_thetas(inf, rng.random((1, inf.k)), Wp[:, actual])[0]
                if not np.all(np.isfinite(th)):
                    th = np.ones(inf.k)
                lv = piece_of(key, d) if krule else None
                if lv in K_SHIFT and inf.k == 1 and shifted_var(key):
                    j = actual[shifted_var(key) - 1]
                    xs = Wp[:, j].numpy()
                    q = np.abs(xs) if K_SHIFT[lv] == "x" else xs ** 2
                    lo, hi = np.percentile(q, 25), np.percentile(q, 90)
                    th = np.array([float(np.exp(rng.uniform(np.log(lo), np.log(hi))))])
                    kterms.append([i, int(j), float(th[0]), K_SHIFT[lv]])
                for a in range(inf.k):
                    name = f"c{i}_{t}_{a}"
                    params[name] = float(th[a])
                    sub[sp.Symbol(f"K{a}", real=True)] = sp.Symbol(name)
            cname = f"a{i}_{t}"
            params[cname] = float(rng.choice([-1.0, 1.0]) * math.exp(rng.uniform(math.log(0.1), math.log(2.0))))
            e = e + sp.Symbol(cname) * expr.xreplace(sub)
        rhs.append(e)
    return {"seed": seed, "domain": "curriculum", "form": "curriculum", "d": d, "rhs": [sp.srepr(e) for e in rhs],
            "params": params, "ic": ic, "positive": False, **({"kterms": kterms} if krule else {})}


def new_keys(rung, keys):
    """The rung's new-piece keys (role-relative), or None."""
    return sorted({k for lv in RUNGS[rung].get("new", ()) for k in keys[lv]}) or None


def has_new(structure, new, d):
    """At least one true term of the new pieces (owner, 17 Nov: every rung-e system contains one)."""
    import dream_g2 as DR
    return new is None or any(DR.role_key(k, i, d) in set(new) for i, eq in enumerate(structure) for k in eq)


def gen_job(args):
    prefix, k, allowed, n_terms, d = args[:5]
    new = args[5] if len(args) > 5 else None
    krule = args[6] if len(args) > 6 else False
    max_k = args[7] if len(args) > 7 else None
    strict = args[8] if len(args) > 8 else False                 # owner, 23 Nov: the strict generator for training and test
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(HERE))
    import torch
    torch.set_num_threads(1)
    import domains_g1 as DG
    import dream_g2 as DR
    import gen_wide as GW
    reasons = []
    for r in range(GW.MAX_DRAWS if strict else 200):
        seed = f"{prefix}-{k}" if r == 0 else f"{prefix}-{k}-r{r}"
        desc = draw(seed, allowed, n_terms, d, krule, max_k)
        why = DR.prescreen(desc)
        if why is not None:
            reasons.append(why)
            continue
        try:
            syn = GW.build_wide(desc, seed_starts=stable(seed, "test starts")) if strict else DG.build(desc)
        except Exception as ex:
            reasons.append(type(ex).__name__)
            continue
        if not has_new([eq["keys"] for eq in syn.structure], new, d):
            reasons.append("no new-piece term")
            continue
        b8 = syn.bursts(8)
        if krule and not k_ok(desc, b8):
            reasons.append("K outside the recorded range")
            continue
        return {"k": k, "accepted": True, "tries": r + 1, "structure": [eq["keys"] for eq in syn.structure],
                "bursts": b8.tolist(), "desc": desc, "test": getattr(syn, "test", None)}
    return {"k": k, "accepted": False, "reasons": reasons[-5:]}


def data_key(bursts):
    import numpy as np
    return hashlib.sha1(np.round(np.asarray(bursts, dtype=float), 10).tobytes()).hexdigest()


def earlier_keys(rung):
    keys = set()
    dirs = [G2H / d for d in EARLIER] + [OUT / "gen"]
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.name.startswith(f"{rung}-"):
                continue
            if p.suffix == ".json":
                obj = json.loads(p.read_text())
                recs = obj if isinstance(obj, list) else [r for v in obj.values() for sp in (v.values() if isinstance(v, dict) else [v]) for r in (sp if isinstance(sp, list) else [])]
            elif p.suffix == ".pkl":
                obj = pickle.loads(p.read_bytes())
                recs = obj if isinstance(obj, list) else []
            else:
                continue
            keys |= {data_key(r["bursts"]) for r in recs if isinstance(r, dict) and r.get("bursts") is not None}
    return keys


def step_gen(workers, rung):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    R = RUNGS[rung]
    keys = piece_keys(R["d"])
    allowed = {lv: keys[lv] for lv in R["levels"]}
    new = new_keys(rung, keys)
    jobs = [((s, split, k), (f"ladder-{rung}-s{s}-{split}", k, allowed, R["terms"], R["d"], new, False, R.get("max_k"), R.get("strict", False)))
            for s in SEEDS for split, n in (("train", R.get("n_train", N_TRAIN)), ("test", n_test_of(rung))) for k in range(n)]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(gen_job, [a for _, a in jobs]))
    old = earlier_keys(rung)
    (OUT / "gen").mkdir(parents=True, exist_ok=True)
    out = {s: {"train": [], "test": []} for s in SEEDS}
    for ((s, split, k), _), r in zip(jobs, res):
        if r["accepted"]:
            out[s][split].append({"id": f"{rung}-s{s}-{split}-{k}", "rung": rung, "structure": r["structure"], "bursts": r["bursts"],
                                  "desc": r.get("desc"), "test_starts": (r.get("test") or {}).get("starts"),
                                  "horizon": (r.get("test") or {}).get("T")})
    new = [data_key(r["bursts"]) for s in SEEDS for sp in out[s].values() for r in sp]
    clash, dup = sum(k in old for k in new), len(new) - len(set(new))
    print(f"gen {rung}: {sum(r['accepted'] for r in res)} of {len(jobs)} accepted in {time.time() - t0:.0f}s; per seed "
          f"{ {s: {sp: len(v) for sp, v in out[s].items()} for s in SEEDS} }; against {len(old)} earlier systems: {clash} identical, "
          f"{dup} repeated")
    if clash or dup:
        raise SystemExit("the rung's systems are not all new: not writing them")
    for s in SEEDS:
        (OUT / "gen" / f"{rung}-s{s}.json").write_text(json.dumps(out[s]))


# ---------------------------------------------------------------------------------------------------------------------
# priors and jobs
# ---------------------------------------------------------------------------------------------------------------------

class ConfidencePrior:
    """(1 - u) * p_network + u * p_blend, u = 1 - the network's top probability over the legal additions; p_blend the
    plain top-100 blend; removals stay the network's (quick check 1's rule). tables: {d: library table}."""

    def __init__(self, base, tables):
        self.base, self.tables = base, tables

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, node, ctx):
        import numpy as np
        import muzero_checks as MZ
        pr = self.base(node, ctx)
        legal = pr.legal_add
        d = ctx["W"].shape[1]
        if not legal.any() or d not in self.tables:
            return pr
        lib = self.tables[d][ctx["vocab"].gid, ctx["i"]]
        pn = np.where(legal, pr.p_swap_add, 0.0)
        pn = pn / pn.sum()
        pb = MZ.blend_dist(lib, pn, legal)
        u = 1.0 - float(pn.max())
        mix = (1.0 - u) * pn + u * pb
        share = pr.p_add.sum()
        if share > 0:
            pr.p_add = share * mix
        pr.p_swap_add = mix
        return pr


class GrammarByD:
    def __init__(self, tables):
        self.tables = tables

    def __call__(self, node, ctx):
        return CP.GrammarPrior(self.tables[ctx["W"].shape[1]])(node, ctx)


def make_prior(spec):
    """("grammar", {d: table}) | ("net", path) | ("confidence", path, {d: table})."""
    import numpy as np
    import movenet_g2 as MN
    if spec[0] == "grammar":
        return GrammarByD({int(d): np.load(p) for d, p in spec[1].items()})
    emb = {d: np.load(f"{spec[1]}_d{d}.npy") for d in DIMS if Path(f"{spec[1]}_d{d}.npy").exists()}
    base = MN.NetworkPrior(MN.load_net(spec[1] + ".pt").eval(), emb, shortlist=2048)
    if spec[0] == "net":
        return base
    return ConfidencePrior(base, {int(d): np.load(p) for d, p in spec[2].items()})


def classify_misses(t, recs, solved):
    """Owner, 1 Dec: why each held-out miss failed. Per system not solved (solved: ids solved under the rung's
    definition), per equation: (a) the true structure is not in the system's vocabulary, or was never tried; (b) it was
    tried and its fit failed; (c) a look-alike: a different structure was exact on the recordings; or the equation's found
    structure is the true one. The system's class: (c) when every equation had an exact structure, else the classes of
    its unsolved equations."""
    out = []
    for y in t:
        if y["id"] in solved:
            continue
        if y["status"] != "done":
            out.append({"id": y["id"], "class": "search did not finish", "status": y["status"]})
            continue
        truth = [sorted(e["keys"] if isinstance(e, dict) else e) for e in recs[y["id"]]["structure"]]
        eqs = []
        for e in y["equations"]:
            tr, i = e.get("truth") or {}, int(e["eq"])
            if e["first_exact"] is not None:
                cls = "correct" if sorted(e["solution"] or []) == truth[i] else "c: look-alike"
            elif e.get("time_capped"):
                cls = "anomaly: stopped by the time limit"                    # owner, 3 Dec: not an ordinary miss
            elif tr.get("in_vocab") is False:
                cls = "a: not in the vocabulary"
            elif not tr:
                cls = "a or b: not logged"
            elif not tr.get("tried"):
                cls = "a: never tried"
            else:
                cls = "b: tried, fit failed"
            eqs.append({"eq": i, "class": cls, "time_capped": bool(e.get("time_capped")), "truth": tr or None})
        unsolved = [q["class"] for q in eqs if not q["class"].startswith(("c:", "correct"))]
        if any(q["class"].startswith("anomaly") for q in eqs):
            unsolved = ["anomaly: stopped by the time limit"]
        cls = "; ".join(sorted(set(unsolved))) if unsolved else ("c: look-alike, different terms" if any(q["class"].startswith("c:") for q in eqs)
                                                                   else "c: look-alike, same terms (constants differ)")
        out.append({"id": y["id"], "class": cls, "equations": eqs})
    return out


def timing_of(eff):
    """Owner, 3 Dec: each equation's CPU and wall seconds, its longest single candidate, and, if the time limit stopped
    it (an anomaly), the slowest candidates and the totals."""
    out = {"cpu_seconds": eff.get("cpu_seconds"), "wall_seconds": eff.get("seconds"), "longest_eval_cpu": eff.get("longest_eval_cpu"),
           "longest_eval_seconds": eff.get("longest_eval_seconds"), "longest_eval_keys": eff.get("longest_eval_keys"),
           "order_retries": eff.get("order_retries"), "order_retry_won": eff.get("order_retry_won"),     # owner, 8 Dec: the
           "order_retry_seconds": eff.get("order_retry_seconds")}                                      # search retry
    if eff.get("capped_detail"):
        out["capped_detail"] = eff["capped_detail"]
    return out


def search_job(args):
    rec, spec, seed, budget, cap = args[:5]
    keep = args[5] if len(args) > 5 else 0
    import signal
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import search_g1 as SG
    out = {"id": rec["id"], "status": "done", "budget": budget}
    t0 = time.time()
    signal.signal(signal.SIGALRM, C._alarm)
    signal.alarm(int(2 * C.TIME_CAP + 600))
    try:
        truth = [e["keys"] if isinstance(e, dict) else e for e in rec["structure"]]       # logging only (1 Dec)
        res = SG.search_system(np.array(rec["bursts"]), make_prior(spec), budget=budget, thorough_cap=cap, time_cap=C.TIME_CAP, seed=seed,
                               truth=truth, keep_failures=keep)
        out["equations"] = [{"eq": e["eq"], "first_exact": e["effort"]["first_exact"], "structures": e["effort"]["structures"],
                             "time_capped": e["effort"]["time_capped"], "solution": e["solution"]["keys"] if e.get("solution") else None,
                             "truth": e.get("truth"), **timing_of(e["effort"]), **({"failures": e.get("failures")} if keep else {})}
                            for e in res["equations"]]
        if keep:
            out["sig"] = res.get("sig")
    except C._Limit:
        out["status"] = "safety limit"
    except Exception as ex:
        out["status"] = "error"
        out["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
    finally:
        signal.alarm(0)
    out["solved"] = out["status"] == "done" and all(e["first_exact"] is not None for e in out["equations"])
    out["seconds"] = time.time() - t0
    return out


def examples_job(args):
    bursts, structures, seed = args
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import dream_g2 as DR
    try:
        return DR.make_examples(np.array(bursts), structures, seed)
    except Exception:
        return []


def fantasy_job(args):
    prefix, k, probs, d = args
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import dream_g2 as DR
    import search_g1 as SG
    syn, _ = DR.accepted_fantasy(prefix, k, SG.vocabulary_order(d), np.asarray(probs), d)
    if syn is None:
        return []
    try:
        return DR.make_examples(syn.bursts(8), [eq["keys"] for eq in syn.structure], seed=10_000 + k)
    except Exception:
        return []


def claim_gpu(gi, margin_gb=1.5, shared_gb=4.0, min_gb=2.0):
    """Owner, 25 Dec 2026: "If you find a gpu open and you get on it first claim it and reserve it so that we dont get
    booted off a gpu that we were at first." The training process claims its GPU's memory first thing: on a GPU that
    was free, all but margin_gb (kept in PyTorch's cache for this process; the training's own allocations come out of
    it); on one shared with another job under the sharing rule, shared_gb. Raises RuntimeError("GPU taken ...") when
    less than min_gb could be claimed, so the caller tries the next free GPU. (claimed GB, GB in use before)"""
    import torch
    gb = 2 ** 30
    torch.cuda.set_device(gi)
    free, total = torch.cuda.mem_get_info(gi)
    others = total - free                                        # includes this process's own context (~0.3-0.5 GB)
    want = (free - margin_gb * gb) if others < 1.5 * gb else min(shared_gb * gb, free - 1.0 * gb)
    if want < min_gb * gb:
        raise RuntimeError(f"GPU taken: GPU {gi} has {free / gb:.1f} GB free, {others / gb:.1f} GB in use")
    x = torch.empty(int(want), dtype=torch.uint8, device=f"cuda:{gi}")
    del x                                                        # stays reserved by this process for its training
    return round(want / gb, 1), round(others / gb, 1)


def train_net_job(args):
    """Further training from the previous network (or a new one); encodings saved for 2, 3 and 4 variables.
    Owner, 25 Dec 2026: with a 7th argument (a marker path), the GPU is claimed first (claim_gpu) and the job waits for
    the marker, which the parent writes once the examples file is complete; the training is unchanged."""
    paths, prev, out, gi, seed, steps = args[:6]
    ready = args[6] if len(args) > 6 else None
    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    claimed = None
    if ready is not None:
        claimed = claim_gpu(gi)
        t0 = time.time()
        while not Path(ready).exists():
            if time.time() - t0 > 4 * 3600:
                raise RuntimeError(f"the examples file was not ready after 4 h ({ready})")
            time.sleep(0.5)
    import movenet_g2 as MN
    import search_g1 as SG
    MN.SHORTLIST = int(os.environ["G2H_SHORTLIST"])
    torch.manual_seed(seed)
    net = MN.load_net(prev + ".pt") if prev else MN.MoveNetL2()
    device = f"cuda:{gi}"
    tables = {d: MN.token_table(SG.vocabulary_order(d), d) for d in DIMS}
    ex = [e for p in paths for e in pickle.loads(Path(p).read_bytes())]
    tl = MN.train(net, ex, tables, steps, batch=C.BATCH, lr=C.LR, device=device, seed=seed, groups=None)
    for d in DIMS:
        np.save(f"{out}_d{d}.npy", MN.encode_vocabulary(net, tables[d], device=device))
    torch.save(net.cpu().state_dict(), out + ".pt")
    return {"examples": len(ex), "last_loss": tl[-1]["loss"] if tl else None, "claimed": claimed}


def rung_dream_job(args):
    """One accepted dream from the rung's own generator, as training examples (the a2 dream check's version b); with new
    pieces given, only dreams containing one of them (teacher dreams of rung e)."""
    prefix, k, allowed, n_terms, d = args[:5]
    new = args[5] if len(args) > 5 else None
    krule = args[6] if len(args) > 6 else False
    max_k = args[7] if len(args) > 7 else None
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(HERE))
    import torch
    torch.set_num_threads(1)
    import domains_g1 as DG
    import dream_g2 as DR
    for r in range(200):
        seed = f"{prefix}-{k}" if r == 0 else f"{prefix}-{k}-r{r}"
        desc = draw(seed, allowed, n_terms, d, krule, max_k)
        if DR.prescreen(desc) is not None:
            continue
        try:
            syn = DG.build(desc)
            if not has_new([eq["keys"] for eq in syn.structure], new, d):
                continue
            b8 = syn.bursts(8)
            if krule and not k_ok(desc, b8):
                continue
            return DR.make_examples(b8, [eq["keys"] for eq in syn.structure], seed=10_000 + k)
        except Exception:
            continue
    return []


def hindsight_timed_job(args):
    """hindsight.dream_job plus its own CPU seconds (owner, 3 Dec: the hindsight check)."""
    import hindsight as HS
    c0 = time.process_time()
    ex_, v = HS.dream_job(args)
    return ex_, v, time.process_time() - c0


def hindsight_map(jobs):
    """hindsight.dream_job over jobs in a fresh pool (compiled systems, as dream_map); (examples, verdict, CPU seconds)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    with _DREAM_SEM:
        with ProcessPoolExecutor(DREAM_WORKERS, mp_context=get_context("spawn")) as ex:
            return list(ex.map(hindsight_timed_job, jobs))


def table_job(args):
    """The library grammar (context-free form; compression plus counting) as log P over the d-variable language."""
    equations, path, d = args
    import numpy as np
    import grammar_ops as GO
    import library_ops as L
    import search_g1 as SG
    order = SG.vocabulary_order(d)
    tokens = GO.alphabet(order, d=d)
    terms = Counter(L.tree(k, own) for own, keys in equations for k in keys)
    lib = L.learn(terms, tokens, "uni")[0] if terms else []
    g = L.LibGrammar.fit(equations, [], tokens, lib, form="uni") if equations else L.LibGrammar([], tokens)
    np.save(path, np.array([[g.logp_term(k, own) for own in range(d)] for k in order]))
    return len(lib)


def stable(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------------------------------------------------
# GPUs: those free at the start; one training at a time each; nvidia-smi before each training
# ---------------------------------------------------------------------------------------------------------------------

class GPUs:
    def __init__(self):
        rows = self.rows()
        self.free = [g for g, (_, u, m, tot) in sorted(rows.items()) if u < 10 and m < 1000]
        excl = {int(x) for x in os.environ.get("LADDER_EXCLUDE_GPUS", "").split(",") if x}   # another run's GPUs (22 Nov)
        self.free = [g for g in self.free if g not in excl]
        cap = int(os.environ.get("LADDER_MAX_TRAIN", "0"))      # at 4 variables a training's example file is ~2 GB (21 Nov)
        if cap:
            self.free = self.free[:cap]
        self.slots = {g: threading.Semaphore(1) for g in self.free}
        log(f"ladder GPUs: {self.free} (free at the start); one training at a time each")

    @staticmethod
    def rows():
        import subprocess
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        return {int(r[0]): [int(x) for x in r] for r in (line.split(",") for line in q.strip().splitlines())}

    def run(self, fn):
        if not self.slots:
            raise SystemExit("no free GPU: the network does not train on the CPU (owner's rule)")
        while True:
            rows = self.rows()
            for g, sem in self.slots.items():
                _, u, m, tot = rows[g]
                if tot - m >= 8000 and u <= 90 and sem.acquire(blocking=False):
                    try:
                        return fn(g)
                    finally:
                        sem.release()
            time.sleep(15)


# ---------------------------------------------------------------------------------------------------------------------
# a lineage on one rung
# ---------------------------------------------------------------------------------------------------------------------

class Lineage:
    def __init__(self, arm, seed, rung, pool, gpus):
        self.arm, self.seed, self.rung, self.pool, self.gpus = arm, seed, rung, pool, gpus
        self.d = RUNGS[rung]["d"]
        self.name = f"{arm}-s{seed}"
        self.dir = OUT / rung / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sols, self.recs, self.tried = {}, {}, []
        self.net, self.tables, self.n_learn = None, {}, 0
        self.canon, self.rec_files = {}, []
        if arm != "fresh":
            self.start()
        self.examples_path = self.dir / "examples.pkl"
        self.examples = pickle.loads(self.examples_path.read_bytes()) if self.examples_path.exists() else {}
        self.rec = {"arm": arm, "seed": seed, "rung": rung, "rounds": [], "mastered": False, "start": self.start_info()}

    def start_info(self):
        return {"solved systems": len(self.sols), "tried": len(self.tried), "network": self.net, "tables": self.tables}

    def start(self):
        """The lineage's state at the end of the previous rung, or of the curriculum for the first rung."""
        prev = RUNGS[self.rung]["after"]
        if prev:
            src = f"blend-s{self.seed}" if self.arm in ("hind", "match") else self.name    # owner, 1 Dec: from blend's state
            st = json.loads((G2H / "ladder" / prev / f"{src}.state.json").read_text())   # the ladder's own folder
            self.sols = {k: {int(e): v for e, v in d.items()} for k, d in st["sols"].items()}
            self.tried, self.net, self.tables = st["tried"], st["net"], {int(k): v for k, v in st["tables"].items()}
            for f in st["record_files"]:
                self.add_records(f)
            return
        base, name, sysfile = CURRIC[(self.arm, self.seed)]
        rec = json.loads((G2H / base / "lineages" / f"{name}.json").read_text())
        rounds = [r for L_ in rec["levels"] for r in L_["rounds"]]
        for r in rounds:
            for y in r["wake"]:
                if y["id"] not in self.tried:
                    self.tried.append(y["id"])
                if y["status"] == "done":
                    for e in y["equations"]:
                        if e["first_exact"] is not None and e["solution"]:
                            self.sols.setdefault(y["id"], {})[int(e["eq"])] = e["solution"]
        n = len(rounds)
        self.net = str(G2H / base / "lineages" / name / f"learn{n}")
        if self.arm == "blend":
            self.tables = {2: str(G2H / base / "lineages" / name / f"library{n}.npy")}
        self.add_records(str(G2H / sysfile))

    def add_records(self, path):
        """Training records from a curriculum systems file ({level: {train, test}}) or a rung's ({train, test})."""
        obj = json.loads(Path(path).read_text())
        for part in ([obj] if "train" in obj else obj.values()):
            for r in part["train"]:
                self.recs[r["id"]] = r
        self.rec_files.append(path)

    def spec(self):
        if self.net is None:
            return ("grammar", self.size_tables())
        if self.arm in BLEND_LIKE:
            return ("confidence", self.net, self.tables)
        return ("net", self.net)

    def size_tables(self):
        out = {}
        for d in sorted({self.d, 2}):
            p = OUT / "size" / f"size_d{d}.npy"
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                self.quick().submit(table_job, ([], str(p), d)).result()
            out[d] = str(p)
        return out

    def search(self, path, recs, budget, cap, keep=0, shared=None):
        return self.check_clock(path, self._search(path, recs, budget, cap, keep=keep, shared=shared))

    def check_clock(self, path, res):
        """Owner, 3 Dec: a search stopped by the time limit (or by the safety alarm, or an error) is an anomaly: this
        lineage pauses (others go on) until the owner decides; PAUSED_<file>.json holds the details; it resumes when
        that file is renamed ACCEPTED_<file>.json."""
        bad = [{"id": y["id"], "status": y["status"], "eq": e["eq"], "detail": e.get("capped_detail")}
               for y in res for e in (y.get("equations") or [{"eq": None}]) if y["status"] != "done" or e.get("time_capped")]
        bad = [b for b in bad if b["status"] != "done" or b["eq"] is not None]
        pf, af = self.dir / f"PAUSED_{path.stem}.json", self.dir / f"ACCEPTED_{path.stem}.json"
        if bad and not af.exists():
            pf.write_text(json.dumps(bad, default=float, indent=1))
            log(f"{self.rung} {self.name}: ANOMALY in {path.name}: {len(bad)} equation(s) stopped by the time limit or searches "
                f"not finished; lineage paused ({pf.name})")
            while pf.exists() and not af.exists():
                time.sleep(60)
            log(f"{self.rung} {self.name}: resumed after the anomaly in {path.name}")
        return res

    def _search(self, path, recs, budget, cap, keep=0, shared=None):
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
        return res

    def add(self, res):
        for x in res:
            if x["status"] != "done":
                continue
            for e in x["equations"]:
                if e["first_exact"] is not None and e["solution"]:
                    self.sols.setdefault(x["id"], {})[int(e["eq"])] = e["solution"]

    def unsolved(self, ids):
        return [s for s in ids if any(i not in self.sols.get(s, {}) for i in range(len(self.recs[s]["structure"])))]

    # -- learning --
    def learn(self):
        import dream_g2 as DR
        import dream_g1 as D1
        import search_g1 as SG
        self.n_learn += 1
        tag = f"learn{self.n_learn}"
        out = str(self.dir / tag)
        # examples are rebuilt whenever a system's set of solved equations changes (e.g. an equation Reanalyse rescued)
        new = [s for s in self.sols if self.examples.get(s, {}).get("eqs") != sorted(self.sols[s])]
        futs = {s: self.quick().submit(examples_job, (self.recs[s]["bursts"], [self.sols[s].get(i) for i in range(len(self.recs[s]["structure"]))],
                                                   stable(s, "examples", sorted(self.sols[s])))) for s in new}
        for s, f in futs.items():
            self.examples[s] = {"eqs": sorted(self.sols[s]), "ex": f.result()}
        self.examples_path.write_bytes(pickle.dumps(self.examples))
        if not Path(out + ".pt").exists() and self.arm == "hind" and self.n_learn == 1:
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
            usage = {}
            for s, eqs in self.sols.items():
                dd = len(self.recs[s]["structure"])
                if dd != self.d:
                    continue
                for eq, keys in eqs.items():
                    for k in keys:
                        rk = DR.role_key(k, int(eq), dd)
                        if rk is not None:
                            usage[rk] = usage.get(rk, 0) + 1
            V = json.loads((SG.G1_DIR / f"vocab_d{self.d}.json").read_text())["terms"]
            probs = D1.term_distribution(SG.vocabulary_order(self.d), V, usage).tolist()
            R = RUNGS[self.rung]
            if R.get("own_dreams"):
                # piece-balanced own dreams (owner, 16 Nov; passed the a2 own-dream check 6 of 6): a piece type the learner
                # has used, uniformly, then a used term of it, uniformly; the rung's term count. They replace the general dreams.
                of = {k: lv for lv, ks in piece_keys(self.d).items() for k in ks}
                order = set(SG.vocabulary_order(self.d))
                groups = {}
                for k in sorted(usage):
                    if k in order:
                        groups.setdefault(of.get(k, OTHER), []).append(k)
                n_own = (R["own_dreams"] if not SMOKE else 4) if sum(len(v) for v in groups.values()) >= R["terms"][1] else 0
                fant, ok = dream_map([(f"ladder-{self.rung}-{self.name}-{tag}-own", k, groups, R["terms"], self.d) for k in range(n_own)],
                                     f"{self.rung} {self.name} {tag} own dreams", save=self.dir / f"{tag}_own")
                log(f"{self.rung} {self.name} {tag}: {n_own} piece-balanced own dreams from {sum(len(v) for v in groups.values())} used terms "
                    f"in {len(groups)} piece types ({ok} with examples; {len(fant)} examples)")
            else:
                fant = [e for f in [self.pool.submit(fantasy_job, (f"ladder-{self.rung}-{self.name}-{tag}", k, probs, self.d)) for k in range(N_FANT)]
                        for e in f.result()]
            replay = [e for s in self.sols for e in self.examples[s]["ex"]]
            steps, data = STEPS, replay + fant
            if R.get("rung_dreams"):
                keys = piece_keys(self.d)
                allowed = {lv: keys[lv] for lv in R["levels"]}
                n = R["rung_dreams"] if not SMOKE else 4
                if self.rung in SHARE_TEACHER_FROM:
                    rd = shared_teacher(self.rung, self.n_learn, allowed, R["terms"], self.d, n, new_keys(self.rung, keys), R.get("max_k"))
                else:
                    rd, ok = dream_map([(f"ladder-{self.rung}-{self.name}-{tag}-rung", k, allowed, R["terms"], self.d) for k in range(n)],
                                       f"{self.rung} {self.name} {tag} teacher dreams")
                    log(f"{self.rung} {self.name} {tag}: {n} teacher dreams ({ok} with examples; {len(rd)} examples)")
                others = fant + rd
                m = max(1, round(SHARE_REAL * len(others) / ((1 - SHARE_REAL) * max(len(replay), 1))))
                data = replay * m + others
                steps = round(STEPS * len(data) / max(len(replay) + len(fant), 1))
            if R.get("steps"):
                steps = R["steps"] if not SMOKE else 10
            what = (f"trained {steps} steps on {len(data)} examples ({len(replay)} replay, {len(fant)} "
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
        if Path(out + ".pt").exists():                           # owner, 25 Dec: the saved practice chunks are used up
            drop_chunks(self.dir / f"{tag}_own")
        if self.arm in BLEND_LIKE:
            self.rebuild_library(tag)

    def train_phase(self, data, prev, out, steps, tag, what):
        """One training phase from prev on data; the examples file is written only once a GPU slot is held (21 Nov: at 4
        variables each is ~2 GB); with LADDER_TMP, on that disk, and only with 2 GB to spare after it (22 Nov)."""
        p = (Path(TMP_TRAIN) / f"{self.rung}-{self.name}-{tag}_examples.pkl") if TMP_TRAIN else self.dir / f"{tag}_examples.pkl"

        def train(g):
            # owner, 25 Dec: the training process starts at once and claims the GPU (claim_gpu) while the examples
            # file is written; it trains once the ready marker exists
            import shutil
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context
            ready = Path(str(p) + ".ready")
            ready.unlink(missing_ok=True)
            try:
                with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as one:
                    fut = one.submit(train_net_job, ([str(p)], prev, out, g, stable(self.name, self.rung, tag), steps, str(ready)))
                    blob = pickle.dumps(data)
                    while shutil.disk_usage(p.parent).free < len(blob) + 2 * 2 ** 30 and not fut.done():
                        log(f"{self.rung} {self.name} {tag}: waiting for disk space on {p.parent}")
                        time.sleep(120)
                    if not fut.done():
                        p.write_bytes(blob)
                        ready.write_text("ready")
                    del blob
                    return fut.result(), g
            finally:
                p.unlink(missing_ok=True)
                ready.unlink(missing_ok=True)
        for attempt in range(1, TRAIN_ATTEMPTS + 1):
            try:
                info, g = self.gpus.run(train)
                break
            except Exception as ex:                              # owner, 25 Dec: pushed off a GPU -> the next free one
                msg = f"{type(ex).__name__}: {ex}"
                if attempt < TRAIN_ATTEMPTS and ("out of memory" in msg.lower() or "GPU taken" in msg):
                    log(f"{self.rung} {self.name} {tag}: the training could not keep its GPU ({msg[:160]}); trying the next "
                        f"free GPU in {TRAIN_RETRY_WAIT // 60} minutes (attempt {attempt + 1} of {TRAIN_ATTEMPTS})")
                    time.sleep(TRAIN_RETRY_WAIT)
                    continue
                raise
        claim = (info or {}).get("claimed")
        log(f"{self.rung} {self.name} {tag}: {what} on GPU {g}"
            + (f" (claimed {claim[0]} GB at once; {claim[1]} GB was in use)" if claim else ""))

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
        ex, verdicts, used, cpu, t0 = [], Counter(), 0, 0.0, time.time()
        for c0 in range(0, len(order), DREAM_CHUNK):
            if used >= target:
                break
            jobs = [(self.recs[entries[i][0]], entries[i][1], entries[i][2], fails[entries[i][0]]["sig"], i) for i in order[c0:c0 + DREAM_CHUNK]]
            for e_, v, c_ in hindsight_map(jobs):
                verdicts[v] += 1
                cpu += c_
                if e_ and used < target:
                    ex += e_
                    used += 1
        per = cpu / used if used else float("inf")
        (self.dir / f"r{rnd}_hindsight.json").write_text(json.dumps({"failures": len(entries), "tried": sum(verdicts.values()),
                                                                     "usable": used, "verdicts": dict(verdicts), "cpu_seconds": cpu,
                                                                     "cpu_per_usable": per, "wall_seconds": time.time() - t0}))
        log(f"{self.rung} {self.name} {tag}: {used} hindsight dreams from {sum(verdicts.values())} failures tried of {len(entries)} "
            f"({dict(verdicts)}); {len(ex)} examples; {cpu:.0f} CPU-s in all, {per:.0f} per usable dream")
        return ex

    def quick(self):
        """Owner, 27 Dec 2026: the quick jobs (examples of newly solved systems, canonical forms, library tables) go to
        a small pool of their own when the run gives one (self.quick_pool), so they never wait behind searches."""
        return getattr(self, "quick_pool", None) or self.pool

    def rebuild_library(self, tag):
        import canon_check as CN
        todo = {}
        for s, eqs in self.sols.items():
            for eq, keys in eqs.items():
                if (s, eq, tuple(sorted(keys))) not in self.canon:
                    todo.setdefault(s, {})[str(eq)] = keys
        futs = {s: self.quick().submit(CN.canon_job, (self.recs[s], d)) for s, d in todo.items()}
        for s, f in futs.items():
            for eq, e in f.result()["equations"].items():
                self.canon[(s, int(eq), tuple(sorted(e["raw"])))] = e["canon_plus"]
        eqs = [(eq, self.canon[(s, eq, tuple(sorted(keys)))]) for s, d in self.sols.items() for eq, keys in d.items()]
        for d in sorted({self.d, 2}):
            p = self.dir / f"library_{tag}_d{d}.npy"
            if not p.exists():
                self.quick().submit(table_job, (eqs, str(p), d)).result()
            self.tables[d] = str(p)

    def strict(self, rnd, t, test):
        """Rollout check (rollout_check.check_job) on every held-out system the search solved; cached per round."""
        import rollout_check as RC
        p = self.dir / f"r{rnd}_rollout.json"
        if p.exists():
            rows = json.loads(p.read_text())
        else:
            by = {r["id"]: r for r in test}
            jobs = []
            for y in t:
                if y["solved"]:
                    sol = [None] * len(by[y["id"]]["structure"])
                    for e in y["equations"]:
                        sol[int(e["eq"])] = e["solution"]
                    jobs.append((by[y["id"]], self.rung, self.seed, int(y["id"].rsplit("-", 1)[1]), {(self.name, rnd): sol}))
            rows = [x for part in self.quick().map(RC.check_job, jobs) for x in part]   # owner, 28 Dec: quick pool
            p.write_text(json.dumps(rows, default=float))
        passed = {r["id"] for r in rows if r.get("passes")}
        for y in t:
            y["solved_strict"] = y["id"] in passed
        log(f"{self.rung} {self.name} round {rnd}: held-out solved {sum(y['solved'] for y in t)} on the recordings, "
            f"{len(passed)} under the rollout check")
        return len(passed)

    # -- the rung --
    def run(self, systems):
        train, test = systems["train"], systems["test"]
        for r in train + test:
            self.recs[r["id"]] = r
        for r in train:
            if r["id"] not in self.tried:
                self.tried.append(r["id"])
        todo = [r["id"] for r in train]
        R = RUNGS[self.rung]
        budgets = R.get("budgets", BUDGETS) if not SMOKE else BUDGETS
        test_budget = R.get("test_budget", TEST_BUDGET) if not SMOKE else TEST_BUDGET
        reanalyse = R.get("reanalyse", REANALYSE) if not SMOKE else REANALYSE
        for k, (budget, cap) in enumerate(budgets):
            rnd = k + 1
            t_round = time.time()
            keep = KEEP_FAILURES if (self.arm == "hind" or (self.arm == "blend" and rnd == 1 and "hind" in arms_of(self.rung))) else 0
            shared = (OUT / self.rung / f"blend-s{self.seed}" / "r1_wake.json") if (rnd == 1 and self.arm in ("hind", "match")) else None
            w = self.search(self.dir / f"r{rnd}_wake.json", [self.recs[s] for s in todo], budget, cap, keep=keep, shared=shared)
            self.add(w)
            todo = self.unsolved(todo)
            self.learn()
            t = self.search(self.dir / f"r{rnd}_test.json", test, *test_budget)
            ok_rec = sum(y["solved"] for y in t)
            ok = self.strict(rnd, t, test) if not SMOKE else ok_rec          # owner, 22 Nov: the restored definition of solved
            solved_ids = {y["id"] for y in t if (y.get("solved_strict") if not SMOKE else y["solved"])}
            misses = classify_misses(t, {r["id"]: r for r in test}, solved_ids)      # owner, 1 Dec: why each miss failed
            (self.dir / f"r{rnd}_misses.json").write_text(json.dumps(misses, default=float))
            from collections import Counter as _Counter
            miss_counts = dict(_Counter(m["class"] for m in misses))
            log(f"{self.rung} {self.name} round {rnd}: held-out misses {miss_counts or 'none'}")
            mastered = ok >= mastery_of(self.rung)
            another = not mastered and rnd < len(budgets) and bool(todo)
            pool_ = [s for s in self.unsolved(self.tried) if not (another and s in todo)]
            ra = self.search(self.dir / f"r{rnd}_reanalyse.json", [self.recs[s] for s in pool_], *reanalyse) if pool_ else []
            before = {(s, i) for s in pool_ for i in self.sols.get(s, {})}
            self.add(ra)
            new_eq = sum(1 for s in pool_ for i in self.sols.get(s, {}) if (s, i) not in before)
            new_sys = sum(1 for s in pool_ if s not in self.unsolved([s]))
            yld = {"re_searched": len(pool_), "new_equations": new_eq, "new_systems": new_sys,
                   "structures": sum(e["structures"] for x in ra if x["status"] == "done" for e in x["equations"])}
            self.rec["rounds"].append({"round": rnd, "budget": budget, "wake": w, "test": t, "test_solved": ok, "test_solved_recordings": ok_rec,
                                       "reanalyse": yld, "misses": miss_counts,
                                       "seconds": time.time() - t_round})
            log(f"{self.rung} {self.name} round {rnd}: training solved {sum(y['solved'] for y in w)} of {len(w)} tried; held-out "
                f"{ok} of {len(t)}; Reanalyse {len(pool_)} re-searched, {new_eq} equations and {new_sys} systems newly solved")
            if mastered:
                self.rec["mastered"] = True
                break
            if not todo and not mastered and rnd < len(budgets):
                continue
        self.rec["rounds_to_mastery"] = len(self.rec["rounds"]) if self.rec["mastered"] else None
        (OUT / self.rung / f"{self.name}.json").write_text(json.dumps(self.rec, default=float))
        st = {"sols": self.sols, "tried": self.tried, "net": self.net, "tables": self.tables,
              "record_files": self.rec_files + [str(OUT / "gen" / f"{self.rung}-s{self.seed}.json")]}
        (OUT / self.rung / f"{self.name}.state.json").write_text(json.dumps(st))
        log(f"{self.rung} {self.name}: {'mastered in ' + str(self.rec['rounds_to_mastery']) + ' rounds' if self.rec['mastered'] else 'not mastered'}")


def step_topup(workers, rung, passes=4, rejected=()):
    """Strict rungs (24 Nov): the strict generator accepts fewer systems within its draw limit, so draw more systems from
    new seed indices (the same rules) until every seed has its training and test systems; checked against every earlier
    set and against each other."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    R = RUNGS[rung]
    keys = piece_keys(R["d"])
    allowed = {lv: keys[lv] for lv in R["levels"]}
    new = new_keys(rung, keys)
    want = {"train": R.get("n_train", N_TRAIN), "test": n_test_of(rung)}
    out = {s: json.loads((OUT / "gen" / f"{rung}-s{s}.json").read_text()) for s in SEEDS}
    old = earlier_keys(rung)
    seen = {data_key(r["bursts"]) for s in SEEDS for sp in out[s].values() for r in sp}
    gone = list(rejected)                                        # 25 Nov: held-out systems vetted out (unjudgeable)
    seen |= {data_key(r["bursts"]) for r in gone}
    for ps in range(passes):
        need = {(s, sp): want[sp] - len(out[s][sp]) for s in SEEDS for sp in want}
        if all(v <= 0 for v in need.values()):
            break
        jobs = []
        for (s, sp), n in need.items():
            if n <= 0:
                continue
            k0 = max([int(r["id"].rsplit("-", 1)[1]) for r in out[s][sp] + [g for g in gone if g["id"].startswith(f"{rung}-s{s}-{sp}-")]]
                     + [want[sp] - 1]) + 1 + 1000 * ps
            jobs += [((s, sp, k), (f"ladder-{rung}-s{s}-{sp}", k, allowed, R["terms"], R["d"], new, False, R.get("max_k"), R.get("strict", False)))
                     for k in range(k0, k0 + 2 * n + 2)]
        t0 = time.time()
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            res = list(ex.map(gen_job, [a for _, a in jobs]))
        for ((s, sp, k), _), r in zip(jobs, res):
            if not r["accepted"] or len(out[s][sp]) >= want[sp]:
                continue
            key = data_key(r["bursts"])
            if key in old or key in seen:
                continue
            seen.add(key)
            out[s][sp].append({"id": f"{rung}-s{s}-{sp}-{k}", "rung": rung, "structure": r["structure"], "bursts": r["bursts"],
                               "desc": r.get("desc"), "test_starts": (r.get("test") or {}).get("starts"), "horizon": (r.get("test") or {}).get("T")})
        print(f"topup {rung} pass {ps + 1}: {sum(r['accepted'] for r in res)} of {len(jobs)} accepted in {time.time() - t0:.0f}s; now "
              f"{ {s: {sp: len(v) for sp, v in out[s].items()} for s in SEEDS} }", flush=True)
        for s in SEEDS:
            (OUT / "gen" / f"{rung}-s{s}.json").write_text(json.dumps(out[s]))


def step_vet(workers, rung, rounds=4):
    """Option B (owner, 25 Nov): every held-out system must be judgeable. Each new held-out system's reference (its true
    structure refitted from its recordings, rollout_check.check_job) is judged; unjudgeable ones are removed and replaced
    by step_topup's draws (new seed indices, the same rules, fresh against every earlier set and the removed ones), until
    every seed has N_TEST judgeable held-out systems. Results in <rung>/vet.json."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import rollout_check as RC
    vp = OUT / rung / "vet.json"
    vet = json.loads(vp.read_text()) if vp.exists() else {"verdicts": {}, "removed": []}
    for rd in range(rounds):
        out = {s: json.loads((OUT / "gen" / f"{rung}-s{s}.json").read_text()) for s in SEEDS}
        todo = [(r, rung, s, int(r["id"].rsplit("-", 1)[1]), {}, {"reference": True})
                for s in SEEDS for r in out[s]["test"] if r["id"] not in vet["verdicts"]]
        if todo:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
                for a, rows in zip(todo, ex.map(RC.check_job, todo)):
                    ref = [x for x in rows if x.get("tag") == "reference"]
                    vet["verdicts"][a[0]["id"]] = {"unjudgeable": bool(not ref or ref[0]["unjudgeable"]),
                                                   "why": ref[0].get("unjudgeable_why") if ref else ["not recovered"]}
        bad = {i for i, v in vet["verdicts"].items() if v["unjudgeable"]}
        for s in SEEDS:
            keep = [r for r in out[s]["test"] if r["id"] not in bad]
            vet["removed"] += [r for r in out[s]["test"] if r["id"] in bad and r["id"] not in {g["id"] for g in vet["removed"]}]
            out[s]["test"] = keep
            (OUT / "gen" / f"{rung}-s{s}.json").write_text(json.dumps(out[s]))
        vp.write_text(json.dumps(vet))
        short = {s: n_test_of(rung) - len(out[s]["test"]) for s in SEEDS}
        print(f"vet {rung} round {rd + 1}: {len(todo)} judged, {len(bad)} unjudgeable so far; short per seed {short}", flush=True)
        if all(v <= 0 for v in short.values()):
            return
        step_topup(workers, rung, rejected=vet["removed"])
    raise SystemExit(f"vet {rung}: still short after {rounds} rounds")


def step_run(workers, rung):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    gpus = GPUs()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = []
        only = [int(x) for x in os.environ.get("LADDER_SEEDS", "").split(",") if x]   # 22 Nov: a seed at a time (memory)
        for s in SEEDS:
            if only and s not in only:
                continue
            systems = json.loads((OUT / "gen" / f"{rung}-s{s}.json").read_text())
            for arm in arms_of(rung):
                if not (OUT / rung / f"{arm}-s{s}.json").exists():
                    jobs.append((Lineage(arm, s, rung, pool, gpus), systems))
        log(f"ladder rung {rung} ({RUNGS[rung]['change']}): {len(jobs)} lineages; budgets {RUNGS[rung].get('budgets', BUDGETS)}; test {RUNGS[rung].get('test_budget', TEST_BUDGET)}; Reanalyse {RUNGS[rung].get('reanalyse', REANALYSE)}; time cap {C.TIME_CAP:.0f}s per system; workers {workers}")
        threads = [threading.Thread(target=x.run, args=(sy,), name=x.name) for x, sy in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    log(f"ladder rung {rung}: done")


def step_report(rung):
    import numpy as np
    lines = [f"== Ladder rung {rung} ({RUNGS[rung]['change']}): held-out systems solved per round (of {n_test_of(rung)}); mastery at {mastery_of(rung)}"]
    verdict = {}
    for arm in arms_of(rung):
        m, rows = 0, []
        for s in SEEDS:
            p = OUT / rung / f"{arm}-s{s}.json"
            if not p.exists():
                rows.append(f"s{s}: -")
                continue
            r = json.loads(p.read_text())
            m += r["mastered"]
            fe = [e["first_exact"] for x in r["rounds"] for y in x["wake"] if y["status"] == "done" for e in y["equations"] if e["first_exact"] is not None]
            ra = [x["reanalyse"] for x in r["rounds"]]
            mins = " / ".join(str(round(x.get("seconds", 0) / 60)) for x in r["rounds"])
            first = sum(y["solved"] for y in r["rounds"][0]["wake"])
            rows.append(f"s{s}: {' / '.join(str(x['test_solved']) for x in r['rounds'])} [minutes per round {mins}; first-wake solves {first} of {len(r['rounds'][0]['wake'])}] ({'mastered in ' + str(r['rounds_to_mastery']) if r['mastered'] else 'not mastered'}; "
                        f"median structures before a training solution {np.median(fe) if fe else float('nan'):.0f}; Reanalyse "
                        f"{sum(x['new_equations'] for x in ra)} equations from {sum(x['re_searched'] for x in ra)} re-searched)")
        verdict[arm] = m >= 2 if not SMOKE else m >= 1
        lines.append(f"   {ARM_NAMES[arm]:>16}: " + "; ".join(rows) + f" -> {'masters' if verdict[arm] else 'does not master'} the rung")
        if "budgets" in RUNGS[rung]:
            ext, bok = [], 0
            for s in SEEDS:
                p = OUT / rung / f"{arm}-s{s}.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                med, w300, capped = [], [], 0
                for x in r["rounds"]:
                    fe = [e["first_exact"] for y in x["test"] if y["status"] == "done" for e in y["equations"] if e["first_exact"] is not None]
                    med.append(float(np.median(fe)) if fe else float("nan"))
                    w300.append(sum(y["status"] == "done" and all(e["first_exact"] is not None and e["first_exact"] <= 300 for e in y["equations"]) for y in x["test"]))
                    capped += sum(e["time_capped"] for y in x["wake"] + x["test"] if y["status"] == "done" for e in y["equations"])
                import paired_tries as PT                         # owner, 21 Nov: (b) on paired tries from the rung after q33g
                pt = PT.paired(r)
                b = pt is None or not (pt[2] > pt[1])
                bok += b
                med_txt = "one round" if pt is None else f"paired {pt[0]} equations {pt[1]:.0f} -> {pt[2]:.0f}"
                ext.append(f"s{s}: held-out median tries per solution {' / '.join(f'{v:.0f}' for v in med)} ({med_txt}); held-out solved within 300 "
                           f"{' / '.join(map(str, w300))}; time-capped equations {capped}{'' if b else ' (paired tries rose)'}")
            lines.append(f"   {'':>16}  " + "; ".join(ext) + f" -> (b) {'holds' if bok >= 2 else 'does not hold'} ({bok} of 3)")
    if RUNGS[rung].get("new"):
        # the new pieces' own solve rate on held-out equations (counts only), final round, against the other equations
        import dream_g2 as DR
        d = RUNGS[rung]["d"]
        keys = piece_keys(d)
        new = set(new_keys(rung, keys))
        hill = set(keys[HILL]) if HILL in RUNGS[rung]["new"] else None
        lines.append("   held-out equations solved in the final round: with a new-piece term / without" + ("; Hill equations solved with a Hill term" if hill else ""))
        for arm in arms_of(rung):
            parts = []
            for s in SEEDS:
                p = OUT / rung / f"{arm}-s{s}.json"
                if not p.exists():
                    continue
                st = {x["id"]: x["structure"] for x in json.loads((OUT / "gen" / f"{rung}-s{s}.json").read_text())["test"]}
                t = json.loads(p.read_text())["rounds"][-1]["test"]
                a = b = na = nb = hh = nh = 0
                for y in t:
                    if y["status"] != "done":
                        continue
                    for e in y["equations"]:
                        i = int(e["eq"])
                        true = {DR.role_key(k, i, d) for k in st[y["id"]][i]}
                        ok = e["first_exact"] is not None
                        if true & new:
                            na += 1; a += ok
                        else:
                            nb += 1; b += ok
                        if hill and true & hill and ok:
                            nh += 1; hh += any(DR.role_key(k, i, d) in hill for k in (e["solution"] or []))
                parts.append(f"s{s} {a}/{na} vs {b}/{nb}" + (f"; Hill form {hh}/{nh}" if hill else ""))
            lines.append(f"   {ARM_NAMES[arm]:>16}: " + "; ".join(parts))
    drop = not any(verdict.get(a) for a in LEARNER_ARMS)
    lines.append(f"== Rung {rung}: {'DROP-OFF: no learner arm masters it (stop and report)' if drop else 'mastered by ' + ', '.join(ARM_NAMES[a] for a in LEARNER_ARMS if verdict.get(a))}")
    text = "\n".join(lines)
    (OUT / rung / "report.txt").write_text(text)
    print(text)


def main():
    import shutil
    workers, rung, step = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / rung).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(OUT.resolve()).free / 2 ** 30
    if free < 2:
        raise SystemExit(f"not running {step}: free disk {free:.1f} GB < 2 GB on {OUT.resolve()} (owner's crash guard)")
    {"gen": lambda: step_gen(workers, rung), "run": lambda: step_run(workers, rung), "report": lambda: step_report(rung),
     "topup": lambda: step_topup(workers, rung), "vet": lambda: step_vet(workers, rung)}[step]()


if __name__ == "__main__":
    main()
