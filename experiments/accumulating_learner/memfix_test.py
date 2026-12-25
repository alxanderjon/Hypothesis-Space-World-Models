"""Few-minute test of the continued exam's memory fixes (owner, 25 Dec 2026), on a stand-in for the learning step: no
search, no GPU, nothing of the exam's touched. How it measures the end goal: it does not; it checks whether the run's
memory can be kept from growing (a plumbing check).

The stand-in copies the real step's memory pattern: lineage threads each build practice batches through short-lived
spawn pools replaced every 100 problems (ladder.dream_map), with examples shaped like the real ones at 4 variables
(dream_g2.make_examples: a dict per example of a float16 (4683 x 6) array, an int16 and three bool arrays of 4683, a
small float32; about 17 per problem). The batch is kept until the "training", which pickles replay + practice to one
file as train_phase does, writes it, deletes it, and drops the data. Each thread also keeps a few small objects per
chunk (as the real run keeps records, solutions and search results), which scatter long-lived allocations among the
practice data. The process's resident memory is read after every training.

Configurations (one process each, since the C library reads MALLOC_ARENA_MAX at start):
  none   no fix;
  trim   fix 1: after each training, gc.collect() and malloc_trim(0), memory logged before and after;
  arena  fix 2: MALLOC_ARENA_MAX=4;
  both   fixes 1 and 2.
Pass for a fix: over the trainings after the first round, resident memory grows by under 0.2 GB per training, against
the no-fix run's growth. Usage: memfix_test.py driver | memfix_test.py one <trim 0|1> (internal)"""
import ctypes
import gc
import os
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path

V, NF = 4683, 6
THREADS, TRAININGS, PROBLEMS, CHUNK, WORKERS = (int(x) for x in os.environ.get("MEMFIX", "8,3,1000,100,4").split(","))
REPLAY_NEW = 100                                           # examples of newly solved systems kept per training
TMP = Path(os.environ.get("TMPDIR", "/tmp"))


def rss_gb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 2 ** 20
    return 0.0


def fake_problem(args):
    """One practice problem's examples, shaped like dream_g2.make_examples' at 4 variables."""
    import numpy as np
    name, k = args
    rng = np.random.default_rng(hash((name, k)) % 2 ** 32)
    out = []
    for _ in range(int(rng.integers(10, 25))):
        out.append({"eq": int(rng.integers(4)), "d": 4, "gids": rng.integers(0, 3000, V).astype(np.int16),
                    "F": rng.random((V, NF), dtype=np.float32).astype(np.float16), "add": rng.random(V) < 0.01,
                    "rem": rng.random(V) < 0.01, "inS": rng.random(V) < 0.01,
                    "state": rng.random(5, dtype=np.float32)})
    return out


def one(trim):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import numpy as np
    libc = ctypes.CDLL("libc.so.6")
    lock, rows = threading.Lock(), []
    keep = {i: [] for i in range(THREADS)}                       # long-lived small objects per thread

    def lineage(i):
        time.sleep(3 * i)                                        # staggered, as the lineages are
        for r in range(TRAININGS):
            with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as ex:   # learn(): examples of newly solved
                keep[i] += [e for x in ex.map(fake_problem, [(f"R{i}-r{r}", k) for k in range(REPLAY_NEW // 17)]) for e in x]
            fant = []
            for c in range(0, PROBLEMS, CHUNK):
                with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as ex:
                    part = list(ex.map(fake_problem, [(f"L{i}-r{r}", k) for k in range(c, c + CHUNK)]))
                fant += [e for x in part for e in x]
                keep[i] += [{"id": f"L{i}-{r}-{c}-{j}", "v": np.zeros(int(200 + 50 * j))} for j in range(20)]
            replay = keep[i][-500:]
            data = replay + fant
            blob = pickle.dumps(data)                            # train_phase: the examples file for the GPU job
            p = TMP / f"memfix-{os.getpid()}-{i}-{r}.pkl"
            p.write_bytes(blob)
            del blob
            p.unlink()
            n = len(data)
            del data, fant, replay, part
            before = rss_gb()
            if trim:
                gc.collect()
                libc.malloc_trim(0)
            after = rss_gb()
            with lock:
                rows.append((time.time(), i, r, n, before, after))
    t0, r0 = time.time(), rss_gb()
    ts = [threading.Thread(target=lineage, args=(i,)) for i in range(THREADS)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    rows.sort()
    print(f"start {r0:.2f} GB")
    for k, (t, i, r, n, b, a) in enumerate(rows):
        print(f"training {k + 1:2d} (thread {i}, its {r + 1}): {n} examples; resident {b:.2f} GB before the clean-up, {a:.2f} GB after")
    later = [a for (_, _, r, _, _, a) in rows if r >= 1]
    first_round_end = max(a for (_, _, r, _, _, a) in rows if r == 0)
    slope = (rows[-1][5] - first_round_end) / max(1, len(later))
    print(f"RESULT growth after the first round: {slope:.3f} GB per training; end {rows[-1][5]:.2f} GB; {time.time() - t0:.0f} s")


def driver():
    py = sys.executable
    res = {}
    for name, trim, arena in (("none", 0, None), ("trim", 1, None), ("arena", 0, "4"), ("both", 1, "4")):
        env = dict(os.environ)
        env.pop("MALLOC_ARENA_MAX", None)
        if arena:
            env["MALLOC_ARENA_MAX"] = arena
        out = subprocess.run([py, "-u", __file__, "one", str(trim)], env=env, capture_output=True, text=True, timeout=1800)
        print(f"== {name} (trim {trim}, MALLOC_ARENA_MAX {arena or 'unset'})\n{out.stdout}{out.stderr[-2000:]}", flush=True)
        line = [x for x in out.stdout.splitlines() if x.startswith("RESULT")]
        res[name] = float(line[0].split()[6]) if line else None
    print("== summary: growth per training after the first round (GB):", res)
    base = res.get("none")
    for k in ("trim", "arena", "both"):
        v = res.get(k)
        ok = v is not None and v < 0.2
        print(f"{k}: {v} -> {'stops the growth' if ok else 'does NOT stop the growth'} (no fix: {base})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        one(int(sys.argv[2]))
    else:
        driver()
