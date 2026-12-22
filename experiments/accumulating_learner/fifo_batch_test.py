"""Short test of ladder.dream_map's practice slots (owner, 22 Dec 2026): a lineage keeps its slot for its whole batch,
and batches waiting for a slot are served in the order they started waiting. Simulated with the real dream_map (fresh
spawn pools, replaced every chunk) and fake practice problems: 2 slots, 6 lineages that start waiting 0.3 s apart, each
a batch of 3 chunks (chunk size 2, 1 worker, problems of 0.2 s).
Pass: (1) at no time are more than 2 batches in progress (a batch runs from its first problem to its last, so its
chunks are back to back on its slot); (2) batches start in the order they started waiting; (3) every lineage gets its
own 12 examples back, in order. The same scenario with the 17-22 Dec code (the slot handed on after every chunk) must
fail (1), so the test can tell the two apart. About a minute.
Usage: fifo_batch_test.py"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def fake_job(args):
    name, k = args[0], args[1]
    t0 = time.time()
    time.sleep(0.2)
    return [(name, k, t0, time.time())] * 2                      # two examples per problem (the yield check needs >= 2)


def old_dream_map(LD, jobs, what):
    """The 17-22 Dec dream_map: the slot is taken and handed on around every chunk."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    out = []
    for c in range(0, len(jobs), LD.DREAM_CHUNK):
        with LD._DREAM_SEM:
            with ProcessPoolExecutor(LD.DREAM_WORKERS, mp_context=get_context("spawn")) as ex:
                out += list(ex.map(LD.rung_dream_job, jobs[c:c + LD.DREAM_CHUNK]))
    return [e for x in out for e in x], sum(bool(x) for x in out)


def scenario(LD, fn):
    LD._DREAM_SEM = LD.FifoSemaphore(2)
    waits, out = {}, {}

    def lineage(i):
        time.sleep(0.3 * i)
        waits[i] = time.time()
        out[i] = fn([(f"L{i}", k) for k in range(6)], f"lineage {i}")[0]

    ts = [threading.Thread(target=lineage, args=(i,)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=120)
    spans = {i: (min(e[2] for e in ex), max(e[3] for e in ex)) for i, ex in out.items()}
    events = sorted([(a, 1) for a, _ in spans.values()] + [(b, -1) for _, b in spans.values()], key=lambda x: (x[0], x[1]))
    live = peak = 0
    for _, step in events:
        live += step
        peak = max(peak, live)
    order = sorted(spans, key=lambda i: spans[i][0])
    own = all(len(out[i]) == 12 and [e[1] for e in out[i]] == [k for k in range(6) for _ in range(2)]
              and all(e[0] == f"L{i}" for e in out[i]) for i in out)
    return peak, order, own, len(out)


def main():
    import ladder as LD
    LD.DREAM_CHUNK, LD.DREAM_WORKERS = 2, 1
    LD.rung_dream_job = fake_job
    LD.log = lambda m: None
    peak, order, own, n = scenario(LD, LD.dream_map)
    ok_new = n == 6 and peak <= 2 and order == list(range(6)) and own
    print(f"new dream_map: {n} lineages finished; at most {peak} batches in progress at once (want <= 2); batches started "
          f"in the order {order} (want 0..5); own examples back in order: {own} -> {'PASS' if ok_new else 'FAIL'}")
    peak_o, order_o, own_o, n_o = scenario(LD, lambda jobs, what: old_dream_map(LD, jobs, what))
    told = peak_o > 2
    print(f"old dream_map (control): at most {peak_o} batches in progress at once; the test tells the two apart: {told}")
    ok = ok_new and told
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
