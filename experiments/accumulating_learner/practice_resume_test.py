"""Short test of the practice batches' restart safety (owner, 25 Dec 2026: "save practice problems every 100, so any
later restart or crash loses at most 100 per batch"), on ladder.dream_map with stand-in problems (no search, no GPU).
  A. A batch interrupted in its third chunk and run again reuses its two saved chunks, builds the rest, and returns
     exactly the list an uninterrupted batch returns (same examples, same order, same count of problems with examples).
  B. A batch whose chunks are all saved returns at once, without waiting for a practice slot.
  C. After a restart the slots are held for a moment, then given in the order the batches first started waiting (the
     saved time), not the order they came back.
  D. drop_chunks removes the saved files.
A few seconds to a minute. Usage: practice_resume_test.py"""
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
FAIL_FROM = None


def fake_job(args):
    name, k = args[0], args[1]
    if FAIL_FROM is not None and k >= FAIL_FROM:
        raise RuntimeError("stand-in interruption")
    return [{"name": name, "k": k, "j": j} for j in range(k % 3 + 2)] if k % 7 else []


def fail_job(args):
    if args[1] >= 250:
        raise RuntimeError("stand-in interruption")
    return fake_job(args)


def main():
    import ladder as LD
    LD.DREAM_CHUNK, LD.DREAM_WORKERS = 100, 2
    LD.MIN_EXAMPLES_PER_DREAM = 0.5
    LD.log = lambda m: logs.append(m)
    tmp = Path(tempfile.mkdtemp(dir="/SSD/alex/tmp"))
    ok = {}
    jobs = [("batch", k) for k in range(500)]
    LD._DREAM_SEM = LD.FifoSemaphore(2)
    # A: uninterrupted, then interrupted + resumed
    LD.rung_dream_job = fake_job
    full = LD.dream_map(jobs, "full", save=tmp / "full")
    LD.rung_dream_job = fail_job
    try:
        LD.dream_map(jobs, "resumed", save=tmp / "res")
        interrupted = False
    except RuntimeError:
        interrupted = True
    saved = sorted(p.name for p in tmp.glob("res_chunk*.json"))
    LD.rung_dream_job = fake_job
    resumed = LD.dream_map(jobs, "resumed", save=tmp / "res")
    ok["A"] = interrupted and saved == ["res_chunk00000.json", "res_chunk00100.json", "res_chunkwait.json"] and resumed == full \
        and any("2 of 5 chunks saved before a restart" in m for m in logs)
    print(f"A. interrupted in chunk 3: {interrupted}; saved before the restart {saved}; resumed == uninterrupted: "
          f"{resumed == full} ({len(full[0])} examples, {full[1]} problems with examples) -> {'ok' if ok['A'] else 'FAIL'}")
    # B: all saved -> no slot needed (both slots held by others)
    LD._DREAM_SEM = LD.FifoSemaphore(2)
    LD._DREAM_SEM.acquire(); LD._DREAM_SEM.acquire()
    t0 = time.time()
    again = LD.dream_map(jobs, "all saved", save=tmp / "res")
    ok["B"] = again == full and time.time() - t0 < 30
    print(f"B. all chunks saved, no slot free: returned in {time.time() - t0:.1f} s, same result: {again == full} -> {'ok' if ok['B'] else 'FAIL'}")
    # C: hold, then the saved waiting order
    sem = LD.FifoSemaphore(1)                                    # one slot: every grant at its own moment
    sem.hold_until(time.time() + 2.0)
    order, lock = [], threading.Lock()
    since = {0: 50.0, 1: 10.0, 2: 40.0, 3: 20.0, 4: 60.0, 5: 30.0}   # first started waiting (seconds, any clock)

    def lineage(i):
        time.sleep(0.05 * i)                                     # they come back in the order 0..5
        sem.acquire(since=since[i])
        with lock:
            order.append(i)
        time.sleep(0.3)
        sem.release()
    ts = [threading.Thread(target=lineage, args=(i,)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
    want = sorted(since, key=since.get)
    ok["C"] = order == want
    print(f"C. after the hold, slots given in the order {order} (want {want}, by when each first waited) -> {'ok' if ok['C'] else 'FAIL'}")
    # D
    LD.drop_chunks(tmp / "res")
    ok["D"] = not list(tmp.glob("res_chunk*"))
    print(f"D. drop_chunks: {len(list(tmp.glob('res_chunk*')))} files left -> {'ok' if ok['D'] else 'FAIL'}")
    shutil.rmtree(tmp, ignore_errors=True)
    good = all(ok.values())
    print("PASS" if good else "FAIL")
    sys.exit(0 if good else 1)


logs = []
if __name__ == "__main__":
    main()
