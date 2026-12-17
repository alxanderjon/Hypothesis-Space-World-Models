"""Short test of the practice-problem queue fix (owner, 17 Dec 2026): ladder.FifoSemaphore must serve waiting lineages in
the order they started waiting; threading.Semaphore (the old slots) is run on the same scenario for comparison.
Scenario 1 (the exam's problem): lineage A works through a batch of 10 chunks, taking the one slot for each chunk and
releasing it after; lineages B, C, D start waiting while A holds it, each needing one chunk. Pass: B, C, D get the slot in
the order they started waiting, each before A's next chunk once they are waiting.
Scenario 2: 3 slots, 12 lineages that start waiting one by one while all slots are taken. Pass: they are served in the
order they started waiting; never more than 3 hold a slot at once.
Usage: fifo_slots_test.py   (a few seconds; no search, no GPU)"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder as LD                                              # noqa: E402

HOLD = 0.05


def scenario1(sem):
    events, lock = [], threading.Lock()
    t0 = time.perf_counter()

    def note(who, what):
        with lock:
            events.append((time.perf_counter() - t0, who, what))

    def batch():
        for c in range(10):
            note("A", "waits")
            with sem:
                note("A", f"chunk {c + 1}")
                time.sleep(HOLD)

    def one(who, delay):
        time.sleep(delay)
        note(who, "waits")
        with sem:
            note(who, "chunk")
            time.sleep(HOLD)

    ts = [threading.Thread(target=batch)] + [threading.Thread(target=one, args=(w, d)) for w, d in (("B", 0.02), ("C", 0.03), ("D", 0.04))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    got = [(w, x) for _, w, x in events if x != "waits"]
    waits = {w: t for t, w, x in events if x == "waits" and w != "A"}
    order_waited = sorted(waits, key=waits.get)
    order_served = [w for w, _ in got if w != "A"]
    a_before = {w: sum(1 for w2, _ in got[:got.index((w, "chunk"))] if w2 == "A") for w in "BCD"}
    return order_waited, order_served, a_before


def scenario2(sem, n=12, slots=3):
    """The slots are freed one at a time, 50 ms apart, and every lineage then holds its slot for 150 ms, so each hand-off
    happens at its own moment and the order lineages write down is the order they were served."""
    served, lock = [], threading.Lock()
    holders, peak = [0], [0]
    start = threading.Barrier(slots + 1)

    def holder(h):
        with sem:
            start.wait()
            time.sleep(0.3 + 0.05 * h)

    def waiter(k):
        time.sleep(0.02 * (k + 1))                               # start waiting one by one, while all slots are held
        with sem:
            with lock:
                served.append(k)
                holders[0] += 1
                peak[0] = max(peak[0], holders[0])
            time.sleep(0.15)
            with lock:
                holders[0] -= 1

    hs = [threading.Thread(target=holder, args=(h,)) for h in range(slots)]
    for t in hs:
        t.start()
    start.wait()
    ws = [threading.Thread(target=waiter, args=(k,)) for k in range(n)]
    for t in ws:
        t.start()
    for t in hs + ws:
        t.join()
    return served, peak[0]


def main():
    ok = True
    for name, make in (("old: threading.Semaphore", threading.Semaphore), ("new: ladder.FifoSemaphore", LD.FifoSemaphore)):
        waited, served, a_before = scenario1(make(1))
        fifo1 = served == waited and all(v <= 1 for v in a_before.values())
        print(f"{name}: scenario 1: started waiting {waited}, served {served}; A's chunks before each got the slot "
              f"{a_before} -> {'in order' if fifo1 else 'NOT in order'}")
        s2, peak = scenario2(make(3))
        fifo2 = s2 == sorted(s2) and peak <= 3
        print(f"{name}: scenario 2: 12 waiters served in order {s2}; most holding at once {peak} -> "
              f"{'in order' if fifo2 else 'NOT in order'}")
        if name.startswith("new"):
            ok = fifo1 and fifo2
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
