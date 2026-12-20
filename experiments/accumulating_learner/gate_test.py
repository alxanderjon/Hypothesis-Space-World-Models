"""Short test of exam_continue.GroupGate (owner, 20 Dec 2026: the reference arms follow the learner arms of their field and
seed and stop when the last learner arm stops). Simulated lineages, no search: in group (field, 1) blend stops at 90 and
net at 110 training systems; in group (field, 2) both learners stop at 70. The reference arms (ctrl, fresh) try to run
ahead. Pass: no reference arm ever starts a round no learner of its group has started; each reference arm stops exactly
at the later learner's stopping point (110 and 70). A few seconds.
Usage: gate_test.py"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exam_continue as XC                                       # noqa: E402

STOP = {(1, "blend"): 90, (1, "net"): 110, (2, "blend"): 70, (2, "net"): 70}


def main():
    gate = XC.GroupGate()
    events, bad, lock = [], [], threading.Lock()
    started = {}

    def learner(seed, arm, pace):
        n = 30
        while True:
            n += 10
            gate.learner_started("f", seed, arm, n)
            with lock:
                started.setdefault(seed, set()).add(n)
                events.append((seed, arm, n))
            time.sleep(pace)
            if n >= STOP[(seed, arm)]:
                gate.learner_stopped("f", seed, arm, n)
                return

    def reference(seed, arm, out):
        n = 30
        while True:
            go = gate.reference_next("f", seed, n + 10, poll=0.05)
            if go != "go":
                out[(seed, arm)] = n
                return
            n += 10
            with lock:
                if n not in started.get(seed, set()):
                    bad.append((seed, arm, n))
                events.append((seed, arm, n))
            time.sleep(0.001)                                    # the references are fast: they try to run ahead

    out = {}
    ts = [threading.Thread(target=learner, args=(s, a, p)) for s, a, p in ((1, "blend", 0.02), (1, "net", 0.03), (2, "blend", 0.02), (2, "net", 0.01))]
    ts += [threading.Thread(target=reference, args=(s, a, out)) for s in (1, 2) for a in ("ctrl", "fresh")]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
    want = {(1, "ctrl"): 110, (1, "fresh"): 110, (2, "ctrl"): 70, (2, "fresh"): 70}
    ok = not bad and out == want
    print(f"reference arms stopped at {out} (want {want}); rounds started before any learner of the group: {bad}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
