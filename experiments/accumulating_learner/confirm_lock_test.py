"""Short test of the confirmation-set fix (owner, 28 Dec 2026: "Draw and check new confirmation sets in the quick pool
... Take the confirmation lock only while a set actually has to be drawn") and of the other short jobs moved to the quick
pool under the owner's rule of the same day (judging of tests and confirmations, more training systems).
  A. Three lineages confirm at once (stand-in draw of 5 s, no search): one draws a new set and holds the lock; one whose
     set is saved starts at once; one that needs the set being drawn waits, then reads it (the set is drawn once).
  B. With the search pool replaced by one that fails if used, in a temporary folder:
     a small real confirmation-set draw (2 reaction-network systems) runs in the quick pool;
     the judging of 2 solved training systems (judge_full and the test3 judging, strict) runs in the quick pool;
     more training systems (2) are drawn in the quick pool.
A few minutes; no search, no GPU. Usage: confirm_lock_test.py"""
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Forbidden:
    used = 0

    def submit(self, *a, **k):
        Forbidden.used += 1
        raise RuntimeError("the search pool was used for a quick job")

    def map(self, *a, **k):
        Forbidden.used += 1
        raise RuntimeError("the search pool was used for a quick job")


def main():
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import exam_continue as EC
    LD = EC.LD
    logs = []
    EC.log = lambda m: (logs.append((time.time(), m)), print("  log:", m[:160], flush=True))
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")))
    EC.CONT = tmp
    ok = {}
    # A: the lock
    (tmp / "confirm").mkdir(parents=True)
    (tmp / "confirm" / "reactions_L1-A.json").write_text(json.dumps([{"id": "a1"}, {"id": "a2"}]))
    draws = []

    def slow_draw(field, name, pool, n=40):
        p = tmp / "confirm" / f"{field}-{name}.json"
        if p.exists():
            return json.loads(p.read_text())
        draws.append((field, name))
        time.sleep(5)
        t = p.with_name(p.name + ".tmp")
        t.write_text(json.dumps([{"id": f"{name}{i}"} for i in range(2)]))
        t.replace(p)
        return json.loads(p.read_text())
    real_draw, EC.draw_set = EC.draw_set, slow_draw

    def lineage(field, name, seen):
        x = EC.ContinueLineage.__new__(EC.ContinueLineage)
        x.field, x.name, x.dir, x.recs = field, name, tmp, {}
        x.rec = {"confirmations": [{"set": s, "round": 1, "confirmed": False} for s in seen]}
        x.quick_pool, x.pool = "quick", Forbidden()
        x.search = lambda path, recs, *a: [{"id": r["id"], "solved": False} for r in recs]
        x.judge_full = lambda path, t, recs, tag: 0
        return x
    drawer = lineage("flows_L1", "blend-s1", ["B"])              # needs C (flows: A is the test set)
    saved = lineage("reactions_L1", "net-s1", [])                # needs A, which is saved
    waiter = lineage("flows_L1", "blend-s3", ["B"])              # needs C too
    t0 = time.time()
    ths = [threading.Thread(target=drawer.confirm, args=(4, 50))]
    ths[0].start()
    time.sleep(0.5)                                              # the drawer holds the lock first
    ths += [threading.Thread(target=saved.confirm, args=(6, 70)), threading.Thread(target=waiter.confirm, args=(4, 50))]
    for t in ths[1:]:
        t.start()
    for t in ths:
        t.join(timeout=60)
    start = {m.split(":")[0].split()[-1]: when - t0 for when, m in logs if "confirmation on set" in m}
    ok["A"] = (start.get("net-s1", 99) < 2 and 4.5 < start.get("blend-s1", 0) < 8 and 4.5 < start.get("blend-s3", 0) < 8
               and draws == [("flows_L1", "C")])
    print(f"A. started after: net-s1 (set saved) {start.get('net-s1', -1):.1f} s; blend-s1 (drew C) "
          f"{start.get('blend-s1', -1):.1f} s; blend-s3 (waited for C) {start.get('blend-s3', -1):.1f} s; draws {draws} "
          f"-> {'ok' if ok['A'] else 'FAIL'}")
    # B: the quick pool, real jobs (the modules under test stay the ones imported above; no reload)
    EC.draw_set = real_draw
    print(f"   (modules under test: {EC.__file__}, {LD.__file__})")
    Forbidden.used = 0
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as quick:
        tq = time.time()
        recs = EC.draw_set("reactions_L1", "pooltest", quick, n=2)
        ok["draw"] = len(recs) == 2 and Forbidden.used == 0 and (tmp / "confirm" / "reactions_L1-pooltest.json").exists()
        print(f"B1. confirmation-set draw in the quick pool: {len(recs)} systems in {time.time() - tq:.0f} s; search pool used "
              f"{Forbidden.used} times -> {'ok' if ok['draw'] else 'FAIL'}")
        st = json.loads((LD.G2H / "exam_cont" / "reactions_L1" / "net-s1.state.json").read_text())
        train = {r["id"]: r for r in LD.C.records("train", "reactions_L1")}
        pick = [s for s in st["sols"] if s in train and len(st["sols"][s]) == len(train[s]["structure"])][:2]
        x = EC.ContinueLineage.__new__(EC.ContinueLineage)
        x.field, x.name, x.seed, x.rung, x.dir = "reactions_L1", "net-s9", 1, "exam-reactions_L1", tmp
        x.quick_pool, x.pool = quick, Forbidden()
        t = [{"id": s, "solved": True, "equations": [{"eq": int(i), "solution": v} for i, v in st["sols"][s].items()]}
             for s in pick]
        tq = time.time()
        n_full = x.judge_full(tmp / "jf_rollout.json", [dict(y) for y in t], [train[s] for s in pick], "jf")
        n_strict = LD.Lineage.strict(x, 99, [dict(y) for y in t], [train[s] for s in pick])
        ok["judge"] = Forbidden.used == 0 and (tmp / "jf_rollout.json").exists() and (tmp / "r99_rollout.json").exists()
        print(f"B2. judging of {len(pick)} solved training systems in the quick pool ({time.time() - tq:.0f} s): judge_full "
              f"{n_full} pass, strict {n_strict} pass; search pool used {Forbidden.used} times -> {'ok' if ok['judge'] else 'FAIL'}")
        # 2 Jan 2027: the freshness check covers the extra training systems already drawn, so the temporary folder starts
        # from a copy of the real ones (the draw then continues after them, as the exam's would)
        extra = tmp / "train_extra" / "reactions_L1.json"
        real_extra = LD.G2H / "exam_cont" / "train_extra" / "reactions_L1.json"
        extra.parent.mkdir(parents=True, exist_ok=True)
        if real_extra.exists():
            extra.write_text(real_extra.read_text())
        n0 = len(json.loads(extra.read_text())) if extra.exists() else 0
        tq = time.time()
        x.more_tasks(n=2)
        n1 = len(json.loads(extra.read_text())) if extra.exists() else 0
        ok["more"] = Forbidden.used == 0 and n1 > n0
        print(f"B3. more training systems in the quick pool ({time.time() - tq:.0f} s): "
              f"{n1 - n0} drawn after the {n0} already there; search pool used {Forbidden.used} times "
              f"-> {'ok' if ok['more'] else 'FAIL'}")
    good = all(ok.values())
    print("PASS" if good else "FAIL")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
