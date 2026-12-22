"""Quick check (minutes; tiny search budget, no training) of the continued exam's changes of 22 Dec 2026 before the
restart, in its own folder (g2h/exam_cont_quick; the exam's and the continued exam's own files are only read).
How it measures the end goal: it does not; it checks the code paths that decide what is tested and how (a proxy-free
plumbing check). Pass (all must hold):
  1. Flows lineage (network alone, seed 1, from the exam's real 30-task state): its record starts with no test and keeps
     the exam's two test3 scores as history; its test set is set A (here a 2-system quick set A drawn with the quick
     seeds); the start score searches set A with the 30-task prior, is judged with the horizon as written, and becomes the
     first test at 30 tasks; with the quick bar (0) the start score is confirmed on set B, never A.
  2. A second confirmation is drawn as set C (A is the test set, B is used).
  3. A test round on set A (round 4, 50 training systems) appends the test and counts the tests since the last best.
  4. The judging path passes a known-correct answer (the true structure of one quick set-A system) and restores the
     worker's horizon setting afterwards (confirm_judge_job).
  5. Reaction-network lineage: its record starts with the exam's two test3 scores, its test set is test3's first 40,
     and its next confirmation set would be A.
  6. The quick sets are fresh against every saved set, including the 19 Dec quick check's and the continued exam's own.
Prints counts only. Usage: exam_cont_check.py [workers, default 8]"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["EXAM_CONT_QUICK"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import exam_continue as XC
    XM, LD = XC.XM, XC.LD
    assert XC.QUICK and XC.CONT.name == "exam_cont_quick" and not XC.CONT.exists(), "a clean quick folder is needed"
    XM.TEST = (50, 10)                                           # tiny: this checks the code path, not the learner
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ok, t0 = {}, time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        # 6. quick sets, fresh against every saved set
        old = XC.saved_keys()
        sets = {n: XC.draw_set("flows_L1", n, pool) for n in ("A", "B")}
        real = {LD.data_key(r["bursts"]) for p in (LD.G2H / "exam_cont" / "confirm").glob("*.json") for r in json.loads(p.read_text())}
        q = {LD.data_key(r["bursts"]) for s in sets.values() for r in s}
        ok[6] = len(q) == 4 and not (q & old) and not (q & real) and all(r["id"].startswith("g2h-quick3") for s in sets.values() for r in s)
        print(f"6. quick sets: {len(q)} systems, overlap with saved sets {len(q & old)}, with the real confirmation sets "
              f"{len(q & real)} -> {'ok' if ok[6] else 'FAIL'}")

        # 1. flows lineage: start score on set A, confirmation on B
        lin = XC.ContinueLineage("net", 1, "flows_L1", pool, None)
        lin.setup()
        hist = [x["solved"] for x in lin.rec["test3_history"]]
        exam_hist = [XC.judged_score(lin.src / f"r{k}_rollout.json") for k in (1, 2)]
        test = lin.test_records()
        for r in LD.C.records("train", lin.field) + lin.all_tasks() + test:
            lin.recs[r["id"]] = r
        spec = lin.spec()
        spec_ok = spec[0] == "net" and spec[1] == json.loads((XM.EXAM / "flows_L1" / "net-s1.state.json").read_text())["net"]
        first = (lin.rec["tests"] == [] and hist == exam_hist and lin.rec["test_set"] == "A"
                 and [r["id"] for r in test] == [r["id"] for r in sets["A"]] and spec_ok)
        lin.start_score(test)
        st = lin.rec["tests"]
        ok[1] = (first and len(st) == 1 and st[0]["tasks"] == 30 and st[0]["set"] == "A"
                 and (lin.dir / "r2A_test.json").exists() and (lin.dir / "r2A_rollout.json").exists()
                 and [c["set"] for c in lin.rec["confirmations"]] == ["B"]
                 and json.loads((XC.CONT / "flows_L1" / "net-s1.json").read_text())["tests"] == st)
        print(f"1. flows start: no test at first and test3 history {hist} (exam {exam_hist}); prior = the exam's 30-task "
              f"network: {spec_ok}; start score {st[0]['solved']} of {len(test)} on set A at 30; confirmations "
              f"{[c['set'] for c in lin.rec['confirmations']]} -> {'ok' if ok[1] else 'FAIL'}")

        # 2. the next confirmation set is C
        lin.confirm(5, 70)
        ok[2] = [c["set"] for c in lin.rec["confirmations"]] == ["B", "C"] and (XC.CONT / "confirm" / "flows_L1-C.json").exists()
        print(f"2. second confirmation: sets {[c['set'] for c in lin.rec['confirmations']]} -> {'ok' if ok[2] else 'FAIL'}")

        # 3. a test round on set A
        score, new_best, cpu, since = lin.run_test(4, 50, test)
        want = 0 if score > st[0]["solved"] else 1
        ok[3] = (len(lin.rec["tests"]) == 2 and lin.rec["tests"][-1]["tasks"] == 50 and since == want
                 and (lin.dir / "r4_rollout.json").exists())
        print(f"3. test at 50 on set A: {score} of {len(test)}; new best {new_best}; tests since the last best {since} "
              f"(want {want}) -> {'ok' if ok[3] else 'FAIL'}")

        # 4. the judging path on a known-correct answer; the worker's horizon setting restored
        import rollout_check as RC
        r0 = sets["A"][0]
        truth = [{"id": r0["id"], "solved": True, "status": "done",
                  "equations": [{"eq": i, "solution": e["keys"] if isinstance(e, dict) else e} for i, e in enumerate(r0["structure"])]}]
        n_true = lin.judge_full(XC.CONT / "truth_check.json", truth, sets["A"], "truth")
        before = RC.FULL
        XC.confirm_judge_job((r0, lin.rung, 1, int(r0["k"]), {}, {"reference": True}))
        ok[4] = n_true == 1 and RC.FULL == before
        print(f"4. the true structure judged with the horizon as written: {n_true} of 1 passes; horizon setting restored "
              f"({before} -> {RC.FULL}) -> {'ok' if ok[4] else 'FAIL'}")

        # 5. reaction networks keep test3
        rl = XC.ContinueLineage("net", 1, "reactions_L1", pool, None)
        rl.setup()
        rt = rl.test_records()
        nxt = next(chr(c) for c in range(ord("A"), ord("Z") + 1)
                   if chr(c) not in {c["set"] for c in rl.rec["confirmations"]} | ({XC.TEST_SET[rl.field]} - {"test3"}))
        ok[5] = ([x["tasks"] for x in rl.rec["tests"]] == [10, 30] and all(x["from"] == "exam" for x in rl.rec["tests"])
                 and rl.rec["test3_history"] is None and len(rt) == 40 and rt == LD.C.records("test3", "reactions_L1")[:40]
                 and nxt == "A" and rl.test_label() == "test3")
        print(f"5. reaction networks: tests {[(x['tasks'], x['solved']) for x in rl.rec['tests']]} from the exam; test set "
              f"test3 ({len(rt)} systems); next confirmation set {nxt} -> {'ok' if ok[5] else 'FAIL'}")
    good = all(ok.get(k) for k in range(1, 7))
    print(f"{'PASS' if good else 'FAIL'} ({time.time() - t0:.0f} s)")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
