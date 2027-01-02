"""Short test of the flows test-set change (owner, 2 Jan 2027: flows is tested on A plus a new set E, 80 systems, bar 64;
a starting score on the 80 for every flows lineage; the stopping rule's best counts only scores on the 80; a pass of 64
or more is confirmed on 40 new systems the lineage has not seen, bar 32, E never a confirmation set; reaction networks
unchanged). With stand-ins for the searches and the judging (no search, no GPU):
  1. start on the 80, a lineage whose last round ended with a test (and had its confirmation at that round): E searched
     with its network, A + E recorded (of 80), no second confirmation for that network;
  2. the same with no confirmation yet and 64 or more: a confirmation on the next set it has not seen, skipping E (F
     after B, C, D);
  3. a lineage in the middle of a test round: nothing tested now, its first score on the 80 comes from that round;
  4. tests on A + E: both halves searched at once and judged apart, the score is their sum; the set-A scores before the
     switch do not count for the best; a pass of 64 triggers a confirmation (set B first); the count of tests without
     a new best runs on the 80 only (a lineage two tests from stopping on A starts afresh);
  5. reaction networks: one search on test3, bar 32 of 40, every test counts, confirmation sets A, B, ... as before;
  6. set E drawn once when three lineages ask at the same time (the lock), in the quick pool;
  7. a small real draw (2 flows systems, under a test name, in a temporary folder) in the quick pool with the search
     pool replaced by one that fails if used; and the freshness check covers the extra training systems.
A few minutes. Usage: flows80_test.py"""
import json
import os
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
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import exam_continue as EC
    LD = EC.LD
    logs = []
    EC.log = lambda m: (logs.append(m), print("  log:", m[:170], flush=True))
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")))
    EC.CONT = tmp
    (tmp / "confirm").mkdir(parents=True)
    A = [{"id": f"a{i}", "structure": [0] * 4, "k": i} for i in range(40)]
    E = [{"id": f"e{i}", "structure": [0] * 4, "k": i} for i in range(40)]
    (tmp / "confirm" / "flows_L1-A.json").write_text(json.dumps(A))
    (tmp / "confirm" / "flows_L1-E.json").write_text(json.dumps(E))
    ok = {}

    def lineage(field, name, rounds, tests, confs, scores):
        """scores: judged file name -> passes; searches are recorded, judging returns the canned score."""
        x = EC.ContinueLineage.__new__(EC.ContinueLineage)
        x.field, x.name, x.dir, x.recs, x.seed, x.rung = field, name, tmp / field / name, {}, 1, f"exam-{field}"
        x.dir.mkdir(parents=True, exist_ok=True)
        x.rec = {"rounds": rounds, "tests": tests, "confirmations": confs, "test3_history": None}
        x.quick_pool, x.pool = "quick", Forbidden()
        x.searched, x.drawn_for = [], []
        x.search = lambda path, recs, *a: (x.searched.append((path.name, len(recs))),
                                           [{"id": r["id"], "solved": False, "equations": []} for r in recs])[1]
        x.judge_full = lambda path, t, recs, tag: scores[path.name]
        x.strict = lambda rnd, t, test: scores[f"r{rnd}_rollout.json"]
        x.save_rec = lambda: None
        return x

    real_draw = EC.draw_set
    draws = []

    def stand_in_draw(field, name, pool, n=40, what="confirmation set"):
        p = tmp / "confirm" / f"{field}-{name}.json"
        if not p.exists():                                       # as the real one: a saved set is read, not drawn
            draws.append((field, name, what))
            time.sleep(1)
            t = p.with_name(p.name + ".tmp")
            t.write_text(json.dumps([{"id": f"{name}{i}", "structure": [0] * 4, "k": i} for i in range(n)]))
            t.replace(p)
        return json.loads(p.read_text())
    EC.draw_set = stand_in_draw

    hist = [{"tasks": 30, "solved": 22, "set": "A", "from": "the exam's 30-task network re-tested"},
            {"tasks": 50, "solved": 24, "round": 4}, {"tasks": 70, "solved": 26, "round": 6},
            {"tasks": 90, "solved": 34, "round": 8}]
    # 1. last round ended with a test; its confirmation (B, failed) was at that round
    x = lineage("flows_L1", "net-s3", [{"round": 8, "tasks": 90, "test_solved": 34}], [dict(h) for h in hist],
                [{"set": "B", "round": 8, "tasks": 90, "solved": 25, "of": 40, "confirmed": False}],
                {"r8_rolloutE.json": 31})
    x.start_80()
    t = x.rec["tests"][-1]
    ok["1"] = (t == {"tasks": 90, "solved": 65, "of": 80, "set": "A+E", "A": 34, "E": 31, "round": 8, "cpu_hours": 0.0,
                     "from": t.get("from")} and x.searched == [("r8_testE.json", 40)] and len(x.rec["confirmations"]) == 1
               and x.curve() == [t])
    print(f"1. start on the 80 (tested at round 8, confirmation at round 8): {t['solved']} of {t['of']} (A {t['A']}, E {t['E']}); "
          f"searched {x.searched}; confirmations {len(x.rec['confirmations'])} -> {'ok' if ok['1'] else 'FAIL'}")
    # 2. no confirmation yet at that round, 64 or more: confirmed on the next unseen set, E skipped
    x = lineage("flows_L1", "blend-s1", [{"round": 6, "tasks": 70, "test_solved": 34}], [dict(h) for h in hist[:3]],
                [{"set": s, "round": r, "tasks": 10 + 20 * r, "solved": 26, "of": 40, "confirmed": False}
                 for s, r in (("B", 2), ("C", 4), ("D", 5))],
                {"r6_rolloutE.json": 30, "confirmF_rollout.json": 33})
    x.start_80()
    c = x.rec["confirmations"][-1]
    ok["2"] = (x.rec["tests"][-1]["solved"] == 64 and c["set"] == "F" and c["confirmed"] and c["round"] == 6
               and ("flows_L1", "F", "confirmation set") in draws and ("confirmF_test.json", 40) in x.searched)
    print(f"2. start 64 of 80 with no confirmation at that round: confirmation on set {c['set']} ({c['solved']} of {c['of']}, "
          f"confirmed {c['confirmed']}) -> {'ok' if ok['2'] else 'FAIL'}")
    # 3. a lineage in the middle of a test round: nothing now
    x = lineage("flows_L1", "net-s2", [{"round": 7, "tasks": 80}], [dict(h) for h in hist[:3]], [], {})
    x.start_80()
    ok["3"] = x.searched == [] and not x.curve() and any("first score on the 80 comes from the test at the end of this round "
                                                          "(90 training systems)" in m for m in logs)
    print(f"3. in the middle of a test round: searched {x.searched}, curve on the 80 {x.curve()} -> {'ok' if ok['3'] else 'FAIL'}")
    # 4. tests on A + E; the stopping count on the 80 only
    sc = {"confirmB_rollout.json": 29, "confirmC_rollout.json": 30}
    hist4 = [{"tasks": 30, "solved": 35, "set": "A", "from": "the exam's 30-task network re-tested"},
             {"tasks": 50, "solved": 34, "round": 4}, {"tasks": 70, "solved": 33, "round": 6}]   # two tests without a new best
    x = lineage("flows_L1", "net-s2", [{"round": 7, "tasks": 80}], [dict(h) for h in hist4], [], sc)
    out = []
    for rnd, a, e in ((8, 30, 28), (10, 33, 32), (12, 31, 30), (14, 32, 29), (16, 33, 31)):
        sc[f"r{rnd}_rollout.json"], sc[f"r{rnd}_rolloutE.json"] = a, e
        x.searched.clear()
        score, new_best, cpu, since, halves = x.run_test(rnd, 30 + 10 * (rnd - 2), A)
        out.append((score, new_best, since, halves, set(x.searched)))
    ok["4"] = ([(s, n, k) for s, n, k, _, _ in out] == [(58, True, 0), (65, True, 0), (61, False, 1), (61, False, 2),
                                                        (64, False, 3)]
               and all({(f"r{rnd}_test.json", 40), (f"r{rnd}_testE.json", 40)} <= srch
                       for (_, _, _, _, srch), rnd in zip(out, (8, 10, 12, 14, 16)))
               and out[1][3] == {"A": 33, "E": 32}
               and [(c["set"], c["round"]) for c in x.rec["confirmations"]] == [("B", 10), ("C", 16)]
               and len(x.curve()) == 5 and x.rec["tests"][:3] == hist4)
    print(f"4. tests on A+E (score, new best?, tests without a new best): {[(s, n, k) for s, n, k, _, _ in out]}; confirmations "
          f"{[(c['set'], c['round']) for c in x.rec['confirmations']]} (B failed at 65, then C at the next pass, 64); set-A "
          f"history kept ({len(x.rec['tests']) - 5} entries; two tests without a new best on A alone) -> "
          f"{'ok' if ok['4'] else 'FAIL'}")
    # 5. reaction networks unchanged
    sc = {"r8_rollout.json": 33, "r10_rollout.json": 30, "confirmA_rollout.json": 34}
    x = lineage("reactions_L1", "ctrl-s1", [{"round": 7, "tasks": 80}],
                [{"tasks": 10, "solved": 12, "from": "exam"}, {"tasks": 30, "solved": 25, "from": "exam"},
                 {"tasks": 50, "solved": 31, "round": 4}], [], sc)
    r8 = x.run_test(8, 90, A[:40])
    r10 = x.run_test(10, 110, A[:40])
    ok["5"] = (r8[:3:2] == (33, 0.0) and r8[1] and r8[3] == 0 and r10[0] == 30 and not r10[1] and r10[3] == 1
               and [c["set"] for c in x.rec["confirmations"]] == ["A"] and x.searched == [("r8_test.json", 40), ("confirmA_test.json", 40),
                                                                                           ("r10_test.json", 40)]
               and x.test_label() == "test3" and EC.TEST_BAR["reactions_L1"] == 32 and EC.TEST_BAR["flows_L1"] == 64)
    print(f"5. reaction networks: {r8[0]} (new best, since {r8[3]}), then {r10[0]} (since {r10[3]}); confirmations "
          f"{[c['set'] for c in x.rec['confirmations']]}; searches {x.searched} -> {'ok' if ok['5'] else 'FAIL'}")
    # 6. set E drawn once, three lineages at once
    (tmp / "confirm" / "flows_L1-E.json").unlink()
    draws.clear()
    got = []
    ths = []
    for nm in ("blend-s1", "net-s1", "fresh-s1"):
        y = lineage("flows_L1", nm, [], [], [], {})
        ths.append(threading.Thread(target=lambda y=y: got.append(len(y.extra_records()))))
    for th in ths:
        th.start()
    for th in ths:
        th.join(timeout=60)
    ok["6"] = draws == [("flows_L1", "E", "test set")] and got == [40, 40, 40]
    print(f"6. set E asked for by three lineages at once: draws {draws}; each got {got} -> {'ok' if ok['6'] else 'FAIL'}")
    # 7. a real small draw in the quick pool (a test name, so the real set E's systems are not the ones drawn here)
    EC.draw_set = real_draw
    print(f"   (modules under test: {EC.__file__}, {LD.__file__})")
    Forbidden.used = 0
    extra = LD.G2H / "exam_cont" / "train_extra" / "reactions_L1.json"
    n_extra = len(json.loads(extra.read_text())) if extra.exists() else 0
    keys = EC.saved_keys()                                       # reads the real saved sets (read only)
    covered = all(LD.data_key(r["bursts"]) in keys for r in (json.loads(extra.read_text()) if extra.exists() else []))
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as quick:
        y = lineage("flows_L1", "net-s9", [], [], [], {})
        y.quick_pool = quick
        tq = time.time()
        recs = EC.draw_set("flows_L1", "Etest", y.quick(), n=2, what="test set")
        ok["7"] = (len(recs) == 2 and Forbidden.used == 0 and (tmp / "confirm" / "flows_L1-Etest.json").exists()
                   and covered and n_extra > 0 and not any(LD.data_key(r["bursts"]) in keys for r in recs))
    print(f"7. a real 2-system draw in the quick pool: {len(recs)} kept in {time.time() - tq:.0f} s; search pool used "
          f"{Forbidden.used} times; the freshness check covers the {n_extra} extra training systems: {covered}; drawn "
          f"systems fresh: {not any(LD.data_key(r['bursts']) in keys for r in recs)} -> {'ok' if ok['7'] else 'FAIL'}")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    good = all(ok.values())
    print("PASS" if good else "FAIL")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
