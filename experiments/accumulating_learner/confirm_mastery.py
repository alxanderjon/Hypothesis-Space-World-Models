"""Re-check of past mastery verdicts (owner, 19 Dec 2026: "mastery is never a lucky pass"). For a rung: newly drawn
held-out systems (the rung's own generator and rules, new seeds, fresh against every earlier set, vetted judgeable like any
held-out set, as many per seed as the rung's held-out set), searched with each re-checked lineage's guidance of the round
that passed (search only: no training), one answer per system (the search's simplest exact fit) judged under the
definition of solved. A lineage confirms if it reaches the rung's bar again; a verdict ("this arm masters this rung") holds
if at least 2 of 3 seeds confirm. Prints counts only.
Usage: confirm_mastery.py <gen|search|judge|report> <rung> [workers] [n per seed, default the rung's held-out size]
Outputs: g2h/ladder/confirm/<rung>-s<seed>.json (systems), g2h/ladder/confirm/<rung>/ (vetting, searches, judging)."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder as LD                                              # noqa: E402

VERDICTS = [("cr", "blend"), ("cr", "fresh"), ("q43r", "fresh"), ("q43r", "match")]     # the 4 under the real definition
TAG = os.environ.get("CONFIRM_TAG", "confirm")                  # "confirm_quick" for the quick check (other systems)
CONF = LD.OUT / TAG


def lineages(rung):
    """[(arm, seed, round that passed)] of the re-checked verdicts on this rung: every lineage counted as mastered."""
    out = []
    for r_, arm in VERDICTS:
        if r_ != rung:
            continue
        for s in LD.SEEDS:
            p = LD.OUT / rung / f"{arm}-s{s}.json"
            rec = json.loads(p.read_text())
            if rec.get("mastered"):
                out.append((arm, s, int(rec["rounds_to_mastery"])))
    return out


def all_keys():
    """Data keys of every system set saved so far: the folders ladder.earlier_keys reads (no rung left out), the exam's
    field systems and every confirmation set. Empty or broken files are skipped and counted."""
    import pickle
    import cycles_g2h as C
    files = [p for d in [LD.G2H / x for x in LD.EARLIER] + [LD.OUT / "gen", C.SYS] + list(LD.OUT.glob("confirm*"))
             if d.is_dir() for p in sorted(d.iterdir()) if p.suffix in (".json", ".pkl")]
    keys, skipped = set(), 0
    for p in files:
        try:
            obj = json.loads(p.read_text()) if p.suffix == ".json" else pickle.loads(p.read_bytes())
        except Exception:
            skipped += 1
            continue

        def walk(o):
            if isinstance(o, dict):
                if o.get("bursts") is not None:
                    yield o
                else:
                    for v in o.values():
                        yield from walk(v)
            elif isinstance(o, list):
                for v in o:
                    yield from walk(v)
        keys |= {LD.data_key(r["bursts"]) for r in walk(obj)}
    print(f"freshness: {len(keys)} earlier systems from {len(files)} files ({skipped} empty or unreadable, skipped)", flush=True)
    return keys


def draw(rung, idx, workers):
    """{seed: [records]} for the given {seed: [k]} (accepted draws only)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    R = LD.RUNGS[rung]
    keys = LD.piece_keys(R["d"])
    allowed = {lv: keys[lv] for lv in R["levels"]}
    new = LD.new_keys(rung, keys)
    jobs = [(s, k, (f"{TAG}-{rung}-s{s}-test", k, allowed, R["terms"], R["d"], new, False, R.get("max_k"), R.get("strict", False)))
            for s, ks in idx.items() for k in ks]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(LD.gen_job, [a for _, _, a in jobs]))
    out = {s: [] for s in idx}
    for (s, k, _), r in zip(jobs, res):
        if r["accepted"]:
            out[s].append({"id": f"{TAG}-{rung}-s{s}-test-{k}", "rung": rung, "structure": r["structure"], "bursts": r["bursts"],
                           "desc": r.get("desc"), "test_starts": (r.get("test") or {}).get("starts"),
                           "horizon": (r.get("test") or {}).get("T")})
    return out, sum(not r["accepted"] for r in res)


def step_gen(rung, workers, n, rounds=6):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import rollout_check as RC
    d = CONF / rung
    d.mkdir(parents=True, exist_ok=True)
    old = all_keys()
    kept = {s: [] for s in LD.SEEDS}
    used = {s: 0 for s in LD.SEEDS}
    log = {"drawn": 0, "not accepted": 0, "clash": 0, "unjudgeable": 0, "unjudgeable_why": {}}
    t0 = time.time()
    for rd in range(rounds):
        need = {s: n - len(kept[s]) for s in LD.SEEDS if len(kept[s]) < n}
        if not need:
            break
        idx = {s: list(range(used[s], used[s] + m + (m + 3) // 4)) for s, m in need.items()}   # a quarter extra
        for s, ks in idx.items():
            used[s] += len(ks)
        got, rej = draw(rung, idx, workers)
        log["drawn"] += sum(map(len, idx.values()))
        log["not accepted"] += rej
        fresh = {s: [] for s in got}
        for s, rs in got.items():
            for r in rs:
                k = LD.data_key(r["bursts"])
                if k in old:
                    log["clash"] += 1
                    continue
                old.add(k)
                fresh[s].append(r)
        todo = [(r, rung, s, int(r["id"].rsplit("-", 1)[1]), {}, {"reference": True}) for s, rs in fresh.items() for r in rs]
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for a, rows in zip(todo, ex.map(RC.check_job, todo)):
                ref = [x for x in rows if x.get("tag") == "reference"]
                if not ref or ref[0]["unjudgeable"]:
                    log["unjudgeable"] += 1
                    for w in (ref[0].get("unjudgeable_why") if ref else ["not recovered"]) or ["?"]:
                        log["unjudgeable_why"][w] = log["unjudgeable_why"].get(w, 0) + 1
                    continue
                s = a[2]
                if len(kept[s]) < n:
                    kept[s].append(a[0])
        print(f"gen {rung} round {rd + 1}: {log} kept per seed { {s: len(v) for s, v in kept.items()} } "
              f"({time.time() - t0:.0f}s)", flush=True)
    for s in LD.SEEDS:
        (CONF / f"{rung}-s{s}.json").write_text(json.dumps({"test": kept[s]}))
    (d / "gen_log.json").write_text(json.dumps(dict(log, seconds=time.time() - t0, per_seed={s: len(v) for s, v in kept.items()})))
    if any(len(v) < n for v in kept.values()):
        raise SystemExit(f"gen {rung}: short of {n} judgeable systems per seed")


def spec_of(rung, arm, s, k):
    base = LD.OUT / rung / f"{arm}-s{s}"
    net = str(base / f"learn{k}")
    if arm in LD.BLEND_LIKE:
        return ("confidence", net, {dd: str(base / f"library_learn{k}_d{dd}.npy") for dd in sorted({LD.RUNGS[rung]["d"], 2})})
    return ("net", net)


def step_search(rung, workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    budget, cap = LD.RUNGS[rung].get("test_budget", LD.TEST_BUDGET)
    todo = []
    for arm, s, k in lineages(rung):
        p = CONF / rung / f"{arm}-s{s}_test.json"
        if p.exists():
            continue
        recs = json.loads((CONF / f"{rung}-s{s}.json").read_text())["test"]
        spec = spec_of(rung, arm, s, k)
        todo.append((p, arm, s, k, [(r, spec, s, budget, cap) for r in recs]))
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:       # every lineage's searches in one pool
        futs = [(p, arm, s, k, [ex.submit(LD.search_job, a) for a in jobs]) for p, arm, s, k, jobs in todo]
        for p, arm, s, k, fs in futs:
            res = [f.result() for f in fs]
            p.write_text(json.dumps(res, default=float))
            capped = sum(bool(e.get("time_capped")) for y in res for e in y.get("equations", []))
            print(f"search {rung} {arm}-s{s} (round {k}'s guidance): {sum(y['solved'] for y in res)} of {len(res)} with an "
                  f"exact answer for every equation; status {sorted({y['status'] for y in res})}; equations stopped by the "
                  f"time limit {capped} ({time.time() - t0:.0f}s)", flush=True)


def step_judge(rung, workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import rollout_check as RC
    jobs = []
    for s in LD.SEEDS:
        recs = json.loads((CONF / f"{rung}-s{s}.json").read_text())["test"]
        found = {}
        for arm, s2, k in lineages(rung):
            if s2 != s:
                continue
            for y in json.loads((CONF / rung / f"{arm}-s{s}_test.json").read_text()):
                if y["solved"]:
                    sol = [None] * len(y["equations"])
                    for e in y["equations"]:
                        sol[int(e["eq"])] = e["solution"]
                    found.setdefault(y["id"], {})[(f"{arm}-s{s}", k)] = sol
        jobs += [(r, rung, s, int(r["id"].rsplit("-", 1)[1]), found[r["id"]]) for r in recs if r["id"] in found]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        rows = [x for part in ex.map(RC.check_job, jobs) for x in part]
    (CONF / rung / "rollout.json").write_text(json.dumps(rows, default=float))
    print(f"judge {rung}: {len(jobs)} systems with answers judged ({time.time() - t0:.0f}s)", flush=True)


def step_report(rung):
    rows = json.loads((CONF / rung / "rollout.json").read_text())
    bar, n = LD.mastery_of(rung), LD.n_test_of(rung)
    conf = {}
    for arm, s, k in lineages(rung):
        tag = f"{arm}-s{s}"
        passed = {r["id"] for r in rows if r.get("tag") == tag and r.get("passes")}
        unj = {r["id"] for r in rows if r.get("tag") == tag and r.get("unjudgeable")}
        old = json.loads((LD.OUT / rung / f"{tag}.json").read_text())
        conf[(arm, s)] = len(passed) >= bar
        print(f"{rung} {tag}: passed in round {k} with {old['rounds'][k - 1]['test_solved']} of {n} (rounds: "
              f"{[x['test_solved'] for x in old['rounds']]}); on {n} new held-out systems, round {k}'s guidance solves "
              f"{len(passed)} (bar {bar}; unjudgeable {len(unj)}) -> {'CONFIRMED' if conf[(arm, s)] else 'NOT confirmed'}")
    for r_, arm in VERDICTS:
        if r_ != rung:
            continue
        ok = sum(v for (a, _), v in conf.items() if a == arm)
        print(f"verdict '{arm} masters {rung}': {ok} of 3 seeds confirmed -> {'HOLDS' if ok >= 2 else 'DOES NOT HOLD'}")


def main():
    step, rung = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    if step == "gen":
        step_gen(rung, workers, int(sys.argv[4]) if len(sys.argv) > 4 else LD.n_test_of(rung))
    elif step == "search":
        step_search(rung, workers)
    elif step == "judge":
        step_judge(rung, workers)
    elif step == "report":
        step_report(rung)


if __name__ == "__main__":
    main()
