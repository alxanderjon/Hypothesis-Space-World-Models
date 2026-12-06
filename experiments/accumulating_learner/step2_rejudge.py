"""Step 2 of the harder fields, re-judged under the current definition of solved (owner, 6 Dec: the exam's baseline).

Step 2 (14-15 November) tested its 16 lineages (confidence blend, network alone, made-up control, fresh network; 2
seeds; reaction networks and flows) after 10 and after 30 training tasks on the 40 test systems per field drawn for it
("test3", seeds g2h-test3-{field}-k), at 300 structures per equation, and judged whole systems with g1_systems.py's
old rule. Here every test system's reference (its true structure refitted from its recordings) and every distinct
solution found on the recordings by any lineage and checkpoint go through rollout_check.check_job (option B). The
systems were drawn before 23 November without the boundedness rule, so they are judged retroactively: each test start
counts while the true system stays bounded, for at least one time constant (ROLLOUT_FULL=0). Counts only.
Usage: step2_rejudge.py <workers> <check|run|report>"""

import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
os.environ.setdefault("ROLLOUT_FULL", "0")
import ladder as LD                                              # noqa: E402

SYS = Path("/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g1/systems")
STEP2 = LD.G2H / "step2" / "test"
OUT = LD.G2H / "step2_rejudge"
FIELDS = ("reactions_L1", "flows_L1")
PAT = re.compile(r"^(?P<arm>[a-z]+)-(?P<field>\w+_L1)-s(?P<seed>\d)_t(?P<t>\d+)_(?P=field)\.json$")


def results():
    """{(field, arm, seed, t): [system results]} from step 2's test files."""
    out = {}
    for p in sorted(STEP2.glob("*.json")):
        m = PAT.match(p.name)
        if m:
            out[(m["field"], m["arm"], int(m["seed"]), int(m["t"]))] = json.loads(p.read_text())
    return out


def jobs():
    R = results()
    J = []
    for field in FIELDS:
        recs = json.loads((SYS / f"test3_{field}.json").read_text())
        for rec in recs:
            sols = {}
            for (f, arm, s, t), res in R.items():
                if f != field:
                    continue
                y = next((x for x in res if x["id"] == rec["id"]), None)
                if y and y.get("status") == "done" and all(e.get("first_exact") is not None for e in y["equations"]):
                    sols[(f"{arm}-s{s}", t)] = [e["solution"]["keys"] if isinstance(e["solution"], dict) else e["solution"]
                                                for e in sorted(y["equations"], key=lambda e: int(e["eq"]))]
            J.append((rec, "step2", 1, int(rec["k"]), sols, {"reference": True}))
    return J


def run(J, workers, out):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    import rollout_check as RC
    OUT.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [j for j in J if j[0]["id"] not in done]
    print(f"{len(todo)} systems ({len(done)} done), {sum(len(j[4]) for j in todo)} (lineage, checkpoint) solutions", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex, open(out, "a") as fh:
        futs = {ex.submit(RC.check_job, j): j for j in todo}
        for n, f in enumerate(as_completed(futs)):
            for row in f.result():
                fh.write(json.dumps(row, default=float) + "\n")
            fh.flush()
            if n % 10 == 0:
                print(f"   {n + 1} of {len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    return time.time() - t0


def report(path):
    from collections import defaultdict
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    ref = {r["id"]: r for r in rows if r.get("tag") == "reference"}
    unj = {i for i, r in ref.items() if r.get("unjudgeable")}
    passes = {(r["id"], r["tag"], r["round"]): bool(r.get("passes")) for r in rows if r.get("tag") not in (None, "reference")}
    R = results()
    print(f"test systems judged {len(ref)}; unjudgeable: " + ", ".join(
        f"{f} {sum(1 for i in unj if f in i)} of {sum(1 for i in ref if f in i)}" for f in FIELDS))
    print("| Field | Arm | Seed | Tasks | Solved on the recordings | Solved under option B | Equations solved (3-term / 4-term) |")
    print("|---|---|---|---|---|---|---|")
    for (field, arm, s, t), res in sorted(R.items()):
        recs = {r["id"]: r for r in json.loads((SYS / f"test3_{field}.json").read_text())}
        rec_ok = [y["id"] for y in res if y.get("status") == "done" and all(e.get("first_exact") is not None for e in y["equations"])]
        b = sum(1 for i in rec_ok if i not in unj and passes.get((i, f"{arm}-s{s}", t)))
        eq3 = eq4 = n3 = n4 = 0
        for y in res:
            st = recs[y["id"]]["structure"]
            for e in y["equations"]:
                n = len(st[int(e["eq"])]["keys"] if isinstance(st[int(e["eq"])], dict) else st[int(e["eq"])])
                ok = e.get("first_exact") is not None
                if n == 3:
                    n3 += 1; eq3 += ok
                else:
                    n4 += 1; eq4 += ok
        print(f"| {field} | {arm} | {s} | {t} | {len(rec_ok)} | {b} | {eq3}/{n3} / {eq4}/{n4} |")


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    J = jobs()
    if step == "check":
        pick = sorted(J, key=lambda j: -len(j[4]))[:6]
        t = run(pick, workers, OUT / "check.jsonl")
        print(f"cost check: {len(pick)} systems (the ones with the most solutions) in {t:.0f}s; full set {len(J)} systems, "
              f"{sum(len(j[4]) for j in J)} solutions")
    elif step == "run":
        t = run(J, workers, OUT / "rows.jsonl")
        print(f"done in {t:.0f}s")
        report(OUT / "rows.jsonl")
    elif step == "report":
        report(OUT / "rows.jsonl")


if __name__ == "__main__":
    main()
