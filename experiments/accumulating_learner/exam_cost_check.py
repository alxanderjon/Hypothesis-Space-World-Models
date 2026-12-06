"""Cost check for the final exam (owner, 6 Dec: propose design, pass rule and cost). No held-out system is touched.

4 training systems per field (reaction networks, flows; the first 4 of each field's training set), searched with the
priors the exam would start from: the final q43r blend (seed 1, confidence blend with its library), the final q43r
network alone (seed 1) and a fresh network (the size grammar), at 300 tries per equation (thorough cap 60) to measure CPU
per try on these 4-variable systems with 3- and 4-term equations, and equations solved. The time limit is the CPU
safety net (G2H_TIME_CAP). Usage: exam_cost_check.py <workers>"""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

SYS = Path("/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g1/systems")
OUT = LD.G2H / "exam" / "cost_check.jsonl"


def spec(arm):
    if arm == "fresh":
        return ("grammar", {d: str(LD.OUT / "size" / f"size_d{d}.npy") for d in (2, 4)})
    st = json.loads((LD.OUT / "q43r" / f"{arm}-s1.state.json").read_text())
    return ("confidence", st["net"], st["tables"]) if arm == "blend" else ("net", st["net"])


def job(args):
    rec, sp_, arm, field = args
    c0 = time.process_time()
    y = LD.search_job((rec, sp_, 1, 300, 60))
    y.update({"arm": arm, "field": field, "cpu": time.process_time() - c0,
              "n_terms": [len(e["keys"] if isinstance(e, dict) else e) for e in rec["structure"]]})
    return y


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import numpy as np
    workers = int(sys.argv[1])
    jobs = []
    for field in ("reactions_L1", "flows_L1"):
        recs = json.loads((SYS / f"train_{field}.json").read_text())[:4]
        for arm in ("blend", "net", "fresh"):
            jobs += [(r, spec(arm), arm, field) for r in recs]
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(job, jobs))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, default=float) for r in res) + "\n")
    print(f"{len(res)} searches in {time.time() - t0:.0f}s on {workers} workers")
    for arm in ("blend", "net", "fresh"):
        for field in ("reactions_L1", "flows_L1"):
            R = [r for r in res if r["arm"] == arm and r["field"] == field]
            eqs = [(e, n) for r in R if r["status"] == "done" for e, n in zip(r["equations"], r["n_terms"])]
            per_try = [r["cpu"] / max(1, sum(e["structures"] for e in r["equations"])) for r in R if r["status"] == "done"]
            sol3 = sum(1 for e, n in eqs if n == 3 and e["first_exact"] is not None)
            sol4 = sum(1 for e, n in eqs if n == 4 and e["first_exact"] is not None)
            print(f"{arm:6s} {field:13s}: CPU per system median {np.median([r['cpu'] for r in R]):.0f} s; CPU per try median "
                  f"{np.median(per_try):.2f} s; equations solved within 300: 3-term {sol3}/{sum(1 for _, n in eqs if n == 3)}, "
                  f"4-term {sol4}/{sum(1 for _, n in eqs if n == 4)}; systems solved {sum(r['solved'] for r in R)}/{len(R)}")


if __name__ == "__main__":
    main()
