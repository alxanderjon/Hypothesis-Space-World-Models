"""Quick check of the search retry before the exam (owner, 8 December: approved as a standing part of the search; the
standing rule: a minutes-scale check of cost and benefit before a long run). No held-out system is touched.

8 q43r training systems (seed 1, the first 8 of its training set; 4 variables, 3 terms per equation), searched with the
final q43r confidence blend of seed 1 at 300 tries per equation (thorough cap 60), once with the search retry off
(SEARCH_ORDER_RETRIES=0) and once on (2, the standing setting). Measured: CPU per try, how many structures were
refitted in another term order and how many of those came within the rescue threshold, the retries' share of the CPU,
and equations solved (on the recordings: a proxy). Usage: search_retry_check.py <workers>"""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

OUT = LD.G2H / "exam" / "search_retry_check.jsonl"


def job(args):
    rec, spec = args
    c0 = time.process_time()
    y = LD.search_job((rec, spec, 1, 300, 60))
    y["cpu"] = time.process_time() - c0
    y["retries_setting"] = int(os.environ["SEARCH_ORDER_RETRIES"])
    return y


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import numpy as np
    workers = int(sys.argv[1])
    st = json.loads((LD.OUT / "q43r" / "blend-s1.state.json").read_text())
    spec = ("confidence", st["net"], {int(k): v for k, v in st["tables"].items()})
    recs = json.loads((LD.OUT / "gen" / "q43r-s1.json").read_text())["train"][:8]
    res = []
    for n in (0, 2):
        os.environ["SEARCH_ORDER_RETRIES"] = str(n)              # read by search_g1 when a worker imports it
        t0 = time.time()
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            part = list(ex.map(job, [(r, spec) for r in recs]))
        res += part
        print(f"retries {n}: {len(part)} systems in {time.time() - t0:.0f}s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, default=float) for r in res) + "\n")
    for n in (0, 2):
        R = [r for r in res if r["retries_setting"] == n and r["status"] == "done"]
        eqs = [e for r in R for e in r["equations"]]
        tries = sum(e["structures"] for e in eqs)
        cpu = sum(e["cpu_seconds"] for e in eqs)
        ret = sum(e.get("order_retries") or 0 for e in eqs)
        won = sum(e.get("order_retry_won") or 0 for e in eqs)
        rsec = sum(e.get("order_retry_seconds") or 0 for e in eqs)
        print(f"retries {n}: {len(R)} systems done of {sum(1 for r in res if r['retries_setting'] == n)}; {tries} tries; CPU per try "
              f"{cpu / max(tries, 1):.3f} s; structures refitted in another order: {ret} refits ({ret / max(tries, 1):.2f} per try), "
              f"{won} came within the rescue threshold; the refits' share of the search's time {100 * rsec / max(cpu, 1e-9):.1f}%; "
              f"equations solved {sum(e['first_exact'] is not None for e in eqs)} of {len(eqs)}; systems solved {sum(r['solved'] for r in R)}")
    a = {(r["id"], e["eq"]): e for r in res if r["retries_setting"] == 0 and r["status"] == "done" for e in r["equations"]}
    b = {(r["id"], e["eq"]): e for r in res if r["retries_setting"] == 2 and r["status"] == "done" for e in r["equations"]}
    only_b = sum(1 for k in a if k in b and b[k]["first_exact"] is not None and a[k]["first_exact"] is None)
    only_a = sum(1 for k in a if k in b and a[k]["first_exact"] is not None and b[k]["first_exact"] is None)
    print(f"equations solved only with the retry: {only_b}; only without it: {only_a}")


if __name__ == "__main__":
    main()
