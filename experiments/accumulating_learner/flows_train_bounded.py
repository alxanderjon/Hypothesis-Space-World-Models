"""Report only (owner, 22 Dec 2026: "how many of the unused flows training systems blow up from some starting states";
changes nothing). The flows training systems were drawn before the 23 November rule, without a boundedness check.
Each is checked the way new held-out sets are vetted: the true structure's reference check (rollout_check.check_job,
reference only) integrates the true system from the 20 test starting states it would be judged from (10 inside the
recorded range, 10 at 1.5-2x its half-width outside, signs kept for variables that never change sign) over 10 time
constants. "Blows up from some starts" = not bounded from all 20. Unjudgeable references are counted apart.
Used = a training system some lineage has searched: each seed's first 40 in its own order (the exam's 30 and the
continued exam's round 3); the 4 arms of a seed share the order. Unused = the rest. Prints counts only.
Usage: flows_train_bounded.py [workers, default 8]"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import exam_continue as XC
    LD, field = XC.LD, "flows_L1"
    allt = LD.C.records("train", field)
    extra = XC.CONT / "train_extra" / f"{field}.json"
    n_extra = len(json.loads(extra.read_text())) if extra.exists() else 0
    used_by = {s: {r["id"] for r in random.Random(f"step2-{field}-s{s}").sample(allt, len(allt))[:40]} for s in XC.XM.SEEDS}
    used = set().union(*used_by.values())
    k_of = lambda r: int(r["k"]) if r.get("k") is not None else int(r["id"].rsplit("-", 1)[1])
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(XC.confirm_judge_job, [(r, f"exam-{field}", 1, k_of(r), {}, {"reference": True}) for r in allt]))
    st = {}
    for r, rs in zip(allt, rows):
        ref = [x for x in rs if x.get("tag") == "reference"]
        if not ref or not ref[0].get("recovered", True):
            st[r["id"]] = "not recovered"
        else:
            st[r["id"]] = ("bounded" if ref[0].get("system_bounded") else "blows up from some starts") + \
                          (", unjudgeable" if ref[0].get("unjudgeable") else "")

    def count(ids):
        ids = list(ids)
        blow = sum("blows up" in st[i] for i in ids)
        unj = sum("unjudgeable" in st[i] for i in ids)
        bnd_ok = sum(st[i] == "bounded" for i in ids)
        return f"{len(ids)} systems: {blow} blow up from some starts, {len(ids) - blow - sum(st[i] == 'not recovered' for i in ids)} " \
               f"bounded from all 20 ({bnd_ok} of them judgeable); {unj} unjudgeable in all; " \
               f"{sum(st[i] == 'not recovered' for i in ids)} not recovered"
    ids = [r["id"] for r in allt]
    print(f"== Flows training systems (drawn before 23 November), checked as new held-out sets are vetted")
    print(f"unused by every seed: {count(i for i in ids if i not in used)}")
    for s, u in used_by.items():
        print(f"seed {s}: still to come (positions 41-100 of its order): {count(i for i in ids if i not in u)}")
    print(f"used so far by some seed: {count(i for i in ids if i in used)}")
    print(f"all {len(ids)}: {count(ids)}; drawn later for the continued exam: {n_extra}")
    out = XC.CONT / "flows_train_bounded.json"
    out.write_text(json.dumps({"status": st, "used_by_seed": {s: sorted(u) for s, u in used_by.items()}}))
    print(f"(per-system status saved in {out.name})")



if __name__ == "__main__":
    main()
