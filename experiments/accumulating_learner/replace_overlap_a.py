"""Reaction networks' confirmation set A, corrected before its first use (22 Dec 2026). The 19 Dec quick check drew its
2-system set A with the same generator seeds as the real set A ("confirm3A", k = 0, 1, ...), and the real draw's
freshness check did not read the quick check's folder, so the real set A holds those 2 systems. No lineage of the
continued exam has seen set A; the quick check's throwaway lineage (the smoke exam's network, 50 tries) searched them.
They are replaced by the next draws in line (k = 40, 41, ...), each accepted, fresh against every saved set (now including
the quick checks') and vetted as before (the true system bounded from all 20 test starts, the reference judgeable):
exactly the set the draw would have kept had it read the quick folder. The old file is kept in
g2h/exam_cont/confirm_replaced/. Prints counts only. Usage: replace_overlap_a.py [workers, default 8]"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import exam_continue as XC
    import g2h_draw as GD
    LD = XC.LD
    field, name = "reactions_L1", "A"
    p = XC.CONT / "confirm" / f"{field}-{name}.json"
    cur = json.loads(p.read_text())
    quick = {LD.data_key(r["bursts"]) for q in LD.G2H.glob("exam_cont_quick*/confirm/*.json") for r in json.loads(q.read_text())}
    drop = [r for r in cur if LD.data_key(r["bursts"]) in quick]
    keep = [r for r in cur if LD.data_key(r["bursts"]) not in quick]
    print(f"set {field}-{name}: {len(cur)} systems, {len(drop)} also in a quick check's set (draws {sorted(int(r['k']) for r in drop)})")
    if not drop:
        return
    old = XC.saved_keys()
    k = max(int(r["k"]) for r in cur) + 1
    added, stats = [], {"drawn": 0, "none accepted": 0, "clash": 0, "unbounded or unjudgeable": 0}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8, mp_context=get_context("spawn")) as pool:
        while len(keep) + len(added) < len(cur):
            need = len(cur) - len(keep) - len(added)
            ks = list(range(k, k + need))
            k = ks[-1] + 1
            recs = list(pool.map(GD.job, [(f"confirm3{name}", field, j) for j in ks]))
            cand = []
            for r in recs:
                stats["drawn"] += 1
                if r.get("status") != "accepted":
                    stats["none accepted"] += 1
                    continue
                key = LD.data_key(r["bursts"])
                if key in old:
                    stats["clash"] += 1
                    continue
                old.add(key)
                cand.append(r)
            rows = list(pool.map(XC.confirm_judge_job, [(r, f"exam-{field}", 1, int(r["k"]), {}, {"reference": True}) for r in cand]))
            for r, rs in zip(cand, rows):
                ref = [x for x in rs if x.get("tag") == "reference"]
                if not ref or ref[0].get("unjudgeable") or not ref[0].get("system_bounded"):
                    stats["unbounded or unjudgeable"] += 1
                    continue
                if len(keep) + len(added) < len(cur):
                    added.append(r)
    new = sorted(keep + added, key=lambda r: int(r["k"]))
    assert len(new) == len(cur) and len({r["id"] for r in new}) == len(new)
    bak = XC.CONT / "confirm_replaced" / p.name
    bak.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(p, bak)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(new))
    tmp.replace(p)
    print(f"replaced by draws {sorted(int(r['k']) for r in added)}; {stats}; set {field}-{name} now {len(new)} systems "
          f"(draws {min(int(r['k']) for r in new)}-{max(int(r['k']) for r in new)}); old file in {bak.parent.name}/")


if __name__ == "__main__":
    main()
