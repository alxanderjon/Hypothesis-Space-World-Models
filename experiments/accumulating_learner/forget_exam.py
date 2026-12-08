"""The forgetting test after the final exam (approved design, 6 December: "Afterwards: the 28-system forgetting test on
all 24 final checkpoints"). The same fixed 28-system set as forget_probe (2 judgeable held-out systems per re-climb
level), searched at 3,000 tries (thorough cap 600) by each exam lineage's final checkpoint (blend and the made-up
control as confidence blends with their libraries; the network alone and the fresh network as networks alone), with
the lineage's seed; every found solution judged under option B (rollout_check.check_job). Outputs in g2h/forget_exam/.

Report: per checkpoint, systems solved of 28 and median tries per solve, misses by class; forgetting for the blend and
the network alone, against the checkpoint each started the exam from (its final q43r checkpoint, forget_q43r) and
against the system's own level (the re-climb forgetting test): a system solved there that the exam's checkpoint fails,
or needs clearly more tries for (more than twice and at least 20 more). The fresh network and the made-up control have
no such history (reference only). Usage: forget_exam.py <workers> <run|judge|report>"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import forget_after as FA                                        # noqa: E402

FP, LD = FA.FP, FA.LD
EXAM = LD.G2H / "exam"
FIELDS, ARMS = ("reactions_L1", "flows_L1"), ("blend", "net", "ctrl", "fresh")


def setup():
    src = FP.DIR / "probe_set.json"
    base = src.parent
    FP.DIR = LD.G2H / "forget_exam"
    FP.DIR.mkdir(parents=True, exist_ok=True)
    if not (FP.DIR / "probe_set.json").exists():
        (FP.DIR / "probe_set.json").write_text(src.read_text())
    return base


def checkpoints():
    out = []
    for f in FIELDS:
        for arm in ARMS:
            for s in LD.SEEDS:
                st = json.loads((EXAM / f / f"{arm}-s{s}.state.json").read_text())
                if st["net"] is None:
                    spec = ("grammar", {d: str(LD.OUT / "size" / f"size_d{d}.npy") for d in (2, 4)})
                elif arm in ("blend", "ctrl"):
                    spec = ("confidence", st["net"], {int(k): v for k, v in st["tables"].items()})
                else:
                    spec = ("net", st["net"])
                out.append({"tag": f"exam-{f}/{arm}-s{s}", "rung": "exam", "arm": arm, "seed": s, "field": f, "spec": spec})
    return out


def step_report(base):
    import numpy as np
    from collections import Counter
    res = FA.results(FP.DIR)
    own_hist = FA.results(base)                                   # the re-climb checkpoints (each system's own level)
    q43r = FA.results(LD.G2H / "forget_q43r") if (LD.G2H / "forget_q43r" / "judged.json").exists() else {}
    ps = {p["id"]: p for p in FP.probe_set()}
    recs = FP.records()
    lines = ["# Forgetting test after the final exam: the 28-system set on the 24 final checkpoints", "",
             f"| Checkpoint | Solved (of {len(ps)}) | Median tries per solve | Misses by class |", "|---|---|---|---|"]
    for ck in checkpoints():
        sol = [res[(ck["tag"], i)] for i in ps if (ck["tag"], i) in res]
        tri = [t for ok, t, _ in sol if ok and t is not None]
        mc = Counter()
        for ok, _, r in sol:
            if not ok:
                m = LD.classify_misses([r], {r["id"]: recs[r["id"]]}, set())
                mc[m[0]["class"].split(":")[0] if m else "?"] += 1
        lines.append(f"| {ck['tag']} | {sum(ok for ok, _, _ in sol)} | {np.median(tri) if tri else float('nan'):.0f} | {dict(mc)} |")
    lvl = {r: i for i, r in enumerate(FP.RUNGS)}
    for name, hist, key in (("its final q43r checkpoint", q43r, lambda ck, p: (f"q43r/{ck['arm']}-s{ck['seed']}",)),
                            ("the system's own level", own_hist, lambda ck, p: (f"{p['rung']}/{ck['arm']}-s{ck['seed']}",))):
        events = []
        for ck in checkpoints():
            if ck["arm"] not in ("blend", "net"):
                continue
            for sid, p in ps.items():
                if name == "the system's own level" and p["rung"] not in lvl:
                    continue
                k = key(ck, p) + (sid,)
                if k not in hist or not hist[k][0]:
                    continue
                t0_ = hist[k][1]
                ok, t, _ = res.get((ck["tag"], sid), (False, None, None))
                if not ok:
                    events.append((ck["tag"], sid, "lost"))
                elif t is not None and t0_ is not None and t > 2 * t0_ and t >= t0_ + 20:
                    events.append((ck["tag"], sid, f"tries {t0_:.0f} -> {t:.0f}"))
        lines += ["", f"Forgetting against {name} (blend and network alone; solved there, now lost or clearly more tries): "
                      f"{len(events)}"]
        lines += [f"- {tag}: {sid}: {what}" for tag, sid, what in events]
    (FP.DIR / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    workers, step = int(sys.argv[1]), sys.argv[2]
    base = setup()
    if step == "run":
        t = FP.run_searches(checkpoints(), FP.DIR / "searches.jsonl", "a", workers)
        print(f"searches done in {t:.0f}s", flush=True)
    elif step == "judge":
        t = FP.judge(FP.DIR / "searches.jsonl", FP.DIR / "judged.json", workers)
        print(f"judged in {t:.0f}s", flush=True)
    elif step == "report":
        step_report(base)


if __name__ == "__main__":
    main()
