"""The forgetting test after a level (owner, 1 Dec: after every level from q43r on, on the final networks of every arm,
fresh included for reference). The same fixed 28-system set as forget_probe (2 judgeable held-out systems per re-climb
level), searched at 3,000 tries (thorough cap 600) by each arm's final checkpoint of the level, every seed, with the
lineage's seed; every found solution judged under option B (rollout_check.check_job, the reference built once per
system). Outputs in g2h/forget_<rung>/.

Report: per checkpoint, systems solved and median tries per solve, misses by class; hindsight's primary (b) (owner,
1 Dec): hindsight solves at least as many of the 28 as matched in every seed; forgetting against each lineage's history
(the re-climb forgetting test's checkpoints; hindsight and matched inherit blend's history, as they start from blend's
q41r state): a system solved at its own level that this level's checkpoint fails, or needs clearly more tries for (more
than twice and at least 20 more). Usage: forget_after.py <workers> <rung> <run|judge|report>"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import forget_probe as FP                                        # noqa: E402

LD = FP.LD


def setup(rung):
    """Point forget_probe at this level's folder (the fixed set copied from the re-climb test)."""
    src = FP.DIR / "probe_set.json"
    FP.DIR = LD.OUT.parent / f"forget_{rung}"
    FP.DIR.mkdir(parents=True, exist_ok=True)
    if not (FP.DIR / "probe_set.json").exists():
        (FP.DIR / "probe_set.json").write_text(src.read_text())
    return src.parent


def checkpoints(rung):
    out = []
    for arm in LD.arms_of(rung):
        for s in LD.SEEDS:
            st = json.loads((LD.OUT / rung / f"{arm}-s{s}.state.json").read_text())
            spec = ("confidence", st["net"], st["tables"]) if arm in LD.BLEND_LIKE else ("net", st["net"])
            out.append({"tag": f"{rung}/{arm}-s{s}", "rung": rung, "arm": arm, "seed": s, "spec": spec})
    return out


def results(d):
    import numpy as np
    rows = [json.loads(l) for l in (d / "searches.jsonl").read_text().splitlines()]
    jd = {(x["id"], x["key"].split("|")[0]): x["passes"] for x in json.loads((d / "judged.json").read_text())}
    res = {}
    for r in rows:
        ok = jd.get((r["id"], r["ckpt"]), False)
        tries = [e["first_exact"] for e in r["equations"]] if ok and r["status"] == "done" else None
        res[(r["ckpt"], r["id"])] = (ok, float(np.median(tries)) if tries else None, r)
    return res


def step_report(rung, base):
    import numpy as np
    from collections import Counter
    res = results(FP.DIR)
    hist = results(base)                                          # the re-climb checkpoints (blend, net)
    ps = {p["id"]: p for p in FP.probe_set()}
    recs = FP.records()
    capped = sum(1 for x in json.loads((FP.DIR / "judged.json").read_text()) if x.get("timed_out"))
    lines = [f"# Forgetting test after {rung}: the 28-system set on every arm's final checkpoint", "",
             f"Judged rows that hit the 1-hour cap (counted as failed; re-judge them if any): {capped}", "",
             f"| Checkpoint | Solved (of {len(ps)}) | Median tries per solve | Misses: (a) never tried / not in vocabulary, "
             f"(b) fit failed, (c) look-alike |", "|---|---|---|---|"]
    solved = {}
    for ck in checkpoints(rung):
        sol = [res[(ck["tag"], i)] for i in ps if (ck["tag"], i) in res]
        tri = [t for ok, t, _ in sol if ok and t is not None]
        mc = Counter()
        for ok, _, r in sol:
            if not ok:
                m = LD.classify_misses([r], {r["id"]: recs[r["id"]]}, set())
                mc[m[0]["class"].split(":")[0] if m else "?"] += 1
        solved[(ck["arm"], ck["seed"])] = sum(ok for ok, _, _ in sol)
        lines.append(f"| {ck['tag']} | {solved[(ck['arm'], ck['seed'])]} | "
                     f"{np.median(tri) if tri else float('nan'):.0f} | {dict(mc)} |")
    if "hind" in LD.arms_of(rung):
        per = {s: (solved.get(("hind", s)), solved.get(("match", s))) for s in LD.SEEDS}
        ok_b = all(h is not None and m is not None and h >= m for h, m in per.values())
        mirror = all(h is not None and m is not None and m >= h for h, m in per.values())
        lines += ["", f"Hindsight primary (b), hindsight solves at least as many as matched in every seed: "
                      f"{'HOLDS' if ok_b else 'does not hold'} (hindsight, matched per seed: {per}); "
                      f"the mirror (matched at least as many in every seed): {'holds' if mirror else 'does not hold'}"]
    events = []
    lvl = {r: i for i, r in enumerate(FP.RUNGS)}
    for ck in checkpoints(rung):
        src = "blend" if ck["arm"] in ("hind", "match") else ck["arm"]
        if src == "fresh":
            continue                                              # no history: reference only
        for sid, p in ps.items():
            own = (f"{p['rung']}/{src}-s{ck['seed']}", sid)
            if own not in hist or not hist[own][0] or p["rung"] not in lvl:
                continue
            t0_ = hist[own][1]
            ok, t, _ = res.get((ck["tag"], sid), (False, None, None))
            if not ok:
                events.append((ck["tag"], sid, p["rung"], "lost"))
            elif t is not None and t0_ is not None and t > 2 * t0_ and t >= t0_ + 20:
                events.append((ck["tag"], sid, p["rung"], f"tries {t0_:.0f} -> {t:.0f}"))
    lines += ["", f"Forgetting events at {rung} (solved at the system's own level by the lineage, now lost or clearly more "
                  f"tries; hindsight and matched against blend's history): {len(events)}"]
    lines += [f"- {tag}: {sid} (level {own}): {what}" for tag, sid, own, what in events]
    (FP.DIR / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    workers, rung, step = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    base = setup(rung)
    if step == "run":
        t = FP.run_searches(checkpoints(rung), FP.DIR / "searches.jsonl", "a", workers)
        print(f"searches done in {t:.0f}s", flush=True)
    elif step == "judge":
        t = FP.judge(FP.DIR / "searches.jsonl", FP.DIR / "judged.json", workers)
        print(f"judged in {t:.0f}s", flush=True)
    elif step == "report":
        step_report(rung, base)
    else:
        raise SystemExit(f"unknown step {step}")


if __name__ == "__main__":
    main()
