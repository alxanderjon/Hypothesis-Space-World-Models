"""q43r status page and early warnings (owner, 3 Dec). Reads the run's files only; prints counts, never held-out details.

Writes docs/q43r_status.md (or the path given): the time, the current stage, progress per arm, clock hits per arm, disk
space, errors, the timeline, the longest single candidate evaluation, and five checks with expected value, raw counts
and OK or WARNING:
 (1) clock hits: none expected (equations stopped by the time limit, searches not finished, paused lineages);
 (2) first searches: each learner arm solves more training systems than fresh, in every seed;
 (3) hindsight dreams and training: about 300 usable per round at about 85 CPU-s each; WARNING below 150, above
     170 CPU-s each, or any training error;
 (4) round 1 test: WARNING if blend and network both solve fewer than half their held-out systems in every seed, or an
     arm's look-alikes exceed 38% of its held-out solutions exact on the recordings (the re-climb's highest rate);
 (5) timeline: WARNING if a stage runs more than 50% past its estimate.
Usage: q43r_status.py [output path]   (exit code 0; the WARNING lines are also printed, one per line, prefixed ALERT)"""

import glob
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")

G2H = Path("/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h")
DIR = G2H / "ladder" / "q43r"
RUNLOG = G2H / "ladder_q43r_run.log"
ARMS = ("blend", "net", "fresh", "hind", "match")
SEEDS = (1, 2, 3)
N_TEST = 30
TIMELINE = G2H / "q43r_timeline.json"     # stages: name, estimate_h, start (ISO), end (ISO or null); kept by the launcher


def utc(ts=None):
    return datetime.fromtimestamp(ts or time.time(), timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def equations_of(res):
    for y in res or []:
        for e in y.get("equations") or []:
            yield y, e


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / "docs" / "q43r_status.md"
    now = time.time()
    log = RUNLOG.read_text(errors="replace") if RUNLOG.exists() else ""
    alerts, errors = [], []

    # ---- errors in the logs
    for name in ("ladder_q43r_run.log", "ladder_q43r_launch.log", "q43r_rerun.log", "ladder_q43r_report.log"):
        p = G2H / name
        if p.exists():
            txt = p.read_text(errors="replace")
            n_tb = txt.count("Traceback")
            if n_tb:
                errors.append(f"{name}: {n_tb} Traceback(s)")
            for line in txt.splitlines():
                if "free disk" in line or ("stopping" in line.lower() and "q43r" in line):
                    errors.append(f"{name}: {line.strip()[:160]}")

    # ---- per lineage progress, clock hits, longest candidate
    rows, hits, longest, awaiting = [], {a: 0 for a in ARMS}, (0.0, None, None), 0
    not_done = {a: 0 for a in ARMS}
    for a in ARMS:
        for s in SEEDS:
            d = DIR / f"{a}-s{s}"
            prog = []
            for rnd in (1, 2, 3):
                w, t = load(d / f"r{rnd}_wake.json"), load(d / f"r{rnd}_test.json")
                ro, ra = load(d / f"r{rnd}_rollout.json"), load(d / f"r{rnd}_reanalyse.json")
                if w is None:
                    break
                part = f"r{rnd}: wake {sum(bool(y.get('solved')) for y in w)}/{len(w)}"
                if (d / f"learn{rnd}.pt").exists():
                    part += ", trained"
                if t is not None:
                    passed = {r["id"] for r in (ro or []) if r.get("passes")}
                    part += f", held-out {len(passed) if ro is not None else '?'}/{len(t)} (recordings {sum(bool(y.get('solved')) for y in t)})"
                if ra is not None:
                    part += ", Reanalyse done"
                prog.append(part)
                for res, what in ((w, "wake"), (t, "test"), (ra, "Reanalyse")):
                    if a in ("hind", "match") and rnd == 1 and what == "wake":
                        continue                                        # blend's copy: counted under blend
                    old_wake = rnd == 1 and what == "wake" and not (d / "r1_wake.clock_stopped.json").exists()
                    for y, e in equations_of(res):
                        if e.get("time_capped"):
                            if old_wake:
                                awaiting += 1                           # stopped before the relaunch; being rerun
                            else:
                                hits[a] += 1
                        c = e.get("longest_eval_cpu") or 0.0
                        if c > longest[0]:
                            longest = (c, f"{a}-s{s} r{rnd} {what}", e.get("longest_eval_keys"))
                    for y in res or []:
                        if y.get("status") not in (None, "done"):
                            not_done[a] += 1
            rec = load(DIR / f"{a}-s{s}.json")
            if rec is not None:
                prog.append("mastered in %s round(s)" % rec["rounds_to_mastery"] if rec.get("mastered") else "finished, not mastered")
            paused = [Path(p).name for p in glob.glob(str(d / "PAUSED_*.json"))]
            if paused:
                errors.append(f"{a}-s{s} paused: {paused}")
            rows.append((f"{a}-s{s}", "; ".join(prog) or "not started"))

    # reruns of the clock-stopped first-search equations
    rr = [json.loads(l) for l in (DIR / "rerun_capped.jsonl").read_text().splitlines()] if (DIR / "rerun_capped.jsonl").exists() else []
    rr_hits = sum(1 for r in rr if r["status"] != "done" or (r.get("equation") or {}).get("time_capped"))
    for r in rr:
        c = (r.get("equation") or {}).get("longest_eval_cpu") or 0.0
        if c > longest[0]:
            longest = (c, f"rerun {r['src']} eq {r['eq']}", (r.get("equation") or {}).get("longest_eval_keys"))
    rr_cpu = sorted(r["cpu_seconds"] for r in rr if r["status"] == "done")

    # ---- disks
    disks = []
    for label, path in (("/SSD (outputs)", DIR), ("/home (training files)", Path("/home/alex/ladder_tmp"))):
        free = shutil.disk_usage(path).free / 2 ** 30
        disks.append(f"{label}: {free:.0f} GB free")
        if free < 5:
            alerts.append(f"disk {label} at {free:.1f} GB free (guard stops at 2 GB)")

    # ---- checks
    checks = []
    total_hits = sum(hits.values()) + sum(not_done.values()) + rr_hits
    paused_n = sum(1 for e in errors if "paused" in e)
    c1 = "OK" if total_hits == 0 and paused_n == 0 else "WARNING"
    checks.append(("(1) Clock hits", "none",
                   f"equations stopped by the limit per arm {hits}; searches not finished {not_done}; reruns stopped or "
                   f"failed {rr_hits} of {len(rr)}; paused lineages {paused_n}" +
                   (f" (not counted: {awaiting} equations stopped before the relaunch, awaiting their rerun)" if awaiting else ""), c1))

    first = {}
    for a in ("blend", "net", "fresh"):
        for s in SEEDS:
            w = load(DIR / f"{a}-s{s}" / "r1_wake.json")
            first[(a, s)] = sum(bool(y.get("solved")) for y in w) if w else None
    if all(v is not None for v in first.values()):
        bad = [s for s in SEEDS for a in ("blend", "net") if first[(a, s)] <= first[("fresh", s)]]
        c2 = "OK" if not bad else "WARNING"
        checks.append(("(2) First searches: learners above fresh", "every learner arm above fresh in every seed",
                       "training systems solved of 50, seeds 1/2/3: " + "; ".join(
                           f"{a} {'/'.join(str(first[(a, s)]) for s in SEEDS)}" for a in ("blend", "net", "fresh")) +
                       ("" if (DIR / "blend-s1" / "r1_wake.clock_stopped.json").exists() else " (before the rerun of clock-stopped equations)"),
                       c2))
    else:
        checks.append(("(2) First searches: learners above fresh", "every learner arm above fresh in every seed", "not all first searches done", "pending"))

    hs = []
    for s in SEEDS:
        for rnd in (1, 2, 3):
            h = load(DIR / f"hind-s{s}" / f"r{rnd}_hindsight.json")
            if h is not None:
                hs.append((s, rnd, h.get("usable"), h.get("cpu_per_usable")))
    # real errors only: tracebacks and their exception lines, CUDA memory errors (not the hindsight summary line, whose
    # verdict counts name exception types, e.g. 'rejected: RuntimeError')
    train_err = len(re.findall(r"Traceback|CUDA out of memory|^\w*Error: ", log, flags=re.M))
    if hs or train_err:
        bad = [x for x in hs if (x[2] or 0) < 150 or (x[3] or 0) > 170] or train_err
        checks.append(("(3) Hindsight dreams and training", "about 300 usable per round, about 85 CPU-s each; no training error",
                       "; ".join(f"seed {s} round {r}: {u} usable, {c:.0f} CPU-s each" for s, r, u, c in hs) +
                       f"; training errors in the log: {train_err}", "WARNING" if bad else "OK"))
    else:
        checks.append(("(3) Hindsight dreams and training", "about 300 usable per round, about 85 CPU-s each; no training error",
                       "no hindsight round yet; training errors in the log: 0", "pending"))

    t1 = {}
    for a in ARMS:
        for s in SEEDS:
            t, ro = load(DIR / f"{a}-s{s}" / "r1_test.json"), load(DIR / f"{a}-s{s}" / "r1_rollout.json")
            if t is not None and ro is not None:
                passed = {r["id"] for r in ro if r.get("passes")}
                rec_ok = {y["id"] for y in t if y.get("solved")}
                t1[(a, s)] = (len(passed), len(rec_ok), len(rec_ok - passed), len(t))
    if t1:
        both_low = all(((DIR / f"blend-s{s}" / "r1_rollout.json").exists() and (DIR / f"net-s{s}" / "r1_rollout.json").exists()
                        and t1[("blend", s)][0] < N_TEST / 2 and t1[("net", s)][0] < N_TEST / 2) for s in SEEDS)
        rates = {}
        for a in ARMS:
            got = [t1[(a, s)] for s in SEEDS if (a, s) in t1]
            if got:
                rec_n, look = sum(g[1] for g in got), sum(g[2] for g in got)
                rates[a] = (look, rec_n)
        hi = [a for a, (l, n) in rates.items() if n and l / n > 0.38]
        checks.append(("(4) Round 1 test", "blend or network solves at least half in some seed; look-alikes at most 38% per arm",
                       "held-out solved under option B / exact on the recordings / look-alikes, of 30: " + "; ".join(
                           f"{a}-s{s} {v[0]}/{v[1]}/{v[2]}" for (a, s), v in sorted(t1.items())) + "; look-alike rate per arm: " +
                       ", ".join(f"{a} {l}/{n}" + (f" = {100 * l / n:.0f}%" if n else "") for a, (l, n) in rates.items()),
                       "WARNING" if both_low or hi else ("OK" if all((a, s_) in t1 for a in ("blend", "net") for s_ in SEEDS)
                                                          else "OK so far (learner arms not all tested yet)")))
    else:
        checks.append(("(4) Round 1 test", "blend or network solves at least half in some seed; look-alikes at most 38% per arm",
                       "no round-1 test finished yet", "pending"))

    tl = load(TIMELINE) or []
    names = [f"{a}-s{s}" for a in ARMS for s in SEEDS]

    def mt(p):
        return p.stat().st_mtime if p.exists() else None

    def when_all(fn):                       # the time at which every lineage reached a point (None until then)
        ts = [fn(n) for n in names]
        return None if any(t is None for t in ts) else max(ts)

    rec_t = lambda n: mt(DIR / f"{n}.json")
    learn_end = when_all(lambda n: mt(DIR / n / "learn1.pt"))
    test_end = when_all(lambda n: mt(DIR / n / "r1_rollout.json"))
    rean_end = when_all(lambda n: mt(DIR / n / "r1_reanalyse.json") or mt(DIR / n / "r2_wake.json") or rec_t(n))
    all_end = when_all(rec_t)
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds") if t else None
    derived = {"Round 1 learning": (None, learn_end), "Round 1 held-out tests": (learn_end, test_end),
               "Round 1 Reanalyse": (test_end, rean_end), "Rounds 2-3": (rean_end, all_end)}
    late, tl_rows = [], []
    for st in tl:
        if st["name"] in derived:
            s0, s1 = derived[st["name"]]
            st = dict(st, start=st.get("start") or iso(s0), end=iso(s1) if s1 else None)
        start = datetime.fromisoformat(st["start"]).timestamp() if st.get("start") else None
        end = datetime.fromisoformat(st["end"]).timestamp() if st.get("end") else None
        el = ((end or now) - start) / 3600 if start else None
        status = "done" if end else ("running" if start else "not started")
        if el is not None and el > 1.5 * st["estimate_h"]:
            late.append(f"{st['name']} ({el:.1f} h against {st['estimate_h']:g} h)")
        tl_rows.append((st["name"], st["estimate_h"], utc(start) if start else "-", f"{el:.1f} h" if el is not None else "-", status))
    checks.append(("(5) Timeline", "no stage more than 50% past its estimate",
                   "stages past 1.5x their estimate: " + (", ".join(late) if late else "none"), "WARNING" if late else "OK"))

    current = next((r[0] for r in tl_rows if r[4] == "running"), "none running")
    for name, exp, act, ok in checks:
        if ok == "WARNING":
            if name.startswith("(5)"):      # one alert per late stage, not one per elapsed-time update
                alerts.append(f"{name}: past 1.5x their estimate: {', '.join(l.split(' (')[0] for l in late)}")
            else:
                alerts.append(f"{name}: {act}")
    for e in errors:
        alerts.append(f"error: {e}")

    L = [f"# q43r status", "", f"**Time:** {utc(now)}  ", f"**Current stage:** {current}  ",
         f"**Disks:** {'; '.join(disks)}  ",
         f"**Errors:** {'; '.join(errors) if errors else 'none'}  ",
         f"**Longest single candidate evaluation seen:** {longest[0]:.0f} CPU-s ({longest[1] or '-'}"
         f"{'; ' + str(len(longest[2])) + ' terms' if longest[2] else ''})  ",
         f"**Reruns of clock-stopped first-search equations:** {len(rr)} done" +
         (f"; CPU-s per equation median {rr_cpu[len(rr_cpu) // 2]:.0f}, max {rr_cpu[-1]:.0f}" if rr_cpu else ""), "",
         "## Checks", "", "| Check | Expected | Actual (raw counts) | Status |", "|---|---|---|---|"]
    L += [f"| {n} | {e} | {a} | {o} |" for n, e, a, o in checks]
    L += ["", "## Clock hits per arm", "",
          "Equations stopped by the time limit (all searches since the relaunch; hindsight and matched round-1 copies counted under blend): " +
          ", ".join(f"{a} {hits[a]}" for a in ARMS), "", "## Progress per lineage", "", "| Lineage | Progress |", "|---|---|"]
    L += [f"| {n} | {p} |" for n, p in rows]
    L += ["", "## Timeline", "", "| Stage | Estimate (h) | Started | Elapsed | Status |", "|---|---|---|---|---|"]
    L += [f"| {n} | {e} | {s} | {el} | {st} |" for n, e, s, el, st in tl_rows]
    out_path.write_text("\n".join(L) + "\n")
    for a in alerts:
        print("ALERT", a)


if __name__ == "__main__":
    main()
