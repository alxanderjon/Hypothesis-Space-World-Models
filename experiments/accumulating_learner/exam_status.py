"""The final exam's status page and early warnings (the owner's check-ins while a test runs: 3-hourly status pages and
a warning watcher, restarted for the exam). Reads the run's files only; prints counts, never held-out details.

Writes docs/exam_status.md (or the path given): the time, each lineage's stage, the made-up control's history, held-out
results so far, practice problems and trainings, GPU waits, disk space, errors, and these checks (OK or WARNING):
 (1) clock hits: none expected (equations stopped by the time limit, searches not finished, paused lineages);
 (2) first searches (round 1, before any training on the field): WARNING if a learner arm (blend, network alone)
     solves fewer training systems than the fresh network in every seed of a field (a broken prior);
 (3) practice problems and training: about 1,000 own practice problems per round; WARNING below 500 with examples, any
     training error, or a training waiting more than 6 hours for a GPU (free, or shared under the owner's standing rule);
 (4) tests: WARNING if a test search did not finish, or an arm's look-alikes exceed 38% of its held-out solutions exact
     on the recordings (the re-climb's highest rate);
 (5) errors: WARNING on any traceback or lineage error in the logs.
Usage: exam_status.py [output path]   (the WARNING lines are also printed, one per line, prefixed ALERT)"""

import json
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

G2H = Path("/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h")
EXAM = G2H / "exam"
FIELDS = ("reactions_L1", "flows_L1")
ARMS = ("blend", "net", "ctrl", "fresh")
NAMES = {"blend": "confidence blend", "net": "network alone", "ctrl": "made-up control", "fresh": "fresh network"}
SEEDS = (1, 2, 3)


def utc(ts=None):
    return datetime.fromtimestamp(ts or time.time(), timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def stage(d):
    """The lineage's current step from its files."""
    for rnd in (2, 1):
        if (d / f"r{rnd}_rollout.json").exists() or (d / f"r{rnd}_misses.json").exists():
            return "done" if rnd == 2 else "round 2: tasks 11-30 being searched" if not (d / "r2_wake.json").exists() else "?"
        if (d / f"r{rnd}_test.json").exists():
            return f"round {rnd}: judging the test"
        if (d / f"r{rnd}_reanalyse.json").exists():
            return f"round {rnd}: test search (40 systems)"
        if (d / f"learn{rnd}.pt").exists():
            return f"round {rnd}: Reanalyse"
        if (d / f"r{rnd}_wake.json").exists():
            if rnd == 2 and (d / "r2_reanalyse.json").exists():
                continue
            return f"round {rnd}: practice problems and training"
    return "round 1: tasks 1-10 being searched"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/alex/Hypothesis-Space-World-Models/docs/exam_status.md")
    alerts, lines = [], [f"# The final exam: status at {utc()}", ""]
    log = (EXAM / "progress.log").read_text() if (EXAM / "progress.log").exists() else ""
    runlog = (EXAM / "run.log").read_text() if (EXAM / "run.log").exists() else ""
    clog = (EXAM / "ctrl_base" / "progress.log").read_text() if (EXAM / "ctrl_base" / "progress.log").exists() else ""
    blog = (EXAM / "ctrl_build.log").read_text() if (EXAM / "ctrl_build.log").exists() else ""
    m = re.search(r"^\[([^\]]+)\] the final exam", log, re.M)
    lines.append(f"Started {m.group(1) if m else '?'} UTC. Each lineage: 10 training tasks, learning, Reanalyse, test on 40; "
                 f"then 20 more tasks, the same, test again. Held-out results are counts under the definition of solved.")
    lines += ["", "## Lineages", "", "| Field | Arm | Seed | Step | Training solved (r1 / r2) | Held-out solved at 10 / 30 tasks |",
              "|---|---|---|---|---|---|"]
    clock_hits, paused, not_done, first = 0, [], 0, {}
    look, exact_rec = Counter(), Counter()
    for f in FIELDS:
        for a in ARMS:
            for s in SEEDS:
                d = EXAM / f / f"{a}-s{s}"
                if not d.exists():
                    continue
                tr, ho = [], []
                for rnd in (1, 2):
                    w = jload(d / f"r{rnd}_wake.json")
                    tr.append(f"{sum(y['solved'] for y in w)} of {len(w)}" if w else "-")
                    if rnd == 1 and w:
                        first[(f, a, s)] = sum(y["solved"] for y in w)
                    rows = jload(d / f"r{rnd}_rollout.json")
                    t = jload(d / f"r{rnd}_test.json")
                    ho.append(str(len({r["id"] for r in rows if r.get("passes")})) if rows is not None and t else "-")
                    for res in (w or []) + (t or []):
                        not_done += res.get("status") != "done"
                        clock_hits += sum(bool(e.get("time_capped")) for e in res.get("equations", []))
                    if t:
                        mi = jload(d / f"r{rnd}_misses.json") or []
                        look[a] += sum(1 for x in mi if str(x.get("class", "")).startswith("c:"))
                        exact_rec[a] += sum(y["solved"] for y in t)
                paused += [p.name for p in d.glob("PAUSED_*.json") if not (d / p.name.replace("PAUSED_", "ACCEPTED_")).exists()]
                st_ = stage(d)
                if a == "ctrl" and not (EXAM / "ctrl_base" / f"ctrl-s{s}.state.json").exists():
                    st_ = "waiting for its made-up history"
                lines.append(f"| {f} | {NAMES[a]} | {s} | {st_} | {' / '.join(tr)} | {' / '.join(ho)} |")
    lines += ["", "## The made-up control's matched history", ""]
    phases = re.findall(r"ctrl: s(\d) (\S+) phase (\d+) of (\d+).*?updates on", clog)
    states = re.findall(r"ctrl: s(\d): state written", clog)
    lines.append(f"Training phases done: {len(phases)} of 61 (21, 21 and 19 for seeds 1-3); states written: {sorted(set(states)) or 'none'}. "
                 f"Last line: {clog.strip().splitlines()[-1][:200] if clog.strip() else '-'}")
    own = re.findall(r"exam-(\S+) (\S+) (learn\d): (\d+) piece-balanced own dreams .*?\((\d+) with examples; (\d+) examples\)", log)
    trained = re.findall(r"exam-\S+ (\S+) (learn\d): trained (\d+) steps on (\d+) examples", log)
    waits = re.findall(r"^\[([^\]]+)\] (?:ctrl: )?(.*): no GPU free and none with room to share; waiting", log + "\n" + clog, re.M)
    shares = re.findall(r"sharing GPU (\d+) with another user's job", log + "\n" + clog)
    lines += ["", "## Practice problems and trainings", "",
              f"Own practice-problem batches: {len(own)}; with examples per batch: {', '.join(x[4] for x in own) or '-'}. "
              f"Trainings done: {len(trained)} (exam) and {len(phases)} (control history); on a GPU shared with another "
              f"user's job (the owner's standing rule): {len(shares)}."]
    # lineage errors (one ERROR line each in progress.log); resolved once the lineage is resumed after it (exam_resume.py,
    # owner, 8 Dec); plus tracebacks of the control's history and of the resume process
    rlog = (EXAM / "resume.log").read_text() if (EXAM / "resume.log").exists() else ""
    lin_err = re.findall(r"^\[([^\]]+)\] exam (\S+) (\S+): ERROR", log, re.M)
    resumed = [(m.group(1), n) for m in re.finditer(r"^\[([^\]]+)\] exam_resume: resuming (.*?) in their own process", log, re.M)
               for n in m.group(2).split(", ")]
    open_err = [e for e in lin_err if not any(t_ > e[0] and n_ == f"{e[1]}/{e[2]}" for t_, n_ in resumed)]
    errs = len(open_err) + len(re.findall(r"Traceback|CUDA out of memory", clog + blog + rlog))
    if lin_err:
        lines.insert(4, f"Lineage errors: {len(lin_err)} ({len(lin_err) - len(open_err)} resolved by resuming the lineage, "
                        f"owner 8 Dec: practice on what it has solved).")
    du = {p: shutil.disk_usage(p).free / 2 ** 30 for p in ("/SSD", "/home/alex")}
    lines += ["", f"Disk free: /SSD {du['/SSD']:.1f} GB, home {du['/home/alex']:.1f} GB (guard: 2 GB).", "", "## Checks", ""]

    def check(n, ok, text):
        lines.append(f"- ({n}) {'OK' if ok else 'WARNING'}: {text}")
        if not ok:
            alerts.append(f"ALERT ({n}) {text}")
    check(1, clock_hits == 0 and not paused and not_done == 0,
          f"clock hits {clock_hits}; searches not finished {not_done}; paused lineages {len(paused)} (none expected)")
    bad = []
    for f in FIELDS:
        for a in ("blend", "net"):
            pairs = [(first.get((f, a, s)), first.get((f, "fresh", s))) for s in SEEDS]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            if len(pairs) == len(SEEDS) and all(x < y for x, y in pairs):
                bad.append(f"{NAMES[a]} in {f}")
    check(2, not bad, f"first searches: learner arms below the fresh network in every seed: {', '.join(bad) or 'none'}")
    resumed_names = {n_ for _, n_ in resumed}                    # owner, 8 Dec: a low yield there is accepted
    # a fresh network's practice is built from its few solved pieces: a low yield there is expected and used as it is
    # (owner, 8 Dec); a learner arm's or the made-up control's low yield would be a warning sign
    low = [x for x in own if int(x[4]) < 500 and f"{x[0]}/{x[1]}" not in resumed_names and not x[1].startswith("fresh")]
    long_wait = [w for w in waits if (time.time() - datetime.strptime(w[0], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()) > 6 * 3600]
    still_waiting = len(waits) > 0 and not trained and not phases
    check(3, not low and errs == 0 and not (long_wait and still_waiting),
          f"practice batches under 500 with examples: {len(low)}; errors in the logs: {errs}; GPU waits logged {len(waits)}"
          + (" (a training has waited over 6 hours for a GPU)" if long_wait and still_waiting else ""))
    share = {a: look[a] / exact_rec[a] for a in ARMS if exact_rec[a]}
    check(4, not_done == 0 and all(v <= 0.38 for v in share.values()),
          "look-alike share of held-out solutions exact on the recordings: "
          + (", ".join(f"{NAMES[a]} {100 * v:.0f}%" for a, v in share.items()) or "no test yet"))
    check(5, errs == 0, f"tracebacks or lineage errors in the logs: {errs}")
    check(6, du["/SSD"] >= 5, f"disk space for the runs: /SSD {du['/SSD']:.1f} GB free (all outputs and, since 9 Dec 11:09, "
          f"the training files; WARNING below 5 GB; the guard stops the runs below 2 GB). Home disk {du['/home/alex']:.1f} GB "
          f"free (for information: nothing of the runs writes there)")
    out.write_text("\n".join(lines) + "\n")
    for a_ in alerts:
        print(a_)


if __name__ == "__main__":
    main()
