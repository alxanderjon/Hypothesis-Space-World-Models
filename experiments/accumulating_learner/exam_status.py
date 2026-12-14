"""The final exam's status page and early warnings (the owner's check-ins while a test runs: 3-hourly status pages and
a warning watcher, restarted for the exam). Reads the run's files only; prints counts, never held-out details.

Writes docs/exam_status.md (or the path given): the time, each lineage's stage, the made-up control's history, held-out
results so far, practice problems and trainings, GPU waits, disk space, errors, and these checks (OK or WARNING):
 (1) clock hits: none expected (equations stopped by the time limit, searches not finished, paused lineages);
 (2) first searches (round 1, before any training on the field): WARNING if a learner arm (blend, network alone)
     solves fewer training systems than the fresh network in every seed of a field (a broken prior);
 (3) practice problems and training: about 1,000 own practice problems per round; WARNING below 500 with examples, any
     training error, or a training waiting more than 2 hours for a GPU (owner, 13 Dec; until then 6 hours);
 (4) tests: WARNING if a test search did not finish, or an arm's look-alikes exceed 38% of its held-out solutions exact
     on the recordings (the re-climb's highest rate);
 (5) errors: WARNING on any traceback or lineage error in the logs;
 (6) disk space: WARNING below 5 GB on /SSD (the guard stops the runs below 2 GB);
 (7) processes (added 12 Dec, after the out-of-memory kill at 03:25 UTC left no line in any log): WARNING if an
     unfinished lineage has no live process running it (exam.py, or exam_resume.py or exam_host.py with the lineage
     among its arguments), if the islands' choice of K is unfinished and islands.py is not running, or if the GPU
     holder (owner, 12 Dec) ended without letting its card go; also shows the held GPU and its log's counts;
 (8) memory (added 12 Dec): WARNING if the machine has less than 15 GB of memory available; lists the memory of each of
     my runs (a main process and its workers).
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


def my_runs():
    """My live runs, from /proc: {main pid: (script, arguments, process group)} for exam.py, exam_resume.py and
    islands.py, and the memory (GB) of every process group."""
    runs, mem = {}, Counter()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv = [a.decode(errors="replace") for a in (p / "cmdline").read_bytes().split(b"\0") if a]
            st = (p / "status").read_text()
            pgrp = int((p / "stat").read_text().rsplit(")", 1)[1].split()[2])
        except (OSError, IndexError, ValueError):
            continue
        if "\nUid:\t1007\t" not in st:
            continue
        m = re.search(r"^VmRSS:\s+(\d+) kB", st, re.M)
        mem[pgrp] += int(m.group(1)) / 2 ** 20 if m else 0
        if len(argv) >= 2 and Path(argv[1]).name in ("exam.py", "exam_resume.py", "islands.py", "exam_host.py", "gpu_hold.py",
                                                     "forget_exam.py"):
            runs[int(p.name)] = (Path(argv[1]).name, argv[2:], pgrp)
    return runs, mem


def mem_available():
    info = dict(re.findall(r"^(\w+):\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M))
    return {k: int(info.get(k, 0)) / 2 ** 20 for k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")}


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
    unfinished = []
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
                if st_ != "done":
                    unfinished.append(f"{f}/{a}-s{s}")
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
    lin_err = re.findall(r"^\[([^\]]+)\] exam (\S+) (\S+): ERROR([^\n]*)", log, re.M)
    resumed = [(m.group(1), n) for m in re.finditer(r"^\[([^\]]+)\] exam_resume: resuming (.*?) in their own process", log, re.M)
               for n in m.group(2).split(", ")]
    open_err = [e for e in lin_err if not any(t_ > e[0] and n_ == f"{e[1]}/{e[2]}" for t_, n_ in resumed)]
    # planned stops (owner, 12 Dec: lineages move to the held-GPU host at their natural break): the lineage's
    # examples.pkl is made read-only, so it stops with a PermissionError on that file (a logged ERROR and its thread's
    # traceback); once the host has resumed it, that is not an error
    armed = jload(EXAM / "host_armed.json") or {}
    moved = {n_ for t_, n_ in resumed if n_ in armed and t_ >= armed[n_]}

    def planned(last_line):
        m = re.search(r"PermissionError: \[Errno 13\] Permission denied: '.*/(\w+)/([\w-]+-s\d)/examples\.pkl'", last_line)
        return bool(m) and f"{m.group(1)}/{m.group(2)}" in moved
    tbs = [m.group(1) for m in re.finditer(r"Traceback \(most recent call last\):\n(?:[ \t][^\n]*\n)*([^\n]*)", clog + blog + rlog)]
    n_planned = sum(planned(x) for x in tbs)
    errs = len(open_err) + len(tbs) - n_planned + len(re.findall(r"CUDA out of memory", clog + blog + rlog))
    if lin_err:
        n_moved = sum(1 for e in lin_err if f"{e[1]}/{e[2]}" in moved and planned(e[3]))
        lines.insert(4, f"Lineage errors: {len(lin_err)} ({len(lin_err) - len(open_err) - n_moved} resolved by resuming the lineage, "
                        f"owner 8 Dec: practice on what it has solved; {n_moved} planned stops at a natural break, each resumed in "
                        f"the held-GPU host, owner 12 Dec).")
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
    # a fresh network's practice is built from its few solved pieces: a low yield there is expected and used as it is
    # (owner, 8 Dec); a learner arm's or the made-up control's low yield would be a warning sign. Batches logged before
    # 9 Dec 18:10 UTC are left out: the three the full root disk cut short (494, 469 and 427) were rerun (owner, 9 Dec).
    # (Until 12 Dec every resumed lineage was left out; since then all unfinished lineages run resumed.)
    own_t = re.findall(r"^\[([^\]]+)\] exam-(\S+) (\S+) (learn\d): \d+ piece-balanced own dreams .*?\((\d+) with examples", log, re.M)
    low = [x for x in own_t if int(x[4]) < 500 and x[0] >= "2026-12-09 18:10" and not x[2].startswith("fresh")]
    # trainings waiting for a GPU now (owner, 13 Dec: tell the owner if any training waits more than 2 hours): an
    # unfinished lineage whose last practice batch of a learning step is logged, with no training logged after it and no
    # training file of its own in the training-file folder (a training writes it once it has a GPU)
    tmp = Path("/home/alex/ladder_tmp")
    dreams_last, trained_at = {}, {}
    for m in re.finditer(r"^\[([^\]]+)\] exam-(\S+) (\S+) (learn\d): \d+ piece-balanced own dreams", log, re.M):
        dreams_last[(m.group(2), m.group(3), m.group(4))] = m.group(1)
    for m in re.finditer(r"^\[([^\]]+)\] exam-(\S+) (\S+) (learn\d): trained", log, re.M):
        trained_at[(m.group(2), m.group(3), m.group(4))] = m.group(1)
    gpu_wait = []
    for (f_, n_, l_), t_ in dreams_last.items():
        if f"{f_}/{n_}" not in unfinished or trained_at.get((f_, n_, l_), "") >= t_:
            continue
        if (tmp / f"exam-{f_}-{n_}-{l_}_examples.pkl").exists():
            continue                                              # training now
        h = (time.time() - datetime.strptime(t_, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()) / 3600
        gpu_wait.append((f"{f_}/{n_} {l_}", h))
    long_wait = [w for w in gpu_wait if w[1] > 2]
    check(3, not low and errs == 0 and not long_wait,
          f"practice batches under 500 with examples: {len(low)}; errors in the logs: {errs}; trainings waiting for a GPU now: "
          + (", ".join(f"{n_} for {h:.1f} h" for n_, h in gpu_wait) or "none")
          + (" (WARNING above 2 hours, owner 13 Dec)" if long_wait else ""))
    share = {a: look[a] / exact_rec[a] for a in ARMS if exact_rec[a]}
    check(4, not_done == 0 and all(v <= 0.38 for v in share.values()),
          "look-alike share of held-out solutions exact on the recordings: "
          + (", ".join(f"{NAMES[a]} {100 * v:.0f}%" for a, v in share.items()) or "no test yet"))
    check(5, errs == 0, f"tracebacks or lineage errors in the logs: {errs}")
    check(6, du["/SSD"] >= 5, f"disk space for the runs: /SSD {du['/SSD']:.1f} GB free (all outputs and, since 9 Dec 11:09, "
          f"the training files; WARNING below 5 GB; the guard stops the runs below 2 GB). Home disk {du['/home/alex']:.1f} GB "
          f"free (for information: nothing of the runs writes there)")
    runs, mem = my_runs()
    main_alive = any(s_ == "exam.py" for s_, _, _ in runs.values())
    covered = {n for s_, args, _ in runs.values() if s_ in ("exam_resume.py", "exam_host.py") for n in args[1:]}
    # the GPU hold (owner, 12 Dec): the held card, its handoffs, and a holder that ended without letting go
    hold_st = jload(G2H / "gpu_hold.json")
    hold_log = (G2H / "gpu_hold.log").read_text() if (G2H / "gpu_hold.log").exists() else ""
    hold_alive = bool(hold_st) and Path(f"/proc/{hold_st.get('pid', 0)}").exists()
    hold_dead = bool(hold_st) and not hold_alive
    hold_txt = (f"GPU hold: GPU {hold_st['gpu']} held since {hold_st['since']} UTC by pid {hold_st['pid']}"
                + (f", lent now to the training {hold_st['lent']['name']}" if hold_st.get("lent") else "")
                if hold_alive else "GPU hold: no GPU held" + (" (its holder ENDED WITHOUT LETTING GO)" if hold_dead else ""))
    hold_txt += (f"; log: {hold_log.count('] hold: ')} holds, {hold_log.count('] handoff: GPU')} handoffs, "
                 f"{hold_log.count('] take-back: ')} take-backs, {hold_log.count('] release: ')} releases; policy loop "
                 + ("running" if any(s_ == "gpu_hold.py" and args[:1] == ["serve"] for s_, args, _ in runs.values()) else "NOT running"))
    orphan = [n for n in unfinished if not main_alive and n not in covered]
    k_done = sum(1 for _ in open(G2H / "islands" / "choose.jsonl")) if (G2H / "islands" / "choose.jsonl").exists() else 0
    k_jobs = re.search(r"(\d+) equation jobs", (G2H / "islands" / "choose.log").read_text()) if (G2H / "islands" / "choose.log").exists() else None
    k_open = k_jobs is not None and k_done < int(k_jobs.group(1))
    islands_alive = any(s_ == "islands.py" for s_, _, _ in runs.values())
    # the islands test (owner, 13 Dec: started beside the exam): each version's equation jobs and judged systems so far
    I = G2H / "islands"
    ilog = (I / "run.log").read_text() if (I / "run.log").exists() else ""
    i_marks = [l for l in ilog.splitlines() if l.startswith("== islands_run ")]
    i_open = bool(i_marks) and not i_marks[-1].startswith("== islands_run exit")     # started and not yet exited
    nlines = lambda f: sum(1 for _ in open(f)) if f.exists() else 0
    i_txt = ("; islands test: " + ", ".join(f"{v} {nlines(I / f'{v}.jsonl')} jobs, {nlines(I / f'{v}_judged.jsonl')} judged" for v in "abcd")
             + (", running" if islands_alive else " (NOT running)" if i_open else ", stopped")) if ilog else ""
    # the forgetting test after the exam (14 Dec): its steps so far, and whether it runs
    flog_p = G2H / "forget_exam" / "run.log"
    flog = flog_p.read_text() if flog_p.exists() else ""
    f_marks = [l for l in flog.splitlines() if l.startswith("== forget_run ")]
    f_open = bool(f_marks) and not f_marks[-1].startswith("== forget_run exit")     # started and not yet exited
    f_alive = any(s_ == "forget_exam.py" for s_, _, _ in runs.values())
    f_steps = re.findall(r"== forget_exam (\w+) (started|done)", flog)
    i_txt += (("; forgetting test: " + (", ".join(f"{a_} {b_}" for a_, b_ in f_steps[-2:]) or "starting")
               + (", running" if f_alive else " (NOT running)" if f_open else ", stopped")) if flog else "")
    check(7, not orphan and not (k_open and not islands_alive) and not hold_dead and not (i_open and not islands_alive)
          and not (f_open and not f_alive),
          f"processes: unfinished lineages {len(unfinished)}, without a live process {len(orphan)}"
          + (f" ({', '.join(orphan)})" if orphan else "")
          + f"; islands' choice of K {k_done} of {k_jobs.group(1) if k_jobs else '?'} jobs, "
          + ("running" if islands_alive else "finished" if not k_open else "NOT running") + i_txt + "; " + hold_txt)
    mv = mem_available()
    per = "; ".join(f"{s_} {' '.join(args[1:]) or ' '.join(args)} (pid {pid}) {mem[g]:.1f} GB"
                    for pid, (s_, args, g) in sorted(runs.items()))
    ml = EXAM / "memory.jsonl"                                   # owner, 12 Dec: memory logged every few minutes
    ml_age = (time.time() - ml.stat().st_mtime) / 60 if ml.exists() else None
    ml_ok = ml_age is not None and ml_age <= 10
    check(8, mv["MemAvailable"] >= 15 and ml_ok,
          f"memory: {mv['MemAvailable']:.0f} GB of {mv['MemTotal']:.0f} GB available, swap {mv['SwapFree']:.0f} of "
          f"{mv['SwapTotal']:.0f} GB free (WARNING below 15 GB available); my runs: {per or 'none'}; memory log "
          + (f"last written {ml_age:.0f} min ago" if ml_age is not None else "missing")
          + ("" if ml_ok else " (WARNING: more than 10 min; exam_memlog.py should write every 2 min)"))
    out.write_text("\n".join(lines) + "\n")
    for a_ in alerts:
        print(a_)


if __name__ == "__main__":
    main()
