"""The final exam's memory log (owner, 12 December 2026, after the out-of-memory kill at 03:25 UTC: "log memory every
few minutes: each of your processes, other users' processes in total, and which step each of your lineages is in. If
memory runs out again, we can then tell whether it was our runs or someone else's").

Every 120 seconds it appends one JSON line to g2h/exam/memory.jsonl:
  t            UTC time;
  avail, total, swap_free, swap_total   the machine's memory in GB (/proc/meminfo);
  runs         each of my runs (exam.py, exam_resume.py, exam_host.py, islands.py, gpu_hold.py): pid, script, its arguments, the main process's
               own memory (main_gb; the one process of the run that holds the lineages) and that of the main process
               with all its workers (group_gb, procs), in GB of resident memory, plus swap used (swap_gb);
  mine_other_gb  my processes outside those runs (shells, the watcher, this log);
  others_gb    every other user's processes in total; others_max_gb the largest single process of another user (no
               names or commands are recorded);
  steps        each unfinished lineage: its step from the saved files (exam_status.stage) and the last progress line
               about it (time and the first words).
Reads /proc and the run's files only; never touches the runs. Stops when g2h/exam/memlog.stop exists.
Usage: exam_memlog.py [seconds between samples, default 120]"""

import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exam_status as ES                                         # noqa: E402  (stage, mem_available; no side effects)

ME = 1007
OUT = ES.EXAM / "memory.jsonl"
STOP = ES.EXAM / "memlog.stop"


def sample():
    gb = 2 ** 20
    rss, swap, uid, pgrp, argv = {}, {}, {}, {}, {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            st = (p / "status").read_text()
            m = re.search(r"^VmRSS:\s+(\d+) kB", st, re.M)
            if not m:                                            # kernel threads
                continue
            pid = int(p.name)
            rss[pid] = int(m.group(1)) / gb
            s = re.search(r"^VmSwap:\s+(\d+) kB", st, re.M)
            swap[pid] = int(s.group(1)) / gb if s else 0.0
            uid[pid] = int(re.search(r"^Uid:\s+(\d+)", st, re.M).group(1))
            if uid[pid] == ME:
                pgrp[pid] = int((p / "stat").read_text().rsplit(")", 1)[1].split()[2])
                argv[pid] = [a.decode(errors="replace") for a in (p / "cmdline").read_bytes().split(b"\0") if a]
        except (OSError, AttributeError, IndexError, ValueError):
            continue
    group_rss, group_swap, group_n = Counter(), Counter(), Counter()
    for pid, g in pgrp.items():
        group_rss[g] += rss.get(pid, 0)
        group_swap[g] += swap.get(pid, 0)
        group_n[g] += 1
    runs, in_runs = [], set()
    for pid, a in sorted(argv.items()):
        if len(a) >= 2 and Path(a[1]).name in ("exam.py", "exam_resume.py", "islands.py", "exam_host.py", "gpu_hold.py",
                                               "forget_exam.py"):
            g = pgrp[pid]
            in_runs.add(g)
            runs.append({"pid": pid, "script": Path(a[1]).name, "args": a[2:], "main_gb": round(rss.get(pid, 0), 2),
                         "group_gb": round(group_rss[g], 2), "swap_gb": round(group_swap[g], 2), "procs": group_n[g]})
    mine_other = sum(rss[p] for p in pgrp if pgrp[p] not in in_runs)
    others = [rss[p] for p in rss if uid.get(p) != ME]
    mv = ES.mem_available()
    log = (ES.EXAM / "progress.log").read_text() if (ES.EXAM / "progress.log").exists() else ""
    last = {}
    for m in re.finditer(r"^\[([^\]]+)\] exam[- ](\S+) (\S+)[: ](.{0,60})", log, re.M):
        last[f"{m.group(2)}/{m.group(3)}"] = f"{m.group(1)[11:16]} {m.group(4).strip()}"
    steps = {}
    for f in ES.FIELDS:
        for a in ES.ARMS:
            for s in ES.SEEDS:
                d = ES.EXAM / f / f"{a}-s{s}"
                if d.exists():
                    st_ = ES.stage(d)
                    if st_ != "done":
                        steps[f"{f}/{a}-s{s}"] = [st_, last.get(f"{f}/{a}-s{s}", "")]
    return {"t": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "avail": round(mv["MemAvailable"], 1), "total": round(mv["MemTotal"], 1),
            "swap_free": round(mv["SwapFree"], 1), "swap_total": round(mv["SwapTotal"], 1),
            "runs": runs, "mine_other_gb": round(mine_other, 2), "others_gb": round(sum(others), 1),
            "others_max_gb": round(max(others, default=0), 1), "steps": steps}


def main():
    every = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0
    while not STOP.exists():
        t0 = time.time()
        try:
            with open(OUT, "a") as fh:
                fh.write(json.dumps(sample()) + "\n")
        except Exception as e:                                   # never stop on a bad sample; note it instead
            with open(OUT, "a") as fh:
                fh.write(json.dumps({"t": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "error": repr(e)[:300]}) + "\n")
        time.sleep(max(1.0, every - (time.time() - t0)))


if __name__ == "__main__":
    main()
