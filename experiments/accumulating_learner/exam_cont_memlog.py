"""The continued exam's memory log (the owner's rule of 12 December for the exam: "log memory every few minutes: each of
your processes, other users' processes in total, and which step each of your lineages is in"; restarted for the
continued exam on 22 December with the 5 practice slots).

Every 120 seconds it appends one JSON line to g2h/exam_cont/memory.jsonl:
  t            UTC time;
  avail, total, swap_free, swap_total   the machine's memory in GB (/proc/meminfo);
  runs         each of my Python runs (one per process group led by a script of this folder): pid, script, arguments,
               the main process's resident memory (main_gb) and that of its whole group with all workers (group_gb,
               procs), plus swap used (swap_gb);
  mine_other_gb  my processes outside those runs (shells, watchers, this log);
  others_gb    every other user's processes in total; others_max_gb the largest single process of another user (no
               names or commands are recorded);
  steps        each continued-exam lineage that has not stopped: its newest saved file and the last progress line
               about it (time and the first words).
Reads /proc and the run's files only; never touches the runs. Stops when g2h/exam_cont/memlog.stop exists.
Usage: exam_cont_memlog.py [seconds between samples, default 120]"""
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTS = (HERE.parents[1] / "outputs" / "accumulating_learner").resolve()
CONT = OUTS / "g2h" / "exam_cont"
OUT, STOP = CONT / "memory.jsonl", CONT / "memlog.stop"
ME = 1007


def meminfo():
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = int(v.split()[0]) / 2 ** 20
    return d


def sample():
    gb = 2 ** 20
    rss, swap, uid, pgrp, argv = {}, {}, {}, {}, {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            st = (p / "status").read_text()
            m = re.search(r"^VmRSS:\s+(\d+) kB", st, re.M)
            if not m:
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
    for pid, a in sorted(argv.items()):                          # the main process of a run: its script is in this folder
        j = next((i for i, x in enumerate(a[1:], 1) if x.endswith(".py")), None)
        if j is None or "python" not in Path(a[0]).name or Path(a[j]).name == Path(__file__).name or pgrp[pid] in in_runs:
            continue
        try:
            if Path(a[j]).resolve().parent != HERE:
                continue
        except OSError:
            continue
        g = pgrp[pid]
        in_runs.add(g)
        runs.append({"pid": pid, "script": Path(a[j]).name, "args": a[j + 1:], "main_gb": round(rss.get(pid, 0), 2),
                     "group_gb": round(group_rss[g], 2), "swap_gb": round(group_swap[g], 2), "procs": group_n[g]})
    mine_other = sum(rss[p] for p in pgrp if pgrp[p] not in in_runs)
    others = [rss[p] for p in rss if uid.get(p) != ME]
    mv = meminfo()
    log = (CONT / "progress.log").read_text() if (CONT / "progress.log").exists() else ""
    last = {}
    for m in re.finditer(r"^\[([^\]]+)\] (?:exam_cont|exam)[- ](\S+) (\S+)[: ](.{0,60})", log, re.M):
        last[f"{m.group(2).replace('exam-', '')}/{m.group(3)}"] = f"{m.group(1)[11:16]} {m.group(4).strip()}"
    steps = {}
    for f in ("reactions_L1", "flows_L1"):
        for d in sorted((CONT / f).glob("*-s?")) if (CONT / f).exists() else []:
            rec = CONT / f / f"{d.name}.json"
            if rec.exists() and json.loads(rec.read_text()).get("stopped"):
                continue
            files = [x for x in d.iterdir() if x.is_file()]
            newest = max(files, key=lambda x: x.stat().st_mtime) if files else None
            steps[f"{f}/{d.name}"] = [newest.name if newest else "", last.get(f"{f}/{d.name}", "")]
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
