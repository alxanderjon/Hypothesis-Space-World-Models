"""The exam's host for lineages that move to the held GPU at their next natural break (owner, 12 December 2026: "Hold
one GPU for our trainings ... Don't restart the running resume processes and don't change code they use. If the handoff
can't work with them as they are, set it up so each process picks it up at its next natural break, where no work in
progress is lost").

Why lineages move. The running resume processes choose a GPU with exam_ctrl.FreeGPUs, code they loaded at start: it
takes only a completely free card or one with 12 GB free. The held card is neither, and freeing it for them would
leave it free for 30-90 s (they load their data before touching the card), long enough for another job to start on it.

The natural break. A lineage's next learning step begins by rewriting its examples.pkl, before any practice problem of
that step is built; everything before it (its searches) is saved. That file is made read-only (host_armed.json records
when), so the lineage stops there in its old process (one ERROR line; the other lineages go on). This host then makes
the file writable again and resumes the lineage from its saved steps, with the same code (exam.py and ladder.py
unchanged), the owner's rule for practice problems that are mostly unusable (exam_resume.dream_map_low_yield_ok), and
its trainings through gpu_hold (the held card first, handed over within milliseconds; the standing rule otherwise).
A lineage whose old process is gone (for example killed for lack of memory) is resumed here at once (owner, 12 Dec).
Usage: exam_host.py <search workers> <field>/<arm>-s<seed> [...]"""

import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exam as X                                                 # noqa: E402  (sets ROLLOUT_FULL=0, the pseudo-rungs, the log)

LD, XC = X.LD, X.XC
EXAM = LD.G2H / "exam"
ARMED = EXAM / "host_armed.json"


def old_process_running(name):
    """Whether a live exam_resume.py process lists the lineage among its arguments."""
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv = [a.decode(errors="replace") for a in (p / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        if len(argv) >= 3 and Path(argv[1]).name == "exam_resume.py" and name in argv[3:]:
            return True
    return False


def stopped_at_break(field, lin, since):
    """Whether the lineage logged its ERROR for the read-only examples.pkl after `since`."""
    text = (EXAM / "progress.log").read_text()
    pat = re.compile(rf"^\[([^\]]+)\] exam {re.escape(field)} {re.escape(lin)}: ERROR PermissionError: .*examples\.pkl", re.M)
    return any(m.group(1) >= since for m in pat.finditer(text))


def adopt(name, pool, gpus):
    field, lin = name.split("/")
    arm, s = lin.rsplit("-s", 1)
    ex = EXAM / field / lin / "examples.pkl"
    since = json.loads(ARMED.read_text())[name]
    why = None
    while why is None:
        if stopped_at_break(field, lin, since):
            why = "it reached its next learning step, its natural break"
        elif not old_process_running(name):
            why = "its old process is no longer running"
        else:
            time.sleep(60)
    time.sleep(5)                                                # its old thread ends right after its ERROR line
    os.chmod(ex, 0o664)
    X.log(f"exam_resume: resuming {name} in their own process (the held-GPU host, owner 12 Dec: {why}; from its saved steps)")
    X.ExamLineage(arm, int(s), field, pool, gpus).run_exam()


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import exam_resume as ER
    import gpu_hold as GH
    workers, names = int(sys.argv[1]), sys.argv[2:]
    LD.dream_map = ER.dream_map_low_yield_ok                     # the owner's rule (8 Dec), as exam_resume.py
    GH.patch_ladder(LD)                                          # trainings through the held card (this process only)
    gpus = GH.HeldGPUs(say=X.log)
    X.log(f"exam_host: waiting for {', '.join(names)} to reach their next natural break (the start of their next learning "
          f"step); search workers {workers}, practice pools {LD.DREAM_POOLS} of {LD.DREAM_WORKERS}")
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        threads = [threading.Thread(target=adopt, args=(n, pool, gpus), name=n) for n in names]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    X.log(f"exam_host: {', '.join(names)} finished")


if __name__ == "__main__":
    main()
