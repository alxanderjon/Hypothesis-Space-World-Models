"""Hold one GPU for our trainings (owner, 12 December 2026: "Hold one GPU for our trainings from now on. weyl's jobs
take every GPU that frees up, and one of eight for us is fair. Never touch weyl's processes.").

The hold. One process of ours (`gpu_hold.py hold <gpu>`) takes a GPU that is completely free (no process on it, under
10% used, under 1,000 MiB) and fills its memory, all but SPARE_MB, so no one else's job can start on it.

The handoff. A training of ours that runs through `held_train_job` (processes started after 12 December: the exam host)
first creates its own GPU context beside the hold (the hold leaves room for it), then asks the holder over a local
socket. The holder frees its memory and answers; the training at once reserves the card for itself (its own memory
cache: all but TRAIN_SPARE_MB), trains, frees the card and tells the holder, which fills it again at once. Both
handovers take milliseconds, so the card never shows free memory long enough for another job to start on it.

Never touches another user's process: if one appears on the held card, the holder lets the card go (after our training,
if one is on it), and the next completely free GPU is taken. Every hold, handoff, take-back and release is logged
(g2h/gpu_hold.log); the current hold is in g2h/gpu_hold.json.

The release rule (owner): the hold is let go when none of our runs will need a training within the next day, and a GPU
is taken again when one will (`serve`, the policy loop; need_within_day()).
Usage: gpu_hold.py hold <gpu> | serve | info"""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
G2H = Path("/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h")
LOG = G2H / "gpu_hold.log"
STATE = G2H / "gpu_hold.json"
SOCK = Path("/SSD/alex/tmp/gpu_hold.sock")
MiB = 2 ** 20
SPARE_MB = 1024          # left free while holding: room for a training's own GPU context, too little for another job
TRAIN_SPARE_MB = 600     # left free while our training has the card (small allocations outside its reserved block)
ME = os.getuid()


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    with open(LOG, "a") as fh:
        fh.write(f"[{utc()}] {msg}\n")


def save_state(st):
    tmp = STATE.with_name(STATE.name + ".tmp")
    tmp.write_text(json.dumps(st))
    tmp.replace(STATE)


def smi_rows():
    """{gpu: (utilization %, MiB used, MiB total)} from nvidia-smi."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    return {int(r[0]): (int(r[1]), int(r[2]), int(r[3])) for r in (l.split(",") for l in q.strip().splitlines())}


def smi_procs():
    """{gpu: [(pid, owner uid or None)]} for every process with a GPU context (any user)."""
    uu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True,
                        timeout=30).stdout
    idx = {u.strip(): int(i) for i, u in (l.split(",") for l in uu.strip().splitlines())}
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], capture_output=True,
                       text=True, timeout=30).stdout
    out = {}
    for line in q.strip().splitlines():
        u, pid = (x.strip() for x in line.split(","))
        try:
            owner = os.stat(f"/proc/{pid}").st_uid
        except OSError:
            owner = None
        out.setdefault(idx.get(u), []).append((int(pid), owner))
    return out


def completely_free(rows=None, procs=None):
    """GPUs with no process at all, under 10% used and under 1,000 MiB (the owner's 'completely free')."""
    rows = rows or smi_rows()
    procs = smi_procs() if procs is None else procs
    return [g for g, (u, m, _) in sorted(rows.items()) if u < 10 and m < 1000 and not procs.get(g)]


# ---------------------------------------------------------------------------------------------------------------------
# the holder (one process per held card)
# ---------------------------------------------------------------------------------------------------------------------

def wait_for_memory(free_mb, pid=None, need_mb=SPARE_MB + 4096, after_exit_s=3.0):
    """Spin (1 ms) until the card shows need_mb free: a training's memory comes back when it empties its cache, or at the
    latest when its process ends; returns the milliseconds waited."""
    t0, gone = time.perf_counter(), None
    while free_mb() < need_mb:
        if pid is not None and not Path(f"/proc/{pid}").exists():
            gone = gone or time.perf_counter()
            if time.perf_counter() - gone > after_exit_s:
                break
        time.sleep(0.001)
    return (time.perf_counter() - t0) * 1000


def hold_main(g, takeover=False):
    # this process sees only the held card (as its device 0): with CUDA 12 a helper thread's device switch otherwise
    # opens a context on GPU 0 (found 12 Dec: 306 MiB on GPU 0, another user's card)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
    import torch
    li = 0
    dev = f"cuda:{li}"
    torch.cuda.set_device(li)
    torch.zeros(1, device=dev)                                   # our context on the card
    lock = threading.RLock()
    blocks = []
    st = {"gpu": g, "pid": os.getpid(), "since": utc(), "sock": str(SOCK), "lent": None, "handoffs": 0}
    flags = {"quitting": False, "leave_after": False}
    old = info() if takeover else None
    if takeover and (not old or old.get("gpu") != g or old.get("lent")):
        raise SystemExit(f"takeover: the current holder is not holding GPU {g} idle: {old}")

    def free_mb():
        return torch.cuda.mem_get_info(li)[0] / MiB

    def take():
        n = int((free_mb() - SPARE_MB) * MiB)
        if n >= 64 * MiB:
            blocks.append(torch.empty(n, dtype=torch.uint8, device=dev))
        return sum(b.numel() for b in blocks) / MiB

    def give():
        blocks.clear()
        torch.cuda.empty_cache()                                  # returns the memory to the card at once

    def release_and_exit(reason):
        with lock:
            flags["quitting"] = True
            give()
            log(f"release: GPU {g} let go ({reason}); held since {st['since']} UTC, {st['handoffs']} handoffs")
            for p in (STATE, SOCK):
                try:
                    p.unlink()
                except OSError:
                    pass
            os._exit(0)

    if takeover:                                                  # a new version of this holder takes the card over
        t0 = time.perf_counter()
        ans = ask(f"QUIT handed over to pid {os.getpid()} (new version of the holder)")
        if ans != "BYE":
            raise SystemExit(f"takeover: the current holder answered {ans!r}")
        ms = wait_for_memory(free_mb, old["pid"])
        held = take()
        while Path(f"/proc/{old['pid']}").exists():               # it removes its socket and state as it ends
            time.sleep(0.01)
        st["since"], st["handoffs"] = old["since"], old.get("handoffs", 0)
        log(f"hold: GPU {g} taken over from pid {old['pid']} by pid {os.getpid()} (new version of the holder), "
            f"{ms:.0f} ms after it freed the card; {held / 1024:.1f} GB held, {free_mb() / 1024:.1f} GB left free")
    else:
        held = take()
        log(f"hold: GPU {g} taken (it was completely free); {held / 1024:.1f} GB held by pid {os.getpid()}, "
            f"{free_mb() / 1024:.1f} GB left free")
    save_state(st)
    signal.signal(signal.SIGTERM, lambda *a: release_and_exit("stopped (SIGTERM)"))

    def handle(conn):
        with conn:
            f = conn.makefile("rw", buffering=1)

            def say(s):
                f.write(s + "\n")
                f.flush()
            line = (f.readline() or "").strip()
            if line == "INFO":
                say(json.dumps({**st, "free_mb": round(free_mb())}))
                return
            if line.startswith("QUIT"):
                with lock:
                    if st["lent"]:
                        say("LENT")
                        return
                    say("BYE")
                    release_and_exit(line[5:] or "asked to")
            if not line.startswith("REQ "):
                say("?")
                return
            _, pid, name = line.split(" ", 2)
            pid = int(pid)
            with lock:
                if st["lent"] or flags["quitting"] or flags["leave_after"]:
                    say("BUSY")
                    return
                t0 = time.perf_counter()
                give()
                ms = (time.perf_counter() - t0) * 1000
                st["lent"] = {"pid": pid, "name": name, "since": utc()}
                say(f"GO {ms:.1f}")
                t_go = time.perf_counter()
            save_state(st)
            log(f"handoff: GPU {g} lent to the training {name} (pid {pid}); hold freed in {ms:.0f} ms")
            done = False
            while True:
                line = f.readline()
                if not line:
                    break
                line = line.strip()
                if line.startswith("RESERVED"):
                    _, gb, left, after_ms = line.split()
                    log(f"handoff: the training {name} reserved {float(gb):.1f} GB {after_ms} ms after the hold was freed; "
                        f"{float(left):.1f} GB left free")
                elif line.startswith("DONE"):
                    done = True
                    say("BACK")                                   # never keep the training waiting
                    break
            with lock:
                # its memory comes back when it empties its cache, or at the latest when its process ends: take the card
                # back within a millisecond of either (if the training stopped without saying so, the same)
                t1 = time.perf_counter()
                ms = wait_for_memory(free_mb, pid)
                if flags["leave_after"]:
                    st["lent"] = None
                    release_and_exit("another user's process appeared on the card during our training")
                held = take()
                # the training's own GPU context goes when its process ends (within a second of finishing): fill that
                # room at once too, so the card is back to the usual 1 GB free
                t2 = time.perf_counter()
                while Path(f"/proc/{pid}").exists() and time.perf_counter() - t2 < 60:
                    time.sleep(0.001)
                t3 = time.perf_counter()
                while free_mb() <= SPARE_MB + 64 and time.perf_counter() - t3 < 0.5:
                    time.sleep(0.001)
                held = take()
                st["lent"] = None
                st["handoffs"] += 1
            save_state(st)
            log(f"take-back: GPU {g} taken back {ms:.0f} ms after the training {name} "
                f"{'finished' if done else 'ended without saying so'} ({(t1 - t_go):.0f} s on the card); "
                f"{held / 1024:.1f} GB held, {free_mb() / 1024:.1f} GB left free")

    def topup():                                                  # fill what a finished training's context leaves
        while True:
            time.sleep(5)
            with lock:
                if not flags["quitting"] and st["lent"] is None and free_mb() > SPARE_MB + 256:
                    take()

    def watch():                                                  # never touch another user's process
        while True:
            time.sleep(15)
            try:
                others = [p for p, owner in smi_procs().get(g, []) if owner != ME]
            except Exception:
                continue
            if others:
                log(f"another user's process appeared on GPU {g} (pid {', '.join(map(str, others))}); the card is let go")
                with lock:
                    if st["lent"] is None:
                        release_and_exit("another user's process on the card")
                    flags["leave_after"] = True

    for fn in (topup, watch):
        threading.Thread(target=fn, daemon=True).start()
    try:
        SOCK.unlink()
    except OSError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(SOCK))
    srv.listen(16)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn,), daemon=True).start()


# ---------------------------------------------------------------------------------------------------------------------
# clients
# ---------------------------------------------------------------------------------------------------------------------

def ask(line, timeout=5.0):
    """One request to the holder; its first answer line (or None if no holder answers)."""
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect(str(SOCK))
        f = s.makefile("rw", buffering=1)
        f.write(line + "\n")
        ans = (f.readline() or "").strip()
        s.close()
        return ans
    except OSError:
        return None


def info():
    a = ask("INFO")
    try:
        return json.loads(a) if a else None
    except ValueError:
        return None


class borrow:
    """Inside a training's own process: take the held card from the holder and give it back. The training's GPU context
    is created first (beside the hold), then the holder frees the card and the training at once reserves all of it but
    TRAIN_SPARE_MB in its own memory cache (nvidia-smi shows it as ours; its tensors are served from it); on exit the
    cache is emptied and the holder told, so it fills the card again within milliseconds."""

    def __init__(self, g, name):
        self.g, self.name = g, name

    def __enter__(self):
        import torch
        self.torch = torch
        torch.cuda.set_device(self.g)
        torch.zeros(1, device=f"cuda:{self.g}")                  # our context, in the room the hold leaves
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.settimeout(120)
        self.s.connect(str(SOCK))
        self.f = self.s.makefile("rw", buffering=1)
        self.f.write(f"REQ {os.getpid()} {self.name}\n")
        ans = (self.f.readline() or "").strip()
        if not ans.startswith("GO"):
            self.s.close()
            raise RuntimeError(f"held GPU {self.g}: the holder answered {ans!r}")
        t0 = time.perf_counter()
        free = torch.cuda.mem_get_info(self.g)[0]
        blk = torch.empty(max(0, free - TRAIN_SPARE_MB * MiB), dtype=torch.uint8, device=f"cuda:{self.g}")
        gb = blk.numel() / 2 ** 30
        del blk                                                  # kept in our cache: the card stays ours
        ms = (time.perf_counter() - t0) * 1000
        self.reserved_gb, self.reserve_ms = gb, ms
        self.f.write(f"RESERVED {gb:.2f} {torch.cuda.mem_get_info(self.g)[0] / 2 ** 30:.2f} {ms:.0f}\n")
        self.f.flush()
        return self

    def __exit__(self, *exc):
        torch = self.torch
        try:
            torch.cuda.synchronize(self.g)
            torch._C._cuda_clearCublasWorkspaces()               # it would keep the reserved block pinned
            torch.cuda.empty_cache()                             # the card's memory back at once
            self.left_mb = torch.cuda.memory_reserved(self.g) / MiB
        finally:
            try:
                self.f.write("DONE\n")
                self.f.flush()
                self.back = (self.f.readline() or "").strip()
            except OSError:
                self.back = None
            self.s.close()
        return False


def held_train_job(args):
    """ladder.train_net_job (unchanged, called as it is) with the handoff when the card is the held one; on a free or
    shared card it runs exactly as before. Used in place of ladder.train_net_job by processes started after 12 December
    (exam_host.py sets ladder.train_net_job to this function in its own main(); ladder.py is not changed)."""
    sys.path.insert(0, str(HERE))
    import ladder as LD
    orig = getattr(LD, "_train_net_job_orig", None) or LD.train_net_job
    if orig is held_train_job:                                   # never call ourselves
        raise RuntimeError("held_train_job: ladder.train_net_job is patched but the original was not kept")
    paths, prev, out, gi, seed, steps = args
    inf = info()
    if not inf or inf.get("gpu") != gi:
        return orig(args)
    with borrow(gi, Path(out).name):
        return orig(args)


def patch_ladder(LD):
    """Make ladder.Lineage.train_phase use held_train_job (in this process only; ladder.py is not changed). Call from a
    main() (never at import time: spawned workers import the main module again)."""
    if LD.train_net_job is not held_train_job:
        LD._train_net_job_orig = LD.train_net_job
        LD.train_net_job = held_train_job


class HeldGPUs:
    """The GPU rule for processes started after 12 December: the held card first (one training of ours at a time, by
    the same lock files as FreeGPUs); if it is busy with another training of ours, or none is held, the standing rule
    (a completely free card; else share one with room: at most SHARE, at least 12 GB free and at most 60% used),
    checked every 30 seconds. run(fn) returns fn(g), as exam_ctrl.FreeGPUs.run does."""

    def __init__(self, say=None):
        sys.path.insert(0, str(HERE))
        import exam_ctrl as XC
        self.XC, self.say = XC, say or log
        self.F = XC.FreeGPUs(say=self.say)                       # its lock helpers and constants; its run() is not used

    def run(self, fn, what=""):
        XC, F = self.XC, self.F
        waited = 0
        while True:
            inf = info()
            g = inf.get("gpu") if inf else None
            if g is not None and not inf.get("lent"):
                gl = F._lock(f"gpu{g}.lock")
                if gl is not None:
                    try:
                        self.say(f"{what or 'a training'}: on the held GPU {g} (owner, 12 Dec)")
                        return fn(g)
                    finally:
                        F._unlock(gl)
            rows = XC.LD.GPUs.rows()
            free = [gi for gi, (_, u, m, tot) in sorted(rows.items()) if u < 10 and m < 1000 and gi != g]
            shared = [] if free or XC.SHARE <= 0 else sorted(
                (gi for gi, (_, u, m, tot) in rows.items()
                 if u <= XC.SHARE_MAX_UTIL and tot - m >= XC.SHARE_FREE_MB and gi != g),
                key=lambda gi: (rows[gi][1], rows[gi][2]))
            for gi, share in [(x, False) for x in free] + [(x, True) for x in shared]:
                gl = F._lock(f"gpu{gi}.lock")
                if gl is None:
                    continue
                sl = None
                if share:
                    sl = next((x for x in (F._lock(f"share{k}.lock") for k in range(XC.SHARE)) if x is not None), None)
                    if sl is None:
                        F._unlock(gl)
                        break
                _, u2, m2, tot2 = XC.LD.GPUs.rows()[gi]
                ok = (u2 <= XC.SHARE_MAX_UTIL and tot2 - m2 >= XC.SHARE_FREE_MB) if share else (u2 < 10 and m2 < 1000)
                if not ok:
                    F._unlock(sl)
                    F._unlock(gl)
                    continue
                self.say(f"{what or 'a training'}: the held GPU {'is busy' if g is not None else 'is not held'}; "
                         + (f"sharing GPU {gi} with another user's job ({u2}% used, {(tot2 - m2) / 1024:.1f} GB free)" if share
                            else f"using the completely free GPU {gi}"))
                try:
                    return fn(gi)
                finally:
                    F._unlock(sl)
                    F._unlock(gl)
            if waited % 3600 == 0:
                self.say(f"{what or 'a training'}: the held GPU {'is busy' if g is not None else 'is not held'}, no GPU free and "
                         f"none with room to share; waiting")
            time.sleep(30)
            waited += 30


# ---------------------------------------------------------------------------------------------------------------------
# the release rule (owner): hold while one of our runs will need a training within the next day
# ---------------------------------------------------------------------------------------------------------------------

EXAM = G2H / "exam"
FIELDS = ("reactions_L1", "flows_L1")
# each exam round, in order; the training ends the learning step (learnN.pt). (rN_misses.json is not a step: it is
# written at once after the judging, and rewritten whenever a lineage is resumed, so its time says nothing; a lineage
# is done when r2_misses.json exists.)
SEQ = [("wake1", "r1_wake.json"), ("learn1", "learn1.pt"), ("reanalyse1", "r1_reanalyse.json"), ("test1", "r1_test.json"),
       ("judge1", "r1_rollout.json"), ("wake2", "r2_wake.json"), ("learn2", "learn2.pt"),
       ("reanalyse2", "r2_reanalyse.json"), ("test2", "r2_test.json"), ("judge2", "r2_rollout.json")]
DONE = "r2_misses.json"


def lineage_dirs():
    for f in FIELDS:
        for d in sorted((EXAM / f).glob("*-s[0-9]")):
            if d.is_dir():
                yield d


def step_hours(q=0.25):
    """For each step, the q-quantile (default: the lower quartile) of its measured durations in this exam (file times:
    the step's file minus the previous step's); the lower quartile leans toward holding (a released card can be taken
    again only when one is completely free)."""
    durs = {}
    for d in lineage_dirs():
        t = {k: (d / f).stat().st_mtime if (d / f).exists() else None for k, f in SEQ}
        for (k0, _), (k1, _) in zip(SEQ, SEQ[1:]):
            if t[k0] and t[k1] and t[k1] > t[k0]:
                durs.setdefault(k1, []).append((t[k1] - t[k0]) / 3600)
    out = {}
    for k, v in durs.items():
        v = sorted(v)
        out[k] = v[int(q * (len(v) - 1))]
    return out


def need_within_day(hours=24.0):
    """(need, why): whether an unfinished exam lineage is expected to reach a training (the end of a learning step)
    within `hours`: the current step's remaining lower-quartile time plus the later steps' up to that training."""
    q, now, best = step_hours(), time.time(), None
    for d in lineage_dirs():
        t = {k: (d / f).stat().st_mtime if (d / f).exists() else None for k, f in SEQ}
        if (d / DONE).exists() or all(t.values()):
            continue                                              # done
        i = next(j for j, (k, _) in enumerate(SEQ) if not t[k])
        if not any(k.startswith("learn") for k, _ in SEQ[i:]):
            continue                                              # no training ahead
        prev = max((t[k] for k, _ in SEQ[:i] if t[k]), default=now)
        h = max(0.0, q.get(SEQ[i][0], 0.0) - (now - prev) / 3600)
        for k, _ in SEQ[i + 1:]:
            if SEQ[i][0].startswith("learn"):
                break
            h += q.get(k, 0.0)
            if k.startswith("learn"):
                break
        if best is None or h < best[0]:
            best = (h, f"{d.parent.name}/{d.name}", SEQ[i][0])
    if best is None:
        return False, "no exam lineage has a training ahead"
    return best[0] <= hours, f"the soonest training: {best[1]} in about {best[0]:.0f} h (now in its step {best[2]})"


def serve_main():
    """The policy loop: every minute, the release rule; takes a completely free GPU when a training is due within a day
    and none is held, lets the held one go when none is (never while lent). Stops when g2h/gpu_hold.stop exists."""
    py = sys.executable
    log(f"serve: the hold's policy loop started (pid {os.getpid()}); release rule: hold while a training is due within 24 h")
    last, waiting_logged = None, 0.0
    while not (G2H / "gpu_hold.stop").exists():
        try:
            need, why = need_within_day()
        except Exception as e:                                    # never let go on a broken estimate
            need, why = True, f"estimate failed ({e!r}); holding"
        if need != last:
            log(f"serve: {'a training is due within a day' if need else 'no training is due within a day'}: {why}")
            last = need
        inf = info()
        if inf is None and STATE.exists():                       # the holder ended without releasing (killed?)
            try:
                st = json.loads(STATE.read_text())
            except ValueError:
                st = {}
            if not Path(f"/proc/{st.get('pid', 0)}").exists():
                log(f"serve: the holder (pid {st.get('pid')}) ended without letting go (killed?); GPU {st.get('gpu')} is no "
                    f"longer held")
                STATE.unlink()
        if inf is None and need:
            free = completely_free()
            if free:
                env = {**os.environ, "OMP_NUM_THREADS": "1"}
                with open(G2H / "gpu_hold.err", "a") as err:
                    subprocess.Popen([py, str(HERE / "gpu_hold.py"), "hold", str(free[0])], stdout=err, stderr=err,
                                     stdin=subprocess.DEVNULL, start_new_session=True, env=env)
                for _ in range(120):
                    time.sleep(1)
                    if info():
                        break
            elif time.time() - waiting_logged > 3600:
                log("serve: a training is due within a day but no GPU is completely free; waiting for one")
                waiting_logged = time.time()
        elif inf is not None and not need and not inf.get("lent"):
            ask(f"QUIT no training of ours is due within the next day ({why})")
        time.sleep(60)
    log("serve: stopped (gpu_hold.stop)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "info"
    if cmd == "hold":
        hold_main(int(sys.argv[2]), takeover=len(sys.argv) > 3 and sys.argv[3] == "takeover")
    elif cmd == "serve":
        serve_main()
    elif cmd == "need":
        print(need_within_day(), {k: round(v, 1) for k, v in step_hours().items()})
    elif cmd == "info":
        print(json.dumps(info()))
