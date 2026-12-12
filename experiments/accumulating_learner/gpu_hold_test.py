"""Test of the GPU hold's handoff before relying on it (owner, 12 December 2026: "Make the handoff fast enough that
weyl's jobs can't grab it in between, and test that it works before relying on it").

What it measures: the held card's free memory, read every millisecond from the driver (NVML), during handoffs and
take-backs. Another job can start on the card only while it shows room for one (weyl's smallest job uses 3.5 GB); the
test counts every stretch with more than 2 GB free.
Pass rule (written before the test runs): no stretch with more than 2 GB free lasts 100 ms or longer; every training
finishes with its outputs; the holder holds the card again after each one (1 GB or less free).

Parts: (1) 5 short dummy trainings (6 GB of tensors, matrix products for 10 s) through gpu_hold.borrow in spawned
processes, as ladder's trainings run; (2) one real ladder.train_net_job (200 steps on 3,000 examples of a finished
lineage; outputs in the scratch folder only) through ladder.Lineage.train_phase with gpu_hold.HeldGPUs and the patched
train_net_job, exactly as exam_host.py will run trainings. Nothing of the exam is read except one finished lineage's
replay examples and network (training systems only, never held-out).
Usage: gpu_hold_test.py <scratch dir>"""

import json
import os
import pickle
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class NVML:
    def __init__(self, g):
        import ctypes
        self.ct = ctypes
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert self.lib.nvmlInit_v2() == 0
        self.h = ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(g, ctypes.byref(self.h)) == 0

        class M(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]
        self.m = M()

    def free_mb(self):
        self.lib.nvmlDeviceGetMemoryInfo(self.h, self.ct.byref(self.m))
        return self.m.free / 2 ** 20


def sampler_proc(g, conn, stop):
    """Free memory of card g every 0.5 ms, in its own process (no lock shared with the test's work); returns the samples."""
    nv = NVML(g)
    out = []
    while not stop.is_set():
        out.append((time.perf_counter(), nv.free_mb()))
        time.sleep(0.0005)
    conn.send(out)


def dummy_job(args):
    g, secs, name = args
    import torch
    import gpu_hold as GH
    with GH.borrow(g, name) as b:
        a = torch.randn(4096, 4096, device=f"cuda:{g}")
        x = [torch.empty(2 ** 30, dtype=torch.uint8, device=f"cuda:{g}") for _ in range(6)]
        t0 = time.time()
        while time.time() - t0 < secs:
            a = (a @ a).clamp_(-1, 1)
        torch.cuda.synchronize()
        del a, x
    return {"reserved_gb": round(b.reserved_gb, 2), "reserve_ms": round(b.reserve_ms, 1), "back": b.back,
            "left_in_cache_mb": round(b.left_mb)}


def main():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import gpu_hold as GH
    scratch = Path(sys.argv[1])
    scratch.mkdir(parents=True, exist_ok=True)
    inf = GH.info()
    assert inf and inf["lent"] is None, f"no idle hold: {inf}"
    g = inf["gpu"]
    ctx = get_context("spawn")
    rx, tx = ctx.Pipe(duplex=False)
    stop = ctx.Event()
    sp = ctx.Process(target=sampler_proc, args=(g, tx, stop), daemon=True)
    sp.start()
    time.sleep(2)
    marks, results = [], {}
    say = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    # (1) dummy trainings
    for k in range(5):
        marks.append(("dummy", k, time.perf_counter()))
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as one:
            r = one.submit(dummy_job, (g, 10, f"holdtest-dummy-{k}")).result()
        marks.append(("dummy-end", k, time.perf_counter()))
        time.sleep(3)
        i2 = GH.info()
        say(f"dummy {k}: {r}; holder after: lent={i2['lent']}, free {i2['free_mb']} MiB")
        results[f"dummy{k}"] = {**r, "free_after_mb": i2["free_mb"], "lent_after": i2["lent"]}
    # (2) the real training, through ladder.Lineage.train_phase with HeldGPUs and the patched train_net_job
    import ladder as LD
    GH.patch_ladder(LD)
    LD.log = lambda m: say(f"(ladder) {m}")                      # keep the exam's logs clean
    ex_src = LD.G2H / "exam" / "reactions_L1" / "net-s3"
    exs = pickle.loads((ex_src / "examples.pkl").read_bytes())
    data = [e for v in exs.values() for e in v["ex"]][:3000]

    class Lin:
        pass
    o = Lin()
    o.rung, o.name, o.dir, o.gpus = "holdtest", "holdtest-s1", scratch, GH.HeldGPUs(say=lambda m: say(f"(gpus) {m}"))
    out = str(scratch / "holdtest_learn")
    marks.append(("real", 0, time.perf_counter()))
    t0 = time.time()
    LD.Lineage.train_phase(o, data, str(ex_src / "learn2"), out, 200, "holdtest", f"hold test: 200 steps on {len(data)} examples")
    marks.append(("real-end", 0, time.perf_counter()))
    time.sleep(3)
    i2 = GH.info()
    outs = {s: Path(out + s).exists() for s in ("_d2.npy", "_d3.npy", "_d4.npy", ".pt")}
    say(f"real training: {time.time() - t0:.0f} s; outputs {outs}; holder after: lent={i2['lent']}, free {i2['free_mb']} MiB")
    results["real"] = {"seconds": round(time.time() - t0), "outputs": outs, "free_after_mb": i2["free_mb"], "lent_after": i2["lent"]}
    stop.set()
    samples = rx.recv()
    sp.join()
    # stretches with more than 2 GB free
    # each stretch is timed from the last sample below 2 GB free before it to the first one after it (an upper bound:
    # on this loaded machine the sampler is sometimes not scheduled for a few hundred milliseconds)
    runs, cur, last_low = [], None, None
    for t, fr in samples:
        if fr > 2048:
            if cur is None:
                cur = [last_low if last_low is not None else t, t]
        else:
            if cur is not None:
                runs.append([cur[0], t])
                cur = None
            last_low = t
    if cur is not None:
        runs.append([cur[0], samples[-1][0]])
    dur = sorted(((b - a) * 1000 for a, b in runs), reverse=True)
    gaps = [(b - a) for a, b in zip([s[0] for s in samples], [s[0] for s in samples[1:]])]
    report = {"gpu": g, "samples": len(samples), "sample_interval_ms_median": round(1000 * sorted(gaps)[len(gaps) // 2], 3),
              "sample_interval_ms_max": round(1000 * max(gaps), 1),
              "stretches_over_2GB_free": len(runs), "longest_ms": [round(x, 1) for x in dur[:12]],
              "min_free_mb": round(min(f for _, f in samples)), "max_free_mb": round(max(f for _, f in samples)),
              "results": results}
    ok = (not dur or dur[0] < 100) and all(v.get("lent_after") is None and v.get("free_after_mb", 9e9) <= 1100 for v in results.values()) \
        and all(results["real"]["outputs"].values())
    report["pass"] = bool(ok)
    (scratch / "gpu_hold_test.json").write_text(json.dumps(report, indent=1))
    say(json.dumps(report))


if __name__ == "__main__":
    main()
