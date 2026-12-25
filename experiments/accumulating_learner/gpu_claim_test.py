"""Short test of the GPU claim (owner, 25 Dec 2026: "If you find a gpu open and you get on it first claim it and
reserve it so that we dont get booted off a gpu that we were at first"). Needs one free GPU for A and B; a minute or two.
  A. claim_gpu on a free GPU reserves all but 1.5 GB at once (nvidia-smi shows it held by this process).
  B. Lineage.train_phase end to end with the real training job on 200 real practice examples (10 updates): the job
     claims the GPU before its examples file is written, waits for the file, trains, and the log names the claim.
  C. A training whose GPU is taken (a stand-in job that fails with "CUDA out of memory" the first time) is retried on
     the next free GPU and then succeeds; the files are cleaned up.
Usage: gpu_claim_test.py <a practice chunk file of real examples>"""
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
CALLS = Path(tempfile.gettempdir()) / "gpu_claim_test_calls.txt"


def flaky_job(args):
    """The real training job, except that its first call fails as if another job had taken the GPU."""
    import ladder as LD
    n = int(CALLS.read_text()) if CALLS.exists() else 0
    CALLS.write_text(str(n + 1))
    if n == 0:
        raise RuntimeError("CUDA out of memory. Tried to allocate 176.00 MiB (stand-in: another job took the GPU)")
    return LD.train_net_job(args)


def used_by_me_mb(pid):
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(m) for p, m in (l.split(",") for l in out.strip().splitlines() if l.strip()) if int(p) == pid)


def main():
    import os
    import ladder as LD
    import exam_ctrl as XC
    logs = []
    LD.log = lambda m: (logs.append(m), print("  log:", m[:200], flush=True))
    ok = {}
    gpus = XC.FreeGPUs(say=LD.log)
    # A
    def claim_here(g):
        got = LD.claim_gpu(g)
        time.sleep(3)
        return got, used_by_me_mb(os.getpid()), g
    (claimed, before), seen_mb, g = gpus.run(claim_here)
    ok["A"] = claimed > 8 and seen_mb > 0.9 * claimed * 1024
    print(f"A. claimed {claimed} GB on GPU {g} ({before} GB in use before); nvidia-smi shows {seen_mb} MB held by this "
          f"process -> {'ok' if ok['A'] else 'FAIL'}")
    # B and C: a minimal lineage
    ex = pickle.loads(Path(sys.argv[1]).read_bytes())[:200]
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")))

    class L:
        rung, name, dir = "claimtest", "net-s9", tmp
    lin = L()
    lin.gpus = gpus
    out = str(tmp / "learnB")
    LD.Lineage.train_phase(lin, ex, None, out, 10, "learnB", "test training (10 updates on 200 examples)")
    ok["B"] = Path(out + ".pt").exists() and any("claimed" in m and "at once" in m for m in logs) and not list(tmp.glob("*_examples.pkl*"))
    print(f"B. trained: {Path(out + '.pt').exists()}; claim logged: {any('claimed' in m for m in logs)}; examples files left: "
          f"{len(list(tmp.glob('*_examples.pkl*')))} -> {'ok' if ok['B'] else 'FAIL'}")
    # C
    LD.TRAIN_RETRY_WAIT = 5
    real = LD.train_net_job
    LD.train_net_job = flaky_job
    CALLS.unlink(missing_ok=True)
    out = str(tmp / "learnC")
    LD.Lineage.train_phase(lin, ex, None, out, 10, "learnC", "test training after a lost GPU")
    LD.train_net_job = real
    retried = any("could not keep its GPU" in m for m in logs)
    ok["C"] = retried and Path(out + ".pt").exists() and int(CALLS.read_text()) == 2 and not list(tmp.glob("*_examples.pkl*"))
    print(f"C. retried after the stand-in loss: {retried}; trained on the second try: {Path(out + '.pt').exists()} "
          f"(job calls {CALLS.read_text()}) -> {'ok' if ok['C'] else 'FAIL'}")
    CALLS.unlink(missing_ok=True)
    good = all(ok.values())
    print("PASS" if good else "FAIL")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
