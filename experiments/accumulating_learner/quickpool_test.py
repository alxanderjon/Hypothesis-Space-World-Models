"""Short test of the quick-job pool (owner, 27 Dec 2026: library rebuilds and the examples of newly solved systems get a
small pool of their own, so they never wait behind searches). On two real solved training systems (reaction networks,
from a saved lineage state), with the main search pool replaced by one that fails if used:
  A. Lineage.rebuild_library computes the canonical forms and both library tables in the quick pool, and writes them.
  B. The examples of a solved system (the call learn() makes) are computed in the quick pool.
  C. Without a quick pool the old route (the search pool) is still used.
A minute or two; no search, no GPU. Usage: quickpool_test.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Forbidden:
    used = 0

    def submit(self, *a, **k):
        Forbidden.used += 1
        raise RuntimeError("the search pool was used for a quick job")


def main():
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import ladder as LD
    cont = LD.G2H / "exam_cont"
    st = json.loads((cont / "reactions_L1" / "net-s1.state.json").read_text())
    recs = {r["id"]: r for r in LD.C.records("train", "reactions_L1")}
    pick = [s for s in st["sols"] if s in recs][:2]
    lin = LD.Lineage.__new__(LD.Lineage)
    lin.rung, lin.name, lin.d = "quicktest", "net-s9", 4
    lin.dir = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")))
    lin.sols = {s: {int(e): v for e, v in st["sols"][s].items()} for s in pick}
    lin.recs = {s: recs[s] for s in pick}
    lin.canon, lin.tables = {}, {}
    lin.pool = Forbidden()
    ok = {}
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as quick:
        lin.quick_pool = quick
        LD.Lineage.rebuild_library(lin, "learnT")
        files = sorted(p.name for p in lin.dir.glob("library_learnT_d*.npy"))
        ok["A"] = files == ["library_learnT_d2.npy", "library_learnT_d4.npy"] and len(lin.canon) > 0 and Forbidden.used == 0
        print(f"A. rebuild_library in the quick pool: {len(lin.canon)} canonical forms, tables {files}; search pool used "
              f"{Forbidden.used} times -> {'ok' if ok['A'] else 'FAIL'}")
        s = pick[0]
        ex = lin.quick().submit(LD.examples_job, (lin.recs[s]["bursts"], [lin.sols[s].get(i) for i in range(len(lin.recs[s]["structure"]))],
                                                  LD.stable(s, "examples", sorted(lin.sols[s])))).result()
        ok["B"] = len(ex) > 0 and Forbidden.used == 0
        print(f"B. examples of a solved system in the quick pool: {len(ex)} examples; search pool used {Forbidden.used} "
              f"times -> {'ok' if ok['B'] else 'FAIL'}")
    lin.quick_pool = None
    ok["C"] = lin.quick() is lin.pool
    print(f"C. without a quick pool the search pool is used: {ok['C']} -> {'ok' if ok['C'] else 'FAIL'}")
    good = all(ok.values())
    print("PASS" if good else "FAIL")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
