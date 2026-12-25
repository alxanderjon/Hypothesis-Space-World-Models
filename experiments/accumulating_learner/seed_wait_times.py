"""One-time step of the 25 December restart (owner: practice slots "served strictly in the order lineages started
waiting"). The code that ran before this restart did not save when a batch began waiting, so this writes it for every
lineage that is in its learning step now (its round's search saved, its training not yet): the time its examples file
was written, which is when learn() turned to its practice problems. After the restart, dream_map reads it, and the slots,
held for the first 10 minutes, go in that order. Run only while the continued exam is stopped. Prints counts and times.
Usage: seed_wait_times.py [--dry]"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONT = (HERE.parents[1] / "outputs" / "accumulating_learner").resolve() / "g2h" / "exam_cont"


def main():
    dry = "--dry" in sys.argv
    rows = []
    for field in ("reactions_L1", "flows_L1"):
        for d in sorted((CONT / field).glob("*-s?")):
            rp = CONT / field / f"{d.name}.json"
            rec = json.loads(rp.read_text()) if rp.exists() else {"rounds": []}
            if rec.get("stopped"):
                continue
            rnd = 3 + len(rec.get("rounds", []))                 # the round in progress; its learning step is learn<rnd>
            tag = f"learn{rnd}"
            if not (d / f"r{rnd}_wake.json").exists() or (d / f"{tag}.pt").exists():
                continue
            since = (d / "examples.pkl").stat().st_mtime
            marker = d / f"{tag}_own_chunkwait.json"
            if since < (d / f"r{rnd}_wake.json").stat().st_mtime:   # still computing its new examples: not yet waiting
                if marker.exists() and "seeded" in json.loads(marker.read_text()):
                    marker.unlink()
                continue
            rows.append((since, f"{field}/{d.name}", tag, marker.exists()))
            if not dry and not marker.exists():
                marker.write_text(json.dumps({"since": since, "seeded": "25 Dec restart: examples.pkl time"}))
    for since, name, tag, had in sorted(rows):
        print(f"{name} {tag}: waiting since {time.strftime('%Y-%m-%d %H:%M', time.gmtime(since))} UTC"
              f"{' (already saved)' if had else ''}")
    print(f"{len(rows)} lineages in their learning step{' (dry run: nothing written)' if dry else ''}")


if __name__ == "__main__":
    main()
