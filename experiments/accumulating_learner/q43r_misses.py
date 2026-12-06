"""q43r misses (owner, 1 Dec: log for every miss whether the true equation was tried; look-alikes as same terms or
different terms). Reads each lineage's r<round>_misses.json; prints counts per arm and round, seeds pooled: systems
missed by class, equations never tried (with whether the true structure was in the system's vocabulary), equations
tried whose fit failed, look-alikes with different terms and with the same terms, and clock-stopped anomalies.
Usage: q43r_misses.py"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("G2H_RUN", "ladder")
import ladder as LD                                              # noqa: E402

RUNG = "q43r"
ARMS = ("blend", "net", "fresh", "hind", "match")


def main():
    print("| Arm | Round | Seeds | Systems missed | Never-tried equations (true structure in vocabulary) | "
          "Fit failed | Look-alikes, different terms | Look-alikes, same terms | Clock anomalies |")
    print("|---|---|---|---|---|---|---|---|---|")
    total = Counter()
    for arm in ARMS:
        for rnd in (1, 2, 3):
            sys_c, eq_c, seeds = Counter(), Counter(), 0
            for s in LD.SEEDS:
                p = LD.OUT / RUNG / f"{arm}-s{s}" / f"r{rnd}_misses.json"
                if not p.exists():
                    continue
                seeds += 1
                for m in json.loads(p.read_text()):
                    sys_c[m["class"]] += 1
                    for q in m.get("equations", []):
                        if q["class"].startswith("a"):
                            eq_c["never"] += 1
                            eq_c["never_in_vocab"] += bool((q.get("truth") or {}).get("in_vocab"))
                        elif q["class"].startswith("b"):
                            eq_c["fit"] += 1
                        elif q["class"].startswith("anomaly"):
                            eq_c["clock"] += 1
            if not seeds:
                continue
            look_diff = sum(v for k, v in sys_c.items() if k == "c: look-alike, different terms")
            look_same = sum(v for k, v in sys_c.items() if k.startswith("c: look-alike, same terms"))
            print(f"| {arm} | {rnd} | {seeds} | {sum(sys_c.values())} | {eq_c['never']} ({eq_c['never_in_vocab']}) | "
                  f"{eq_c['fit']} | {look_diff} | {look_same} | {eq_c['clock']} |")
            total.update({"missed": sum(sys_c.values()), "never": eq_c["never"], "fit": eq_c["fit"],
                          "look_diff": look_diff, "look_same": look_same, "clock": eq_c["clock"]})
    print(f"\nAll arms and rounds: systems missed {total['missed']}; never-tried equations {total['never']}; fit failed "
          f"{total['fit']}; look-alikes with different terms {total['look_diff']}, same terms {total['look_same']}; "
          f"clock anomalies {total['clock']}")


if __name__ == "__main__":
    main()
