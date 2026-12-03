"""q43r's timeline (owner, 3 Dec): the stages with their estimates (hours) and their start and end times, kept in
g2h/q43r_timeline.json for the status page. The launcher marks the stages it runs; the ladder's internal stages
(round 1 learning, held-out tests, Reanalyse; rounds 2-3) are read from file times by q43r_status.py.
Usage: q43r_timeline.py init '<json list of [name, estimate_h]>' | q43r_timeline.py <stage name> start|end"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

P = Path("/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h/q43r_timeline.json")


def main():
    if sys.argv[1] == "init":
        stages = [{"name": n, "estimate_h": float(h), "start": None, "end": None} for n, h in json.loads(sys.argv[2])]
        old = {s["name"]: s for s in (json.loads(P.read_text()) if P.exists() else [])}
        for s in stages:                                  # keep marks already set
            if s["name"] in old:
                s["start"], s["end"] = old[s["name"]]["start"], old[s["name"]]["end"]
        P.write_text(json.dumps(stages, indent=1))
        return
    name, what = sys.argv[1], sys.argv[2]
    stages = json.loads(P.read_text())
    st = next(s for s in stages if s["name"] == name)
    st[what] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    P.write_text(json.dumps(stages, indent=1))


if __name__ == "__main__":
    main()
