"""After the rerun of q43r's clock-stopped first-search equations (3 Dec): drop the cached training examples of every
system with a rerun equation from the lineages that use that first search (blend's: blend, hindsight, matched;
network's; fresh's), so the ladder rebuilds them from the merged solutions. Other systems' examples stay cached.
Usage: q43r_prune_examples.py"""

import json
import pickle
from pathlib import Path

Q = Path("/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h/ladder/q43r")
USERS = {"blend": ("blend", "hind", "match"), "net": ("net",), "fresh": ("fresh",)}


def main():
    rows = [json.loads(l) for l in (Q / "rerun_capped.jsonl").read_text().splitlines()]
    for src in sorted({r["src"] for r in rows}):
        arm, s = src.split("-s")
        ids = {r["id"] for r in rows if r["src"] == src}
        for user in USERS[arm]:
            p = Q / f"{user}-s{s}" / "examples.pkl"
            if not p.exists():
                continue
            ex = pickle.loads(p.read_bytes())
            n = sum(1 for i in ids if i in ex)
            for i in ids:
                ex.pop(i, None)
            p.write_bytes(pickle.dumps(ex))
            print(f"{user}-s{s}: dropped cached examples of {n} systems with rerun equations; {len(ex)} kept")


if __name__ == "__main__":
    main()
