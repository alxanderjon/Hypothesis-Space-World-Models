"""The restart in the islands test (owner, 17 Dec 2026), from saved results only; prints counts only.
Per equation: how many different answers the 5 islands gave, in version b (no restart) and c (restart). Restarted islands:
did they end on the same answer as the island they were copied from? The same pairs of islands in b (same random streams,
no restart) are the baseline. Whether the restart did what it was meant to do (weak islands, moved onto a strong island's
best partial equation, should find an exact answer and the true structure more often): each restarted island against the
same island in b. The true structures are used only to count, never to choose.
Usage: islands_restart.py"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import islands_compare as IC                                     # noqa: E402


def truths():
    import islands as ISL                                        # held-out records (counts only are printed)
    return {(a, s, r["id"]): [tuple(sorted(ISL.truth_of(r, i))) for i in range(len(r["structure"]))]
            for a, s, r in ISL.held_out()}


def main():
    T = truths()
    B, C = IC.results("b"), IC.results("c")
    dist_b, dist_c, cmp_ = Counter(), Counter(), Counter()
    n_eq = with_restart = 0
    same_src = diff_src = none_after = 0
    base_same = base_diff = base_none = 0
    paired = Counter()
    for key in sorted(C):
        for i, isl_c in C[key].items():
            isl_b = B[key][i]
            n_eq += 1
            nb = len({tuple(x["solution"]) for x in isl_b if x["solution"]})
            nc = len({tuple(x["solution"]) for x in isl_c if x["solution"]})
            dist_b[nb] += 1
            dist_c[nc] += 1
            cmp_["c fewer" if nc < nb else "c more" if nc > nb else "same"] += 1
            if any(x["restarts"] for x in isl_c):
                with_restart += 1
            bj = {x["j"]: x for x in isl_b}
            cj = {x["j"]: x for x in isl_c}
            truth = T[key][i]
            for x in isl_c:
                if not x["restarts"]:
                    continue
                src = x["restarts"][-1]["from_island"]
                mine, theirs = x["solution"], cj[src]["solution"]
                if mine is None:
                    none_after += 1
                elif theirs is not None and tuple(mine) == tuple(theirs):
                    same_src += 1
                else:
                    diff_src += 1
                b_mine, b_theirs = bj[x["j"]]["solution"], bj[src]["solution"]
                if b_mine is None:
                    base_none += 1
                elif b_theirs is not None and tuple(b_mine) == tuple(b_theirs):
                    base_same += 1
                else:
                    base_diff += 1
                y = bj[x["j"]]
                paired["restarted islands"] += 1
                paired["answer, with restart (c)"] += mine is not None
                paired["answer, same island without restart (b)"] += y["solution"] is not None
                paired["answer is the true structure, c"] += mine is not None and tuple(mine) == truth
                paired["answer is the true structure, b"] += y["solution"] is not None and tuple(y["solution"]) == truth
                paired["true structure evaluated, c"] += bool(x["true_tried"])
                paired["true structure evaluated, b"] += bool(y["true_tried"])
                paired["tries used, c"] += x["tries"]
                paired["tries used, b"] += y["tries"]
    # equations where c restarted at least once: variety, and whether any island's answer is the true structure
    rb, rc, eq_true = Counter(), Counter(), Counter()
    for key in sorted(C):
        for i, isl_c in C[key].items():
            isl_b = B[key][i]
            truth = T[key][i]
            tb = any(x["solution"] and tuple(x["solution"]) == truth for x in isl_b)
            tc = any(x["solution"] and tuple(x["solution"]) == truth for x in isl_c)
            eq_true[("all", "both" if tb and tc else "b only" if tb else "c only" if tc else "neither")] += 1
            if any(x["restarts"] for x in isl_c):
                rb[len({tuple(x["solution"]) for x in isl_b if x["solution"]})] += 1
                rc[len({tuple(x["solution"]) for x in isl_c if x["solution"]})] += 1
                eq_true[("restarted", "both" if tb and tc else "b only" if tb else "c only" if tc else "neither")] += 1
    print(f"equations: {n_eq}; with at least one restart in c: {with_restart}")
    print("   in the equations with a restart, different answers: b " + ", ".join(f"{k}: {rb[k]}" for k in sorted(rb))
          + "; c " + ", ".join(f"{k}: {rc[k]}" for k in sorted(rc)))
    for scope in ("all", "restarted"):
        print(f"   some island's answer is the true structure ({scope} equations): "
              + ", ".join(f"{w} {eq_true[(scope, w)]}" for w in ("both", "b only", "c only", "neither")))
    print("different answers per equation (0 = no island answered):")
    print("   b: " + ", ".join(f"{k}: {dist_b[k]}" for k in sorted(dist_b)))
    print("   c: " + ", ".join(f"{k}: {dist_c[k]}" for k in sorted(dist_c)))
    mean = lambda d: sum(k * n for k, n in d.items()) / sum(d.values())
    print(f"   mean: b {mean(dist_b):.2f}, c {mean(dist_c):.2f}; per equation c against b: {dict(cmp_)}")
    tot = same_src + diff_src + none_after
    print(f"restarted islands (last restart's source): {tot}; ended on the same answer as the source island {same_src}, "
          f"a different answer {diff_src}, no answer {none_after}")
    print(f"   the same island pairs in b (no restart): same answer {base_same}, different {base_diff}, no answer {base_none}")
    print("restarted islands against the same island in b (same random stream, no restart):")
    for k, v in paired.items():
        print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
