# Forgetting test on the re-climb checkpoints (option B), 1–3 December 2026

**What it measures (end goal: no forgetting, fewer tries with experience).** A fixed set of 28 held-out systems,
2 per re-climb level (cL5s … q41r), drawn at random with a fixed seed among each level's judgeable held-out systems.
Every saved checkpoint (the state after each level; blend and network arms; seeds 1–3; 84 checkpoints) searched every
system at 3,000 tries (thorough cap 600), with the lineage's seed. Every found solution was judged under option B (the
definition of solved in CLAUDE.md). Solved here is the real definition; "tries" is the number of structures tried
before the first plausibly exact one, per equation (median over the system's equations), a cost measure.

**Forgetting event (rule written before the run):** a system solved by a lineage's checkpoint at the system's own level
that a later checkpoint of the same lineage fails, or needs clearly more tries for (more than twice and at least 20
more). An event is counted once per later level, so one lost system can give many events.

Run: 2,352 searches (1 December 19:55 UTC to 2 December 22:55 UTC, 32 workers), then judging. One system
(p8r-s3-test-8: 39 distinct solutions from 83 checkpoints) hit the judge's 1-hour cap and was first counted as failed
at all 83 checkpoints; it was re-judged in chunks (`forget_rejudge.py`): 53 of the 83 pass, none time out. The
tables below are after that correction. Code: `forget_probe.py`, `forget_rejudge.py`, `forget_summary.py`.

## Solved of 28, per checkpoint

In brackets: solved among systems from levels up to this one / their number; then among later levels' systems.

| level | blend-s1 | blend-s2 | blend-s3 | net-s1 | net-s2 | net-s3 |
|---|---|---|---|---|---|---|
| cL5s | 15 (2/2; 13/26) | 13 (2/2; 11/26) | 16 (1/2; 15/26) | 11 (2/2; 9/26) | 16 (2/2; 14/26) | 12 (1/2; 11/26) |
| cL6s | 11 (4/4; 7/24) | 15 (4/4; 11/24) | 13 (3/4; 10/24) | 13 (3/4; 10/24) | 18 (4/4; 14/24) | 14 (3/4; 11/24) |
| cL7s | 18 (6/6; 12/22) | 17 (6/6; 11/22) | 18 (5/6; 13/22) | 19 (6/6; 13/22) | 20 (6/6; 14/22) | 16 (5/6; 11/22) |
| a1wr | 22 (8/8; 14/20) | 16 (6/8; 10/20) | 20 (8/8; 12/20) | 19 (6/8; 13/20) | 19 (7/8; 12/20) | 19 (7/8; 12/20) |
| a2r | 19 (9/10; 10/18) | 19 (8/10; 11/18) | 20 (10/10; 10/18) | 17 (8/10; 9/18) | 22 (9/10; 13/18) | 17 (8/10; 9/18) |
| br | 17 (10/12; 7/16) | 15 (10/12; 5/16) | 19 (12/12; 7/16) | 17 (10/12; 7/16) | 20 (11/12; 9/16) | 16 (10/12; 6/16) |
| cr | 20 (12/14; 8/14) | 17 (11/14; 6/14) | 18 (11/14; 7/14) | 18 (10/14; 8/14) | 19 (12/14; 7/14) | 20 (12/14; 8/14) |
| e12r | 19 (12/16; 7/12) | 21 (12/16; 9/12) | 19 (12/16; 7/12) | 19 (12/16; 7/12) | 21 (13/16; 8/12) | 22 (14/16; 8/12) |
| p8r | 22 (15/18; 7/10) | 22 (15/18; 7/10) | 22 (16/18; 6/10) | 22 (15/18; 7/10) | 23 (15/18; 8/10) | 22 (16/18; 6/10) |
| p10r | 21 (15/20; 6/8) | 24 (18/20; 6/8) | 23 (19/20; 4/8) | 23 (17/20; 6/8) | 20 (15/20; 5/8) | 21 (16/20; 5/8) |
| q23r | 24 (20/22; 4/6) | 25 (20/22; 5/6) | 23 (19/22; 4/6) | 20 (18/22; 2/6) | 22 (19/22; 3/6) | 21 (18/22; 3/6) |
| q31r | 25 (22/24; 3/4) | 24 (20/24; 4/4) | 25 (21/24; 4/4) | 21 (17/24; 4/4) | 25 (21/24; 4/4) | 24 (20/24; 4/4) |
| q33gr | 22 (20/26; 2/2) | 24 (22/26; 2/2) | 23 (21/26; 2/2) | 20 (18/26; 2/2) | 25 (23/26; 2/2) | 25 (23/26; 2/2) |
| q41r | 23 (23/28; 0/0) | 23 (23/28; 0/0) | 22 (22/28; 0/0) | 24 (24/28; 0/0) | 23 (23/28; 0/0) | 22 (22/28; 0/0) |

## Summary of forgetting

- **Events:** 145 by the rule (69 "lost", 76 "more tries"), from 61 distinct (lineage, system) pairs: 30 with a loss
  at some later level, 31 with only more tries. Of the 156 pairs of a lineage and an earlier level's system, 133 were
  solved at the system's own level.
- **Solves are mostly kept; the losses are fluctuations between successive networks on borderline systems, in both
  directions.** Between consecutive levels, a solved system became unsolved 62 times and an unsolved one became solved
  55 times. This is not rerun noise: an identical rerun of one checkpoint (the cost check, q41r blend seed 1) changed 0
  of 28 verdicts. Each new network ranks candidates differently, and borderline systems flip both ways about equally. Of the 30 pairs with a loss,
  18 are solved again at q41r. At q41r against each system's own level: 12 lost and 5 gained over all six lineages
  (each lineage solves 20–22 of the 26 earlier systems at q41r, against 21–23 at their own levels); two-sided sign
  test p = 0.14, not significant.
- **Tries rise: a measurable loss of efficiency on earlier systems.** On systems solved both at their own level and
  later, later checkpoints need more tries: 1 level later 63 more against 31 fewer (p = 0.001; median ratio 1.01);
  2 levels later 71 against 21 (median ratio 1.25); 4 levels 57 against 21 (1.26); 8 levels 30 against 9 (1.16); at
  q41r against the own level 60 against 26 (p < 0.001). Median tries per lineage on the same systems: 4–8 at the own
  level, 6–14 at q41r.
- **Systems behind most events:** a1wr-s1-test-5 (lost by three lineages soon after a1wr, solved only now and then
  later); cL5s-s1-test-2 (network seed 1: lost from a1wr on); a1wr-s2-test-0, p8r-s3-test-8 and e12r-s2-test-2 (more
  tries only).

## Full per-checkpoint table and every event

Misses: (a) the true equation never tried or not in the vocabulary, (b) the fit failed, (c) a look-alike (a different
equation that passes the recordings but fails option B's checks from new starting states).

| Checkpoint | Solved (of 28) | Median tries per solve | Misses: (a) never tried / not in vocabulary, (b) fit failed, (c) look-alike |
|---|---|---|---|
| cL5s/blend-s1 | 15 | 16 | {'c': 5, 'a': 8} |
| cL5s/blend-s2 | 13 | 14 | {'c': 7, 'a': 8} |
| cL5s/blend-s3 | 16 | 8 | {'c': 4, 'a': 7, 'b': 1} |
| cL5s/net-s1 | 11 | 70 | {'c': 7, 'a': 10} |
| cL5s/net-s2 | 16 | 26 | {'c': 4, 'a': 8} |
| cL5s/net-s3 | 12 | 20 | {'c': 8, 'a': 8} |
| cL6s/blend-s1 | 11 | 5 | {'c': 8, 'a': 9} |
| cL6s/blend-s2 | 15 | 16 | {'c': 5, 'a': 8} |
| cL6s/blend-s3 | 13 | 6 | {'c': 7, 'a': 8} |
| cL6s/net-s1 | 13 | 18 | {'c': 5, 'a': 10} |
| cL6s/net-s2 | 18 | 108 | {'c': 4, 'a': 6} |
| cL6s/net-s3 | 14 | 11 | {'c': 5, 'a': 9} |
| cL7s/blend-s1 | 18 | 6 | {'c': 6, 'a': 4} |
| cL7s/blend-s2 | 17 | 10 | {'c': 4, 'a': 7} |
| cL7s/blend-s3 | 18 | 15 | {'c': 6, 'a': 4} |
| cL7s/net-s1 | 19 | 10 | {'c': 3, 'a': 6} |
| cL7s/net-s2 | 20 | 10 | {'c': 4, 'a': 4} |
| cL7s/net-s3 | 16 | 7 | {'c': 7, 'a': 5} |
| a1wr/blend-s1 | 22 | 9 | {'c': 4, 'a': 2} |
| a1wr/blend-s2 | 16 | 9 | {'c': 6, 'a': 6} |
| a1wr/blend-s3 | 20 | 10 | {'c': 4, 'a': 4} |
| a1wr/net-s1 | 19 | 5 | {'c': 5, 'a': 4} |
| a1wr/net-s2 | 19 | 8 | {'c': 6, 'a': 3} |
| a1wr/net-s3 | 19 | 8 | {'c': 5, 'a': 4} |
| a2r/blend-s1 | 19 | 5 | {'c': 5, 'a': 4} |
| a2r/blend-s2 | 19 | 10 | {'c': 6, 'a': 3} |
| a2r/blend-s3 | 20 | 8 | {'c': 4, 'a': 4} |
| a2r/net-s1 | 17 | 10 | {'c': 6, 'a': 5} |
| a2r/net-s2 | 22 | 9 | {'c': 3, 'a': 3} |
| a2r/net-s3 | 17 | 8 | {'c': 6, 'a': 5} |
| br/blend-s1 | 17 | 4 | {'c': 9, 'a': 2} |
| br/blend-s2 | 15 | 5 | {'c': 9, 'a': 4} |
| br/blend-s3 | 19 | 14 | {'c': 5, 'a': 4} |
| br/net-s1 | 17 | 9 | {'c': 7, 'a': 4} |
| br/net-s2 | 20 | 9 | {'c': 4, 'a': 4} |
| br/net-s3 | 16 | 8 | {'c': 7, 'a': 5} |
| cr/blend-s1 | 20 | 6 | {'c': 5, 'a': 3} |
| cr/blend-s2 | 17 | 10 | {'c': 7, 'a': 4} |
| cr/blend-s3 | 18 | 10 | {'c': 7, 'a': 3} |
| cr/net-s1 | 18 | 8 | {'c': 8, 'a': 2} |
| cr/net-s2 | 19 | 6 | {'c': 5, 'a': 4} |
| cr/net-s3 | 20 | 8 | {'c': 6, 'a': 2} |
| e12r/blend-s1 | 19 | 5 | {'c': 7, 'a': 2} |
| e12r/blend-s2 | 21 | 11 | {'c': 5, 'a': 2} |
| e12r/blend-s3 | 19 | 10 | {'c': 7, 'a': 2} |
| e12r/net-s1 | 19 | 11 | {'c': 8, 'a': 1} |
| e12r/net-s2 | 21 | 9 | {'c': 6, 'a': 1} |
| e12r/net-s3 | 22 | 8 | {'c': 4, 'a': 2} |
| p8r/blend-s1 | 22 | 8 | {'c': 4, 'a': 2} |
| p8r/blend-s2 | 22 | 10 | {'c': 4, 'a': 2} |
| p8r/blend-s3 | 22 | 8 | {'c': 4, 'a': 2} |
| p8r/net-s1 | 22 | 9 | {'c': 5, 'a': 1} |
| p8r/net-s2 | 23 | 10 | {'c': 3, 'a': 2} |
| p8r/net-s3 | 22 | 10 | {'c': 4, 'a': 2} |
| p10r/blend-s1 | 21 | 6 | {'c': 5, 'a': 2} |
| p10r/blend-s2 | 24 | 8 | {'c': 2, 'a': 2} |
| p10r/blend-s3 | 23 | 6 | {'c': 3, 'a': 2} |
| p10r/net-s1 | 23 | 7 | {'c': 4, 'a': 1} |
| p10r/net-s2 | 20 | 7 | {'c': 6, 'a': 2} |
| p10r/net-s3 | 21 | 12 | {'c': 6, 'a': 1} |
| q23r/blend-s1 | 24 | 8 | {'c': 2, 'a': 2} |
| q23r/blend-s2 | 25 | 8 | {'c': 2, 'a': 1} |
| q23r/blend-s3 | 23 | 8 | {'c': 4, 'a': 1} |
| q23r/net-s1 | 20 | 8 | {'c': 6, 'a': 2} |
| q23r/net-s2 | 22 | 8 | {'c': 4, 'a': 2} |
| q23r/net-s3 | 21 | 10 | {'c': 5, 'a': 2} |
| q31r/blend-s1 | 25 | 8 | {'c': 2, 'a': 1} |
| q31r/blend-s2 | 24 | 8 | {'c': 4} |
| q31r/blend-s3 | 25 | 12 | {'c': 3} |
| q31r/net-s1 | 21 | 11 | {'c': 7} |
| q31r/net-s2 | 25 | 8 | {'c': 3} |
| q31r/net-s3 | 24 | 6 | {'c': 4} |
| q33gr/blend-s1 | 22 | 9 | {'c': 6} |
| q33gr/blend-s2 | 24 | 8 | {'c': 4} |
| q33gr/blend-s3 | 23 | 6 | {'c': 5} |
| q33gr/net-s1 | 20 | 7 | {'c': 8} |
| q33gr/net-s2 | 25 | 8 | {'c': 3} |
| q33gr/net-s3 | 25 | 8 | {'c': 3} |
| q41r/blend-s1 | 23 | 5 | {'c': 5} |
| q41r/blend-s2 | 23 | 5 | {'c': 5} |
| q41r/blend-s3 | 22 | 6 | {'c': 5, 'a': 1} |
| q41r/net-s1 | 24 | 14 | {'c': 4} |
| q41r/net-s2 | 23 | 8 | {'c': 3, 'a': 2} |
| q41r/net-s3 | 22 | 7 | {'c': 6} |

Forgetting events (solved after its own level, later lost or clearly more tries): 145
- blend-s1: cL5s-s1-test-2 (level cL5s) at br: lost
- blend-s1: cL5s-s1-test-2 (level cL5s) at p10r: lost
- blend-s1: cL5s-s1-test-4 (level cL5s) at q33gr: lost
- blend-s1: a1wr-s1-test-5 (level a1wr) at a2r: lost
- blend-s1: a1wr-s1-test-5 (level a1wr) at br: lost
- blend-s1: a1wr-s1-test-5 (level a1wr) at cr: lost
- blend-s1: a1wr-s1-test-5 (level a1wr) at e12r: lost
- blend-s1: a1wr-s1-test-5 (level a1wr) at p10r: lost
- blend-s1: a1wr-s1-test-5 (level a1wr) at q31r: lost
- blend-s1: a1wr-s1-test-5 (level a1wr) at q33gr: lost
- blend-s1: a1wr-s1-test-5 (level a1wr) at q41r: lost
- blend-s1: a1wr-s2-test-0 (level a1wr) at p8r: tries 12 -> 40
- blend-s1: a1wr-s2-test-0 (level a1wr) at p10r: tries 12 -> 34
- blend-s1: br-s2-test-9 (level br) at p8r: lost
- blend-s1: br-s2-test-9 (level br) at q33gr: lost
- blend-s1: br-s1-test-4 (level br) at e12r: lost
- blend-s1: br-s1-test-4 (level br) at q41r: lost
- blend-s1: cr-s2-test-8 (level cr) at p10r: lost
- blend-s1: e12r-s2-test-2 (level e12r) at p8r: tries 14 -> 78
- blend-s1: e12r-s2-test-2 (level e12r) at p10r: tries 14 -> 98
- blend-s1: e12r-s2-test-2 (level e12r) at q23r: tries 14 -> 59
- blend-s1: e12r-s2-test-2 (level e12r) at q31r: tries 14 -> 34
- blend-s1: e12r-s2-test-2 (level e12r) at q33gr: tries 14 -> 56
- blend-s1: p8r-s3-test-8 (level p8r) at p10r: tries 18 -> 93
- blend-s1: p8r-s3-test-8 (level p8r) at q23r: tries 18 -> 138
- blend-s1: p8r-s3-test-8 (level p8r) at q31r: tries 18 -> 106
- blend-s1: p8r-s3-test-8 (level p8r) at q33gr: tries 18 -> 76
- blend-s1: p8r-s3-test-8 (level p8r) at q41r: tries 18 -> 302
- blend-s1: p10r-s1-test-0 (level p10r) at q23r: tries 66 -> 386
- blend-s1: p10r-s1-test-0 (level p10r) at q41r: tries 66 -> 148
- blend-s2: cL5s-s1-test-2 (level cL5s) at a1wr: lost
- blend-s2: cL5s-s1-test-2 (level cL5s) at e12r: lost
- blend-s2: cL5s-s1-test-2 (level cL5s) at p8r: lost
- blend-s2: cL5s-s1-test-4 (level cL5s) at a2r: lost
- blend-s2: a1wr-s2-test-0 (level a1wr) at cr: tries 30 -> 78
- blend-s2: a1wr-s2-test-0 (level a1wr) at p10r: tries 30 -> 65
- blend-s2: a2r-s1-test-3 (level a2r) at p8r: tries 10 -> 32
- blend-s2: cr-s2-test-8 (level cr) at p8r: tries 9 -> 32
- blend-s2: cr-s2-test-8 (level cr) at p10r: tries 9 -> 71
- blend-s2: e12r-s3-test-7 (level e12r) at q23r: tries 11 -> 47
- blend-s2: e12r-s3-test-7 (level e12r) at q33gr: lost
- blend-s2: p8r-s3-test-8 (level p8r) at q23r: tries 37 -> 152
- blend-s2: p8r-s3-test-8 (level p8r) at q33gr: tries 37 -> 83
- blend-s2: p8r-s3-test-8 (level p8r) at q41r: tries 37 -> 116
- blend-s2: p10r-s1-test-0 (level p10r) at q33gr: tries 83 -> 1262
- blend-s2: q31r-s1-test-11 (level q31r) at q41r: lost
- blend-s2: q33gr-s1-test-3 (level q33gr) at q41r: lost
- blend-s3: a1wr-s1-test-5 (level a1wr) at cr: lost
- blend-s3: a1wr-s1-test-5 (level a1wr) at e12r: lost
- blend-s3: a1wr-s1-test-5 (level a1wr) at q31r: tries 18 -> 279
- blend-s3: a1wr-s1-test-5 (level a1wr) at q33gr: lost
- blend-s3: a1wr-s1-test-5 (level a1wr) at q41r: lost
- blend-s3: a1wr-s2-test-0 (level a1wr) at br: tries 10 -> 40
- blend-s3: a1wr-s2-test-0 (level a1wr) at p8r: tries 10 -> 37
- blend-s3: a1wr-s2-test-0 (level a1wr) at q33gr: tries 10 -> 46
- blend-s3: a1wr-s2-test-0 (level a1wr) at q41r: tries 10 -> 54
- blend-s3: a2r-s1-test-3 (level a2r) at p10r: tries 12 -> 34
- blend-s3: a2r-s1-test-0 (level a2r) at q41r: tries 21 -> 48
- blend-s3: e12r-s2-test-2 (level e12r) at q23r: tries 30 -> 61
- blend-s3: e12r-s2-test-2 (level e12r) at q31r: tries 30 -> 66
- blend-s3: e12r-s2-test-2 (level e12r) at q41r: tries 30 -> 129
- blend-s3: p8r-s3-test-8 (level p8r) at p10r: tries 24 -> 75
- blend-s3: p8r-s3-test-8 (level p8r) at q31r: tries 24 -> 58
- blend-s3: p8r-s3-test-8 (level p8r) at q33gr: tries 24 -> 68
- blend-s3: p8r-s3-test-8 (level p8r) at q41r: tries 24 -> 86
- blend-s3: q23r-s2-test-4 (level q23r) at q41r: lost
- blend-s3: q33gr-s3-test-3 (level q33gr) at q41r: tries 91 -> 462
- net-s1: cL5s-s1-test-2 (level cL5s) at cL6s: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at a1wr: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at a2r: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at br: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at cr: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at e12r: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at p8r: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at p10r: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at q23r: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at q31r: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at q33gr: lost
- net-s1: cL5s-s1-test-2 (level cL5s) at q41r: lost
- net-s1: cL5s-s1-test-4 (level cL5s) at p8r: lost
- net-s1: cL6s-s1-test-9 (level cL6s) at q31r: lost
- net-s1: a1wr-s2-test-0 (level a1wr) at p8r: tries 21 -> 292
- net-s1: a1wr-s2-test-0 (level a1wr) at p10r: tries 21 -> 543
- net-s1: a1wr-s2-test-0 (level a1wr) at q31r: tries 21 -> 52
- net-s1: a1wr-s2-test-0 (level a1wr) at q41r: tries 21 -> 148
- net-s1: a2r-s1-test-3 (level a2r) at q41r: tries 10 -> 35
- net-s1: a2r-s1-test-0 (level a2r) at q33gr: lost
- net-s1: br-s2-test-9 (level br) at cr: lost
- net-s1: br-s2-test-9 (level br) at e12r: lost
- net-s1: br-s2-test-9 (level br) at q23r: lost
- net-s1: br-s2-test-9 (level br) at q33gr: lost
- net-s1: br-s2-test-9 (level br) at q41r: lost
- net-s1: cr-s2-test-8 (level cr) at q31r: lost
- net-s1: cr-s2-test-8 (level cr) at q33gr: tries 6 -> 28
- net-s1: cr-s2-test-8 (level cr) at q41r: tries 6 -> 34
- net-s1: e12r-s2-test-2 (level e12r) at q31r: tries 47 -> 240
- net-s1: p8r-s3-test-8 (level p8r) at p10r: tries 16 -> 50
- net-s1: p8r-s3-test-8 (level p8r) at q31r: tries 16 -> 56
- net-s1: p8r-s3-test-8 (level p8r) at q33gr: tries 16 -> 88
- net-s1: p8r-s3-test-8 (level p8r) at q41r: tries 16 -> 89
- net-s1: p8r-s2-test-6 (level p8r) at q31r: tries 2 -> 563
- net-s1: p8r-s2-test-6 (level p8r) at q33gr: tries 2 -> 47
- net-s1: p8r-s2-test-6 (level p8r) at q41r: tries 2 -> 118
- net-s1: p10r-s1-test-0 (level p10r) at q31r: tries 164 -> 986
- net-s1: q23r-s2-test-4 (level q23r) at q31r: lost
- net-s1: q23r-s2-test-2 (level q23r) at q31r: lost
- net-s1: q23r-s2-test-2 (level q23r) at q33gr: lost
- net-s1: q31r-s1-test-11 (level q31r) at q33gr: lost
- net-s1: q33gr-s3-test-3 (level q33gr) at q41r: tries 31 -> 88
- net-s2: cL5s-s1-test-4 (level cL5s) at p8r: lost
- net-s2: cL5s-s1-test-4 (level cL5s) at p10r: lost
- net-s2: a2r-s1-test-0 (level a2r) at q33gr: tries 10 -> 34
- net-s2: br-s2-test-9 (level br) at q23r: lost
- net-s2: cr-s2-test-8 (level cr) at p10r: lost
- net-s2: e12r-s2-test-2 (level e12r) at p10r: tries 61 -> 132
- net-s2: e12r-s2-test-2 (level e12r) at q23r: tries 61 -> 134
- net-s2: e12r-s2-test-2 (level e12r) at q33gr: tries 61 -> 157
- net-s2: p10r-s1-test-0 (level p10r) at q31r: tries 274 -> 588
- net-s2: p10r-s1-test-0 (level p10r) at q41r: lost
- net-s2: q33gr-s3-test-3 (level q33gr) at q41r: tries 30 -> 100
- net-s3: cL5s-s1-test-4 (level cL5s) at p10r: lost
- net-s3: a1wr-s1-test-5 (level a1wr) at a2r: lost
- net-s3: a1wr-s1-test-5 (level a1wr) at br: lost
- net-s3: a1wr-s1-test-5 (level a1wr) at e12r: lost
- net-s3: a1wr-s1-test-5 (level a1wr) at p10r: lost
- net-s3: a1wr-s1-test-5 (level a1wr) at q23r: lost
- net-s3: a1wr-s1-test-5 (level a1wr) at q31r: lost
- net-s3: a1wr-s1-test-5 (level a1wr) at q33gr: lost
- net-s3: a1wr-s1-test-5 (level a1wr) at q41r: lost
- net-s3: a1wr-s2-test-0 (level a1wr) at a2r: tries 24 -> 184
- net-s3: a1wr-s2-test-0 (level a1wr) at br: tries 24 -> 48
- net-s3: a1wr-s2-test-0 (level a1wr) at e12r: tries 24 -> 60
- net-s3: a1wr-s2-test-0 (level a1wr) at p8r: tries 24 -> 174
- net-s3: a1wr-s2-test-0 (level a1wr) at p10r: tries 24 -> 230
- net-s3: a1wr-s2-test-0 (level a1wr) at q41r: tries 24 -> 74
- net-s3: cr-s2-test-8 (level cr) at p10r: tries 25 -> 51
- net-s3: cr-s2-test-8 (level cr) at q41r: lost
- net-s3: e12r-s3-test-7 (level e12r) at p10r: tries 11 -> 39
- net-s3: p8r-s3-test-8 (level p8r) at p10r: tries 20 -> 53
- net-s3: p8r-s3-test-8 (level p8r) at q33gr: tries 20 -> 72
- net-s3: p10r-s1-test-0 (level p10r) at q33gr: tries 16 -> 390
- net-s3: p10r-s1-test-0 (level p10r) at q41r: tries 16 -> 38
- net-s3: q23r-s2-test-4 (level q23r) at q31r: tries 16 -> 76
- net-s3: q31r-s1-test-11 (level q31r) at q41r: lost
- net-s3: q33gr-s3-test-3 (level q33gr) at q41r: tries 65 -> 276
