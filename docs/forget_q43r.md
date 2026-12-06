# Forgetting test after q43r: the 28-system set on every arm's final checkpoint

Judged rows that hit the 1-hour cap (counted as failed; re-judge them if any): 0

| Checkpoint | Solved (of 28) | Median tries per solve | Misses: (a) never tried / not in vocabulary, (b) fit failed, (c) look-alike |
|---|---|---|---|
| q43r/blend-s1 | 24 | 11 | {'c': 4} |
| q43r/blend-s2 | 23 | 8 | {'c': 5} |
| q43r/blend-s3 | 23 | 6 | {'c': 5} |
| q43r/net-s1 | 21 | 10 | {'c': 7} |
| q43r/net-s2 | 22 | 8 | {'c': 5, 'a': 1} |
| q43r/net-s3 | 21 | 6 | {'c': 6, 'a': 1} |
| q43r/fresh-s1 | 26 | 14 | {'c': 2} |
| q43r/fresh-s2 | 23 | 10 | {'c': 4, 'a': 1} |
| q43r/fresh-s3 | 24 | 14 | {'c': 4} |
| q43r/hind-s1 | 24 | 19 | {'c': 4} |
| q43r/hind-s2 | 24 | 8 | {'c': 3, 'a': 1} |
| q43r/hind-s3 | 20 | 9 | {'c': 5, 'a': 3} |
| q43r/match-s1 | 25 | 6 | {'c': 2, 'a': 1} |
| q43r/match-s2 | 23 | 8 | {'c': 5} |
| q43r/match-s3 | 24 | 8 | {'c': 3, 'a': 1} |

Hindsight primary (b), hindsight solves at least as many as matched in every seed: does not hold (hindsight, matched per seed: {1: (24, 25), 2: (24, 23), 3: (20, 24)}); the mirror (matched at least as many in every seed): does not hold

Forgetting events at q43r (solved at the system's own level by the lineage, now lost or clearly more tries; hindsight and matched against blend's history): 71
- q43r/blend-s1: a2r-s1-test-3 (level a2r): tries 12 -> 40
- q43r/blend-s1: br-s2-test-9 (level br): lost
- q43r/blend-s1: e12r-s2-test-2 (level e12r): tries 14 -> 38
- q43r/blend-s1: p8r-s3-test-8 (level p8r): tries 18 -> 216
- q43r/blend-s2: cL5s-s1-test-4 (level cL5s): lost
- q43r/blend-s2: a1wr-s2-test-0 (level a1wr): tries 30 -> 63
- q43r/blend-s2: cr-s2-test-8 (level cr): tries 9 -> 45
- q43r/blend-s2: e12r-s3-test-7 (level e12r): lost
- q43r/blend-s2: p8r-s3-test-8 (level p8r): tries 37 -> 102
- q43r/blend-s2: p8r-s2-test-6 (level p8r): tries 2 -> 66
- q43r/blend-s2: q33gr-s1-test-3 (level q33gr): tries 8 -> 31
- q43r/blend-s3: a1wr-s1-test-5 (level a1wr): lost
- q43r/blend-s3: e12r-s2-test-2 (level e12r): tries 30 -> 65
- q43r/blend-s3: p8r-s3-test-8 (level p8r): tries 24 -> 118
- q43r/net-s1: cL5s-s1-test-2 (level cL5s): lost
- q43r/net-s1: cL6s-s1-test-9 (level cL6s): lost
- q43r/net-s1: a1wr-s2-test-0 (level a1wr): tries 21 -> 143
- q43r/net-s1: p8r-s3-test-8 (level p8r): tries 16 -> 38
- q43r/net-s1: q23r-s2-test-2 (level q23r): lost
- q43r/net-s1: q31r-s1-test-11 (level q31r): lost
- q43r/net-s1: q33gr-s1-test-3 (level q33gr): lost
- q43r/net-s2: cL5s-s1-test-2 (level cL5s): lost
- q43r/net-s2: p8r-s2-test-6 (level p8r): tries 2 -> 34
- q43r/net-s2: p10r-s1-test-0 (level p10r): lost
- q43r/net-s2: q33gr-s1-test-3 (level q33gr): lost
- q43r/net-s3: a1wr-s1-test-5 (level a1wr): lost
- q43r/net-s3: cr-s2-test-8 (level cr): lost
- q43r/net-s3: e12r-s3-test-7 (level e12r): lost
- q43r/net-s3: p8r-s3-test-8 (level p8r): tries 20 -> 212
- q43r/net-s3: q23r-s2-test-4 (level q23r): tries 16 -> 39
- q43r/net-s3: q31r-s1-test-11 (level q31r): lost
- q43r/net-s3: q41r-s1-test-3 (level q41r): lost
- q43r/hind-s1: cL5s-s1-test-2 (level cL5s): lost
- q43r/hind-s1: a1wr-s2-test-0 (level a1wr): tries 12 -> 76
- q43r/hind-s1: br-s2-test-9 (level br): lost
- q43r/hind-s1: cr-s2-test-8 (level cr): tries 53 -> 134
- q43r/hind-s1: e12r-s2-test-2 (level e12r): tries 14 -> 60
- q43r/hind-s1: p8r-s2-test-6 (level p8r): tries 2 -> 34
- q43r/hind-s1: p10r-s2-test-2 (level p10r): tries 4 -> 46
- q43r/hind-s1: q23r-s2-test-4 (level q23r): tries 13 -> 35
- q43r/hind-s1: q33gr-s1-test-3 (level q33gr): tries 21 -> 335
- q43r/hind-s1: q33gr-s3-test-3 (level q33gr): tries 24 -> 75
- q43r/hind-s1: q41r-s1-test-3 (level q41r): tries 5 -> 109
- q43r/hind-s2: cr-s2-test-8 (level cr): tries 9 -> 68
- q43r/hind-s2: p8r-s3-test-8 (level p8r): tries 37 -> 177
- q43r/hind-s2: q23r-s2-test-4 (level q23r): tries 25 -> 99
- q43r/hind-s2: q33gr-s1-test-3 (level q33gr): lost
- q43r/hind-s2: q33gr-s3-test-3 (level q33gr): tries 35 -> 133
- q43r/hind-s3: cL6s-s1-test-7 (level cL6s): tries 4 -> 42
- q43r/hind-s3: cL7s-s3-test-3 (level cL7s): tries 4 -> 26
- q43r/hind-s3: a1wr-s1-test-5 (level a1wr): lost
- q43r/hind-s3: a1wr-s2-test-0 (level a1wr): tries 10 -> 75
- q43r/hind-s3: cr-s2-test-8 (level cr): lost
- q43r/hind-s3: e12r-s2-test-2 (level e12r): lost
- q43r/hind-s3: p8r-s3-test-8 (level p8r): tries 24 -> 316
- q43r/hind-s3: p10r-s2-test-2 (level p10r): tries 2 -> 38
- q43r/hind-s3: q23r-s2-test-4 (level q23r): tries 29 -> 78
- q43r/hind-s3: q33gr-s1-test-3 (level q33gr): lost
- q43r/hind-s3: q33gr-s3-test-3 (level q33gr): lost
- q43r/match-s1: a1wr-s2-test-0 (level a1wr): tries 12 -> 111
- q43r/match-s1: cr-s2-test-8 (level cr): lost
- q43r/match-s1: p8r-s3-test-8 (level p8r): lost
- q43r/match-s2: cr-s2-test-8 (level cr): tries 9 -> 41
- q43r/match-s2: e12r-s3-test-7 (level e12r): lost
- q43r/match-s2: p8r-s3-test-8 (level p8r): tries 37 -> 208
- q43r/match-s2: p10r-s1-test-0 (level p10r): tries 83 -> 185
- q43r/match-s2: q31r-s1-test-11 (level q31r): lost
- q43r/match-s3: a1wr-s1-test-5 (level a1wr): lost
- q43r/match-s3: p8r-s3-test-8 (level p8r): tries 24 -> 160
- q43r/match-s3: p10r-s1-test-0 (level p10r): tries 24 -> 132
- q43r/match-s3: q33gr-s3-test-3 (level q33gr): tries 91 -> 204
