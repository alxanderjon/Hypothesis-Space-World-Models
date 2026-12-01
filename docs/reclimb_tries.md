# Re-climb: held-out solved and tries per solve, every rung, round, arm and seed

From the saved logs (no new runs), 1 December 2026. Held-out systems solved under option B, out of 10, per round; in brackets the median tries per solve: a try is one structure evaluated by the search, and an equation's tries are those spent before its first plausibly exact structure, over the equations of the systems solved under option B. Pass rule (b): the same equations (of systems solved under option B in both rounds) in the first and the last round. Made by `experiments/accumulating_learner/reclimb_tables.py`.

| Rung | Arm | Seed | Per round: held-out solved under option B (median tries per solve) | Pass rule (b): same equations, first → last round |
|---|---|---|---|---|
| cL5s | blend | 1 | r1 10 (2) | one round |
| cL5s | blend | 2 | r1 8 (3) | one round |
| cL5s | blend | 3 | r1 9 (3) | one round |
| cL5s | network | 1 | r1 10 (2) | one round |
| cL5s | network | 2 | r1 9 (3) | one round |
| cL5s | network | 3 | r1 9 (3) | one round |
| cL5s | fresh | 1 | r1 9 (2) | one round |
| cL5s | fresh | 2 | r1 8 (3) | one round |
| cL5s | fresh | 3 | r1 9 (3) | one round |
| cL6s | blend | 1 | r1 10 (2) | one round |
| cL6s | blend | 2 | r1 9 (3) | one round |
| cL6s | blend | 3 | r1 10 (3) | one round |
| cL6s | network | 1 | r1 10 (2) | one round |
| cL6s | network | 2 | r1 9 (3) | one round |
| cL6s | network | 3 | r1 9 (3) | one round |
| cL6s | fresh | 1 | r1 10 (2) | one round |
| cL6s | fresh | 2 | r1 9 (3) | one round |
| cL6s | fresh | 3 | r1 9 (3) | one round |
| cL7s | blend | 1 | r1 10 (2) | one round |
| cL7s | blend | 2 | r1 10 (3) | one round |
| cL7s | blend | 3 | r1 10 (3) | one round |
| cL7s | network | 1 | r1 10 (2) | one round |
| cL7s | network | 2 | r1 9 (3) | one round |
| cL7s | network | 3 | r1 10 (3) | one round |
| cL7s | fresh | 1 | r1 9 (2) | one round |
| cL7s | fresh | 2 | r1 10 (3) | one round |
| cL7s | fresh | 3 | r1 10 (3) | one round |
| a1wr | blend | 1 | r1 9 (10) | one round |
| a1wr | blend | 2 | r1 8 (8) | one round |
| a1wr | blend | 3 | r1 9 (9) | one round |
| a1wr | network | 1 | r1 8 (10) | one round |
| a1wr | network | 2 | r1 9 (8) | one round |
| a1wr | network | 3 | r1 6 (8), r2 7 (8), r3 6 (10) | 10 equations, 8 → 8: holds |
| a1wr | fresh | 1 | r1 8 (10) | one round |
| a1wr | fresh | 2 | r1 8 (9) | one round |
| a1wr | fresh | 3 | r1 9 (8) | one round |
| a2r | blend | 1 | r1 10 (16) | one round |
| a2r | blend | 2 | r1 8 (11) | one round |
| a2r | blend | 3 | r1 10 (14) | one round |
| a2r | network | 1 | r1 9 (12) | one round |
| a2r | network | 2 | r1 9 (10) | one round |
| a2r | network | 3 | r1 9 (20) | one round |
| a2r | fresh | 1 | r1 10 (17) | one round |
| a2r | fresh | 2 | r1 10 (12) | one round |
| a2r | fresh | 3 | r1 9 (14) | one round |
| br | blend | 1 | r1 10 (2) | one round |
| br | blend | 2 | r1 9 (2) | one round |
| br | blend | 3 | r1 9 (3) | one round |
| br | network | 1 | r1 9 (2) | one round |
| br | network | 2 | r1 10 (2) | one round |
| br | network | 3 | r1 9 (3) | one round |
| br | fresh | 1 | r1 9 (2) | one round |
| br | fresh | 2 | r1 9 (2) | one round |
| br | fresh | 3 | r1 10 (3) | one round |
| cr | blend | 1 | r1 8 (12) | one round |
| cr | blend | 2 | r1 6 (10), r2 8 (10) | 18 equations, 10 → 8: holds |
| cr | blend | 3 | r1 7 (22), r2 8 (20) | 21 equations, 22 → 34: fails (tries rose) |
| cr | network | 1 | r1 7 (11), r2 6 (20), r3 6 (12) | 18 equations, 11 → 12: fails (tries rose) |
| cr | network | 2 | r1 6 (14), r2 6 (10), r3 8 (16) | 18 equations, 14 → 16: fails (tries rose) |
| cr | network | 3 | r1 5 (68), r2 5 (42), r3 6 (28) | 15 equations, 68 → 27: holds |
| cr | fresh | 1 | r1 7 (21), r2 6 (20), r3 6 (19) | 18 equations, 20 → 19: holds |
| cr | fresh | 2 | r1 6 (18), r2 10 (14) | 18 equations, 18 → 12: holds |
| cr | fresh | 3 | r1 8 (53) | one round |
| e12r | blend | 1 | r1 9 (14) | one round |
| e12r | blend | 2 | r1 10 (12) | one round |
| e12r | blend | 3 | r1 9 (24) | one round |
| e12r | network | 1 | r1 6 (16), r2 9 (13) | 18 equations, 16 → 11: holds |
| e12r | network | 2 | r1 8 (10) | one round |
| e12r | network | 3 | r1 10 (20) | one round |
| e12r | fresh | 1 | r1 8 (21) | one round |
| e12r | fresh | 2 | r1 10 (12) | one round |
| e12r | fresh | 3 | r1 10 (27) | one round |
| p8r | blend | 1 | r1 10 (4) | one round |
| p8r | blend | 2 | r1 10 (2) | one round |
| p8r | blend | 3 | r1 10 (4) | one round |
| p8r | network | 1 | r1 10 (4) | one round |
| p8r | network | 2 | r1 10 (2) | one round |
| p8r | network | 3 | r1 10 (4) | one round |
| p8r | fresh | 1 | r1 10 (4) | one round |
| p8r | fresh | 2 | r1 10 (3) | one round |
| p8r | fresh | 3 | r1 10 (5) | one round |
| p10r | blend | 1 | r1 9 (2) | one round |
| p10r | blend | 2 | r1 9 (2) | one round |
| p10r | blend | 3 | r1 10 (3) | one round |
| p10r | network | 1 | r1 8 (2) | one round |
| p10r | network | 2 | r1 10 (2) | one round |
| p10r | network | 3 | r1 10 (3) | one round |
| p10r | fresh | 1 | r1 9 (3) | one round |
| p10r | fresh | 2 | r1 9 (2) | one round |
| p10r | fresh | 3 | r1 10 (4) | one round |
| q23r | blend | 1 | r1 8 (32) | one round |
| q23r | blend | 2 | r1 10 (24) | one round |
| q23r | blend | 3 | r1 8 (29) | one round |
| q23r | network | 1 | r1 8 (28) | one round |
| q23r | network | 2 | r1 9 (12) | one round |
| q23r | network | 3 | r1 9 (25) | one round |
| q23r | fresh | 1 | r1 10 (21) | one round |
| q23r | fresh | 2 | r1 9 (17) | one round |
| q23r | fresh | 3 | r1 8 (33) | one round |
| q31r | blend | 1 | r1 7 (3), r2 9 (3) | 21 equations, 3 → 3: holds |
| q31r | blend | 2 | r1 8 (2) | one round |
| q31r | blend | 3 | r1 9 (3) | one round |
| q31r | network | 1 | r1 7 (3), r2 8 (4) | 21 equations, 3 → 3: holds |
| q31r | network | 2 | r1 9 (2) | one round |
| q31r | network | 3 | r1 9 (3) | one round |
| q31r | fresh | 1 | r1 8 (3) | one round |
| q31r | fresh | 2 | r1 10 (2) | one round |
| q31r | fresh | 3 | r1 9 (3) | one round |
| q33gr | blend | 1 | r1 10 (16) | one round |
| q33gr | blend | 2 | r1 7 (31), r2 5 (18), r3 7 (66) | 21 equations, 31 → 66: fails (tries rose) |
| q33gr | blend | 3 | r1 10 (20) | one round |
| q33gr | network | 1 | r1 10 (14) | one round |
| q33gr | network | 2 | r1 8 (44) | one round |
| q33gr | network | 3 | r1 8 (15) | one round |
| q33gr | fresh | 1 | r1 9 (21) | one round |
| q33gr | fresh | 2 | r1 6 (24), r2 8 (28) | 18 equations, 24 → 24: holds |
| q33gr | fresh | 3 | r1 8 (22) | one round |
| q41r | blend | 1 | r1 10 (3) | one round |
| q41r | blend | 2 | r1 8 (3) | one round |
| q41r | blend | 3 | r1 9 (3) | one round |
| q41r | network | 1 | r1 9 (3) | one round |
| q41r | network | 2 | r1 10 (3) | one round |
| q41r | network | 3 | r1 9 (3) | one round |
| q41r | fresh | 1 | r1 8 (3) | one round |
| q41r | fresh | 2 | r1 9 (3) | one round |
| q41r | fresh | 3 | r1 8 (3) | one round |
