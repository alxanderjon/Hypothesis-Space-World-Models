# q43r status

**Time:** 2026-12-06 03:09 UTC  
**Current stage:** Report and forgetting test  
**Disks:** /SSD (outputs): 12 GB free; /home (training files): 41 GB free  
**Errors:** none  
**Longest single candidate evaluation seen:** 19 CPU-s (hind-s1 r1 Reanalyse; 6 terms)  
**Reruns of clock-stopped first-search equations:** 143 done; CPU-s per equation median 2880, max 4930

## Checks

| Check | Expected | Actual (raw counts) | Status |
|---|---|---|---|
| (1) Clock hits | none | equations stopped by the limit per arm {'blend': 0, 'net': 0, 'fresh': 0, 'hind': 0, 'match': 0}; searches not finished {'blend': 0, 'net': 0, 'fresh': 0, 'hind': 0, 'match': 0}; reruns stopped or failed 0 of 143; paused lineages 0 | OK |
| (2) First searches: learners above fresh | every learner arm above fresh in every seed | training systems solved of 50, seeds 1/2/3: blend 42/39/43; net 44/36/38; fresh 0/0/0 | OK |
| (3) Hindsight dreams and training | about 300 usable per round, about 85 CPU-s each; no training error | seed 1 round 1: 218 usable, 207 CPU-s each; seed 1 round 2: 141 usable, 183 CPU-s each; seed 1 round 3: 55 usable, 141 CPU-s each; seed 2 round 1: 199 usable, 193 CPU-s each; seed 3 round 1: 147 usable, 249 CPU-s each; seed 3 round 2: 84 usable, 289 CPU-s each; seed 3 round 3: 64 usable, 289 CPU-s each; training errors in the log: 0 | WARNING |
| (4) Round 1 test | blend or network solves at least half in some seed; look-alikes at most 38% per arm | held-out solved under option B / exact on the recordings / look-alikes, of 30: blend-s1 21/25/4; blend-s2 25/29/4; blend-s3 24/26/2; fresh-s1 21/23/2; fresh-s2 24/25/1; fresh-s3 20/23/3; hind-s1 20/21/1; hind-s2 25/27/2; hind-s3 18/20/2; match-s1 23/26/3; match-s2 23/28/5; match-s3 24/25/1; net-s1 22/26/4; net-s2 24/28/4; net-s3 20/24/4; look-alike rate per arm: blend 10/80 = 12%, net 12/78 = 15%, fresh 6/71 = 8%, hind 5/68 = 7%, match 9/79 = 11% | OK |
| (5) Timeline | no stage more than 50% past its estimate | stages past 1.5x their estimate: Round 1 learning (23.4 h against 7 h) | WARNING |

## Clock hits per arm

Equations stopped by the time limit (all searches since the relaunch; hindsight and matched round-1 copies counted under blend): blend 0, net 0, fresh 0, hind 0, match 0

## Progress per lineage

| Lineage | Progress |
|---|---|
| blend-s1 | r1: wake 42/50, trained, held-out 21/30 (recordings 25), Reanalyse done; r2: wake 5/8, trained, held-out 23/30 (recordings 24), Reanalyse done; r3: wake 1/3, trained, held-out 22/30 (recordings 25), Reanalyse done; finished, not mastered |
| blend-s2 | r1: wake 39/50, trained, held-out 25/30 (recordings 29), Reanalyse done; mastered in 1 round(s) |
| blend-s3 | r1: wake 43/50, trained, held-out 24/30 (recordings 26), Reanalyse done; mastered in 1 round(s) |
| net-s1 | r1: wake 44/50, trained, held-out 22/30 (recordings 26), Reanalyse done; r2: wake 3/6, trained, held-out 19/30 (recordings 24), Reanalyse done; r3: wake 1/3, trained, held-out 22/30 (recordings 27), Reanalyse done; finished, not mastered |
| net-s2 | r1: wake 36/50, trained, held-out 24/30 (recordings 28), Reanalyse done; mastered in 1 round(s) |
| net-s3 | r1: wake 38/50, trained, held-out 20/30 (recordings 24), Reanalyse done; r2: wake 8/12, trained, held-out 17/30 (recordings 25), Reanalyse done; r3: wake 0/4, trained, held-out 18/30 (recordings 25), Reanalyse done; finished, not mastered |
| fresh-s1 | r1: wake 0/50, trained, held-out 21/30 (recordings 23); r2: wake 42/50, trained, held-out 24/30 (recordings 26), Reanalyse done; mastered in 2 round(s) |
| fresh-s2 | r1: wake 0/50, trained, held-out 24/30 (recordings 25), Reanalyse done; mastered in 1 round(s) |
| fresh-s3 | r1: wake 0/50, trained, held-out 20/30 (recordings 23); r2: wake 36/50, trained, held-out 24/30 (recordings 24), Reanalyse done; mastered in 2 round(s) |
| hind-s1 | r1: wake 42/50, trained, held-out 20/30 (recordings 21), Reanalyse done; r2: wake 2/8, trained, held-out 14/30 (recordings 15), Reanalyse done; r3: wake 1/4, trained, held-out 14/30 (recordings 16), Reanalyse done; finished, not mastered |
| hind-s2 | r1: wake 39/50, trained, held-out 25/30 (recordings 27), Reanalyse done; mastered in 1 round(s) |
| hind-s3 | r1: wake 43/50, trained, held-out 18/30 (recordings 20), Reanalyse done; r2: wake 0/7, trained, held-out 14/30 (recordings 17), Reanalyse done; r3: wake 3/7, trained, held-out 16/30 (recordings 17), Reanalyse done; finished, not mastered |
| match-s1 | r1: wake 42/50, trained, held-out 23/30 (recordings 26), Reanalyse done; r2: wake 4/8, trained, held-out 25/30 (recordings 26), Reanalyse done; mastered in 2 round(s) |
| match-s2 | r1: wake 39/50, trained, held-out 23/30 (recordings 28), Reanalyse done; r2: wake 2/11, trained, held-out 17/30 (recordings 26), Reanalyse done; r3: wake 2/9, trained, held-out 21/30 (recordings 28), Reanalyse done; finished, not mastered |
| match-s3 | r1: wake 43/50, trained, held-out 24/30 (recordings 25), Reanalyse done; mastered in 1 round(s) |

## Timeline

| Stage | Estimate (h) | Started | Elapsed | Status |
|---|---|---|---|---|
| Cost check | 2.5 | 2026-12-03 17:57 UTC | 0.5 h | done |
| Rerun of clock-stopped equations | 5.0 | 2026-12-03 18:27 UTC | 3.3 h | done |
| Round 1 learning | 7.0 | 2026-12-03 21:47 UTC | 23.4 h | done |
| Round 1 held-out tests | 12.0 | 2026-12-04 21:12 UTC | 7.5 h | done |
| Round 1 Reanalyse | 4.0 | 2026-12-05 04:44 UTC | 0.7 h | done |
| Rounds 2-3 | 20.0 | 2026-12-05 05:29 UTC | 21.1 h | done |
| Report and forgetting test | 7.0 | 2026-12-06 02:33 UTC | 0.6 h | running |
