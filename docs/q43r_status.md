# q43r status

**Time:** 2026-12-03 21:09 UTC  
**Current stage:** Rerun of clock-stopped equations  
**Disks:** /SSD (outputs): 15 GB free; /home (training files): 63 GB free  
**Errors:** none  
**Longest single candidate evaluation seen:** 19 CPU-s (rerun net-s2 eq 3; 6 terms)  
**Reruns of clock-stopped first-search equations:** 106 done; CPU-s per equation median 2893, max 4024

## Checks

| Check | Expected | Actual (raw counts) | Status |
|---|---|---|---|
| (1) Clock hits | none | equations stopped by the limit per arm {'blend': 0, 'net': 0, 'fresh': 0, 'hind': 0, 'match': 0}; searches not finished {'blend': 0, 'net': 0, 'fresh': 0, 'hind': 0, 'match': 0}; reruns stopped or failed 0 of 106; paused lineages 0 (not counted: 143 equations stopped before the relaunch, awaiting their rerun) | OK |
| (2) First searches: learners above fresh | every learner arm above fresh in every seed | training systems solved of 50, seeds 1/2/3: blend 38/37/41; net 39/26/32; fresh 0/0/0 (before the rerun of clock-stopped equations) | OK |
| (3) Hindsight dreams and training | about 300 usable per round, about 85 CPU-s each; no training error | no hindsight round yet; training errors in the log: 0 | pending |
| (4) Round 1 test | blend or network solves at least half in some seed; look-alikes at most 38% per arm | no round-1 test finished yet | pending |
| (5) Timeline | no stage more than 50% past its estimate | stages past 1.5x their estimate: none | OK |

## Clock hits per arm

Equations stopped by the time limit (all searches since the relaunch; hindsight and matched round-1 copies counted under blend): blend 0, net 0, fresh 0, hind 0, match 0

## Progress per lineage

| Lineage | Progress |
|---|---|
| blend-s1 | r1: wake 38/50, trained |
| blend-s2 | r1: wake 37/50 |
| blend-s3 | r1: wake 41/50 |
| net-s1 | r1: wake 39/50, trained |
| net-s2 | r1: wake 26/50 |
| net-s3 | r1: wake 32/50 |
| fresh-s1 | r1: wake 0/50, trained |
| fresh-s2 | r1: wake 0/50 |
| fresh-s3 | r1: wake 0/50 |
| hind-s1 | r1: wake 38/50 |
| hind-s2 | r1: wake 37/50 |
| hind-s3 | r1: wake 41/50 |
| match-s1 | r1: wake 38/50 |
| match-s2 | r1: wake 37/50 |
| match-s3 | r1: wake 41/50 |

## Timeline

| Stage | Estimate (h) | Started | Elapsed | Status |
|---|---|---|---|---|
| Cost check | 2.5 | 2026-12-03 17:57 UTC | 0.5 h | done |
| Rerun of clock-stopped equations | 5.0 | 2026-12-03 18:27 UTC | 2.7 h | running |
| Round 1 learning | 7.0 | - | - | not started |
| Round 1 held-out tests | 12.0 | - | - | not started |
| Round 1 Reanalyse | 4.0 | - | - | not started |
| Rounds 2-3 | 20.0 | - | - | not started |
| Report and forgetting test | 7.0 | - | - | not started |
