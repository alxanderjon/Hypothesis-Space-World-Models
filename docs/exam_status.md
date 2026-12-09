# The final exam: status at 2026-12-09 03:09 UTC

Started 2026-12-08 04:14:21 UTC. Each lineage: 10 training tasks, learning, Reanalyse, test on 40; then 20 more tasks, the same, test again. Held-out results are counts under the definition of solved.

Lineage errors: 2 (2 resolved by resuming the lineage, owner 8 Dec: practice on what it has solved).
## Lineages

| Field | Arm | Seed | Step | Training solved (r1 / r2) | Held-out solved at 10 / 30 tasks |
|---|---|---|---|---|---|
| reactions_L1 | confidence blend | 1 | round 1: practice problems and training | 8 of 10 / - | - / - |
| reactions_L1 | confidence blend | 2 | round 1: practice problems and training | 6 of 10 / - | - / - |
| reactions_L1 | confidence blend | 3 | round 1: practice problems and training | 6 of 10 / - | - / - |
| reactions_L1 | network alone | 1 | round 1: practice problems and training | 7 of 10 / - | - / - |
| reactions_L1 | network alone | 2 | round 1: practice problems and training | 5 of 10 / - | - / - |
| reactions_L1 | network alone | 3 | round 2: tasks 11-30 being searched | 4 of 10 / - | 15 / - |
| reactions_L1 | made-up control | 1 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | made-up control | 2 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | made-up control | 3 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | fresh network | 1 | round 1: test search (40 systems) | 0 of 10 / - | - / - |
| reactions_L1 | fresh network | 2 | round 2: practice problems and training | 0 of 10 / 0 of 20 | 0 / - |
| reactions_L1 | fresh network | 3 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | confidence blend | 1 | round 1: practice problems and training | 3 of 10 / - | - / - |
| flows_L1 | confidence blend | 2 | round 1: practice problems and training | 2 of 10 / - | - / - |
| flows_L1 | confidence blend | 3 | round 1: practice problems and training | 3 of 10 / - | - / - |
| flows_L1 | network alone | 1 | round 1: test search (40 systems) | 3 of 10 / - | - / - |
| flows_L1 | network alone | 2 | round 1: practice problems and training | 3 of 10 / - | - / - |
| flows_L1 | network alone | 3 | round 1: practice problems and training | 3 of 10 / - | - / - |
| flows_L1 | made-up control | 1 | waiting for its made-up history | - / - | - / - |
| flows_L1 | made-up control | 2 | waiting for its made-up history | - / - | - / - |
| flows_L1 | made-up control | 3 | waiting for its made-up history | - / - | - / - |
| flows_L1 | fresh network | 1 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | fresh network | 2 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | fresh network | 3 | round 1: practice problems and training | 0 of 10 / - | - / - |

## The made-up control's matched history

Training phases done: 52 of 63 (21 per seed); states written: none. Last line: [2026-12-09 02:50:02] ctrl: s2 q33gr phase 2 of 3 (5991 replay x 2, 25198 practice): 4500 updates on 37180 examples on GPU 4 in 1757s (last loss 6.26481294631958)

## Practice problems and trainings

Own practice-problem batches: 4; with examples per batch: 635, 704, 642, 3. Trainings done: 4 (exam) and 52 (control history); on a GPU shared with another user's job (the owner's standing rule): 38.

Disk free: /SSD 10.3 GB, home 13.6 GB (guard: 2 GB).

## Checks

- (1) OK: clock hits 0; searches not finished 0; paused lineages 0 (none expected)
- (2) OK: first searches: learner arms below the fresh network in every seed: none
- (3) OK: practice batches under 500 with examples: 0; errors in the logs: 0; GPU waits logged 15
- (4) OK: look-alike share of held-out solutions exact on the recordings: network alone 0%
- (5) OK: tracebacks or lineage errors in the logs: 0
