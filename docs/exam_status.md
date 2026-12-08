# The final exam: status at 2026-12-08 06:09 UTC

Started 2026-12-08 04:14:21 UTC. Each lineage: 10 training tasks, learning, Reanalyse, test on 40; then 20 more tasks, the same, test again. Held-out results are counts under the definition of solved.

## Lineages

| Field | Arm | Seed | Step | Training solved (r1 / r2) | Held-out solved at 10 / 30 tasks |
|---|---|---|---|---|---|
| reactions_L1 | confidence blend | 1 | round 1: practice problems and training | 8 of 10 / - | - / - |
| reactions_L1 | confidence blend | 2 | round 1: tasks 1-10 being searched | - / - | - / - |
| reactions_L1 | confidence blend | 3 | round 1: tasks 1-10 being searched | - / - | - / - |
| reactions_L1 | network alone | 1 | round 1: tasks 1-10 being searched | - / - | - / - |
| reactions_L1 | network alone | 2 | round 1: tasks 1-10 being searched | - / - | - / - |
| reactions_L1 | network alone | 3 | round 1: tasks 1-10 being searched | - / - | - / - |
| reactions_L1 | made-up control | 1 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | made-up control | 2 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | made-up control | 3 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | fresh network | 1 | round 1: practice problems and training | 0 of 10 / - | - / - |
| reactions_L1 | fresh network | 2 | round 1: practice problems and training | 0 of 10 / - | - / - |
| reactions_L1 | fresh network | 3 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | confidence blend | 1 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | confidence blend | 2 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | confidence blend | 3 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | network alone | 1 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | network alone | 2 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | network alone | 3 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | made-up control | 1 | waiting for its made-up history | - / - | - / - |
| flows_L1 | made-up control | 2 | waiting for its made-up history | - / - | - / - |
| flows_L1 | made-up control | 3 | waiting for its made-up history | - / - | - / - |
| flows_L1 | fresh network | 1 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | fresh network | 2 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | fresh network | 3 | round 1: practice problems and training | 0 of 10 / - | - / - |

## The made-up control's matched history

Training phases done: 15 of 63 (21 per seed); states written: none. Last line: [2026-12-08 06:03:59] ctrl: s3 cL7s phase 1 of 1 (1174 replay x 5, 13224 practice): no GPU free and none with room to share; waiting

## Practice problems and trainings

Own practice-problem batches: 0; with examples per batch: -. Trainings done: 0 (exam) and 15 (control history); on a GPU shared with another user's job (the owner's standing rule): 17.

Disk free: /SSD 11.5 GB, home 18.5 GB (guard: 2 GB).

## Checks

- (1) OK: clock hits 0; searches not finished 0; paused lineages 0 (none expected)
- (2) OK: first searches: learner arms below the fresh network in every seed: none
- (3) OK: practice batches under 500 with examples: 0; errors in the logs: 0; GPU waits logged 6
- (4) OK: look-alike share of held-out solutions exact on the recordings: no test yet
- (5) OK: tracebacks or lineage errors in the logs: 0
