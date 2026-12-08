# The final exam: status at 2026-12-08 09:09 UTC

Started 2026-12-08 04:14:21 UTC. Each lineage: 10 training tasks, learning, Reanalyse, test on 40; then 20 more tasks, the same, test again. Held-out results are counts under the definition of solved.

## Lineages

| Field | Arm | Seed | Step | Training solved (r1 / r2) | Held-out solved at 10 / 30 tasks |
|---|---|---|---|---|---|
| reactions_L1 | confidence blend | 1 | round 1: practice problems and training | 8 of 10 / - | - / - |
| reactions_L1 | confidence blend | 2 | round 1: practice problems and training | 6 of 10 / - | - / - |
| reactions_L1 | confidence blend | 3 | round 1: practice problems and training | 6 of 10 / - | - / - |
| reactions_L1 | network alone | 1 | round 1: practice problems and training | 7 of 10 / - | - / - |
| reactions_L1 | network alone | 2 | round 1: tasks 1-10 being searched | - / - | - / - |
| reactions_L1 | network alone | 3 | round 1: practice problems and training | 4 of 10 / - | - / - |
| reactions_L1 | made-up control | 1 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | made-up control | 2 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | made-up control | 3 | waiting for its made-up history | - / - | - / - |
| reactions_L1 | fresh network | 1 | round 1: practice problems and training | 0 of 10 / - | - / - |
| reactions_L1 | fresh network | 2 | round 1: practice problems and training | 0 of 10 / - | - / - |
| reactions_L1 | fresh network | 3 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | confidence blend | 1 | round 1: practice problems and training | 3 of 10 / - | - / - |
| flows_L1 | confidence blend | 2 | round 1: practice problems and training | 2 of 10 / - | - / - |
| flows_L1 | confidence blend | 3 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | network alone | 1 | round 1: practice problems and training | 3 of 10 / - | - / - |
| flows_L1 | network alone | 2 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | network alone | 3 | round 1: tasks 1-10 being searched | - / - | - / - |
| flows_L1 | made-up control | 1 | waiting for its made-up history | - / - | - / - |
| flows_L1 | made-up control | 2 | waiting for its made-up history | - / - | - / - |
| flows_L1 | made-up control | 3 | waiting for its made-up history | - / - | - / - |
| flows_L1 | fresh network | 1 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | fresh network | 2 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | fresh network | 3 | round 1: practice problems and training | 0 of 10 / - | - / - |

## The made-up control's matched history

Training phases done: 24 of 63 (21 per seed); states written: none. Last line: [2026-12-08 08:53:02] ctrl: s3 a2r phase 1 of 1 (2038 replay x 4, 16938 practice): 4500 updates on 25090 examples on GPU 5 in 1967s (last loss 4.627950668334961)

## Practice problems and trainings

Own practice-problem batches: 0; with examples per batch: -. Trainings done: 0 (exam) and 24 (control history); on a GPU shared with another user's job (the owner's standing rule): 24.

Disk free: /SSD 11.2 GB, home 18.0 GB (guard: 2 GB).

## Checks

- (1) OK: clock hits 0; searches not finished 0; paused lineages 0 (none expected)
- (2) OK: first searches: learner arms below the fresh network in every seed: none
- (3) OK: practice batches under 500 with examples: 0; errors in the logs: 0; GPU waits logged 8
- (4) OK: look-alike share of held-out solutions exact on the recordings: no test yet
- (5) OK: tracebacks or lineage errors in the logs: 0
