# The final exam: status at 2026-12-11 03:09 UTC

Started 2026-12-08 04:14:21 UTC. Each lineage: 10 training tasks, learning, Reanalyse, test on 40; then 20 more tasks, the same, test again. Held-out results are counts under the definition of solved.

Lineage errors: 5 (5 resolved by resuming the lineage, owner 8 Dec: practice on what it has solved).
## Lineages

| Field | Arm | Seed | Step | Training solved (r1 / r2) | Held-out solved at 10 / 30 tasks |
|---|---|---|---|---|---|
| reactions_L1 | confidence blend | 1 | round 1: test search (40 systems) | 8 of 10 / - | - / - |
| reactions_L1 | confidence blend | 2 | round 1: Reanalyse | 6 of 10 / - | - / - |
| reactions_L1 | confidence blend | 3 | round 2: practice problems and training | 6 of 10 / 13 of 20 | 27 / - |
| reactions_L1 | network alone | 1 | round 2: tasks 11-30 being searched | 7 of 10 / - | 19 / - |
| reactions_L1 | network alone | 2 | round 2: practice problems and training | 5 of 10 / 14 of 20 | 23 / - |
| reactions_L1 | network alone | 3 | done | 4 of 10 / 8 of 20 | 15 / 25 |
| reactions_L1 | made-up control | 1 | round 1: practice problems and training | 0 of 10 / - | - / - |
| reactions_L1 | made-up control | 2 | round 1: practice problems and training | 0 of 10 / - | - / - |
| reactions_L1 | made-up control | 3 | round 1: practice problems and training | 0 of 10 / - | - / - |
| reactions_L1 | fresh network | 1 | round 2: test search (40 systems) | 0 of 10 / 0 of 20 | 0 / - |
| reactions_L1 | fresh network | 2 | done | 0 of 10 / 0 of 20 | 0 / 29 |
| reactions_L1 | fresh network | 3 | round 2: test search (40 systems) | 0 of 10 / 0 of 20 | 0 / - |
| flows_L1 | confidence blend | 1 | round 2: practice problems and training | 3 of 10 / 12 of 20 | 20 / - |
| flows_L1 | confidence blend | 2 | round 1: test search (40 systems) | 2 of 10 / - | - / - |
| flows_L1 | confidence blend | 3 | round 2: test search (40 systems) | 3 of 10 / 11 of 20 | 14 / - |
| flows_L1 | network alone | 1 | round 2: practice problems and training | 3 of 10 / 4 of 20 | 3 / - |
| flows_L1 | network alone | 2 | round 1: test search (40 systems) | 3 of 10 / - | - / - |
| flows_L1 | network alone | 3 | round 2: practice problems and training | 3 of 10 / 13 of 20 | 16 / - |
| flows_L1 | made-up control | 1 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | made-up control | 2 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | made-up control | 3 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | fresh network | 1 | round 1: practice problems and training | 0 of 10 / - | - / - |
| flows_L1 | fresh network | 2 | round 2: tasks 11-30 being searched | 0 of 10 / - | 0 / - |
| flows_L1 | fresh network | 3 | round 2: practice problems and training | 0 of 10 / 0 of 20 | 0 / - |

## The made-up control's matched history

Training phases done: 61 of 61 (21, 21 and 19 for seeds 1-3); states written: ['1', '2', '3']. Last line: [2026-12-10 05:50:44] ctrl: made-up control histories done

## Practice problems and trainings

Own practice-problem batches: 26; with examples per batch: 635, 704, 642, 3, 722, 13, 1000, 770, 709, 494, 469, 427, 121, 717, 695, 696, 662, 721, 716, 698, 11, 740, 443, 778, 709, 651. Trainings done: 23 (exam) and 61 (control history); on a GPU shared with another user's job (the owner's standing rule): 41.

Disk free: /SSD 185.1 GB, home 640.8 GB (guard: 2 GB).

## Checks

- (1) OK: clock hits 0; searches not finished 0; paused lineages 0 (none expected)
- (2) OK: first searches: learner arms below the fresh network in every seed: none
- (3) OK: practice batches under 500 with examples: 0; errors in the logs: 0; GPU waits logged 19
- (4) OK: look-alike share of held-out solutions exact on the recordings: confidence blend 2%, network alone 6%, fresh network 6%
- (5) OK: tracebacks or lineage errors in the logs: 0
- (6) OK: disk space for the runs: /SSD 185.1 GB free (all outputs and, since 9 Dec 11:09, the training files; WARNING below 5 GB; the guard stops the runs below 2 GB). Home disk 640.8 GB free (for information: nothing of the runs writes there)
