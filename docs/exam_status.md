# The final exam: status at 2026-12-13 18:15 UTC

Started 2026-12-08 04:14:21 UTC. Each lineage: 10 training tasks, learning, Reanalyse, test on 40; then 20 more tasks, the same, test again. Held-out results are counts under the definition of solved.

Lineage errors: 14 (5 resolved by resuming the lineage, owner 8 Dec: practice on what it has solved; 9 planned stops at a natural break, each resumed in the held-GPU host, owner 12 Dec).
## Lineages

| Field | Arm | Seed | Step | Training solved (r1 / r2) | Held-out solved at 10 / 30 tasks |
|---|---|---|---|---|---|
| reactions_L1 | confidence blend | 1 | done | 8 of 10 / 12 of 20 | 23 / 31 |
| reactions_L1 | confidence blend | 2 | round 2: practice problems and training | 6 of 10 / 11 of 20 | 17 / - |
| reactions_L1 | confidence blend | 3 | done | 6 of 10 / 13 of 20 | 27 / 24 |
| reactions_L1 | network alone | 1 | done | 7 of 10 / 12 of 20 | 19 / 26 |
| reactions_L1 | network alone | 2 | done | 5 of 10 / 14 of 20 | 23 / 28 |
| reactions_L1 | network alone | 3 | done | 4 of 10 / 8 of 20 | 15 / 25 |
| reactions_L1 | made-up control | 1 | done | 0 of 10 / 11 of 20 | 24 / 24 |
| reactions_L1 | made-up control | 2 | done | 0 of 10 / 17 of 20 | 26 / 30 |
| reactions_L1 | made-up control | 3 | round 2: practice problems and training | 0 of 10 / 9 of 20 | 19 / - |
| reactions_L1 | fresh network | 1 | done | 0 of 10 / 0 of 20 | 0 / 0 |
| reactions_L1 | fresh network | 2 | done | 0 of 10 / 0 of 20 | 0 / 29 |
| reactions_L1 | fresh network | 3 | done | 0 of 10 / 0 of 20 | 0 / 1 |
| flows_L1 | confidence blend | 1 | done | 3 of 10 / 12 of 20 | 20 / 28 |
| flows_L1 | confidence blend | 2 | done | 2 of 10 / 14 of 20 | 14 / 23 |
| flows_L1 | confidence blend | 3 | done | 3 of 10 / 11 of 20 | 14 / 24 |
| flows_L1 | network alone | 1 | done | 3 of 10 / 4 of 20 | 3 / 6 |
| flows_L1 | network alone | 2 | round 2: test search (40 systems) | 3 of 10 / 9 of 20 | 12 / - |
| flows_L1 | network alone | 3 | round 2: test search (40 systems) | 3 of 10 / 13 of 20 | 16 / - |
| flows_L1 | made-up control | 1 | round 2: test search (40 systems) | 0 of 10 / 2 of 20 | 1 / - |
| flows_L1 | made-up control | 2 | done | 0 of 10 / 12 of 20 | 14 / 17 |
| flows_L1 | made-up control | 3 | round 2: practice problems and training | 0 of 10 / 3 of 20 | 1 / - |
| flows_L1 | fresh network | 1 | round 2: practice problems and training | 0 of 10 / 0 of 20 | 0 / - |
| flows_L1 | fresh network | 2 | done | 0 of 10 / 1 of 20 | 0 / 3 |
| flows_L1 | fresh network | 3 | done | 0 of 10 / 0 of 20 | 0 / 1 |

## The made-up control's matched history

Training phases done: 61 of 61 (21, 21 and 19 for seeds 1-3); states written: ['1', '2', '3']. Last line: [2026-12-10 05:50:44] ctrl: made-up control histories done

## Practice problems and trainings

Own practice-problem batches: 47; with examples per batch: 635, 704, 642, 3, 722, 13, 1000, 770, 709, 494, 469, 427, 121, 717, 695, 696, 662, 721, 716, 698, 11, 740, 443, 778, 709, 651, 424, 873, 745, 919, 962, 753, 717, 691, 820, 911, 860, 967, 774, 743, 758, 724, 797, 886, 863, 783, 853. Trainings done: 44 (exam) and 61 (control history); on a GPU shared with another user's job (the owner's standing rule): 43.

Disk free: /SSD 185.6 GB, home 607.1 GB (guard: 2 GB).

## Checks

- (1) OK: clock hits 0; searches not finished 0; paused lineages 0 (none expected)
- (2) OK: first searches: learner arms below the fresh network in every seed: none
- (3) OK: practice batches under 500 with examples: 0; errors in the logs: 0; trainings waiting for a GPU now: none
- (4) OK: look-alike share of held-out solutions exact on the recordings: confidence blend 5%, network alone 5%, made-up control 2%, fresh network 15%
- (5) OK: tracebacks or lineage errors in the logs: 0
- (6) OK: disk space for the runs: /SSD 185.6 GB free (all outputs and, since 9 Dec 11:09, the training files; WARNING below 5 GB; the guard stops the runs below 2 GB). Home disk 607.1 GB free (for information: nothing of the runs writes there)
- (7) OK: processes: unfinished lineages 7, without a live process 0; islands' choice of K 336 of 336 jobs, running; islands test: a 117 jobs, 0 judged, b 0 jobs, 0 judged, c 0 jobs, 0 judged, d 0 jobs, 0 judged, running; GPU hold: no GPU held; log: 4 holds, 21 handoffs, 21 take-backs, 4 releases; policy loop NOT running
- (8) OK: memory: 128 GB of 189 GB available, swap 2 of 8 GB free (WARNING below 15 GB available); my runs: exam_resume.py flows_L1/net-s3 reactions_L1/ctrl-s3 flows_L1/ctrl-s3 flows_L1/fresh-s2 (pid 2434964) 9.3 GB; islands.py a (pid 2526077) 14.6 GB; exam_host.py reactions_L1/blend-s2 reactions_L1/ctrl-s1 reactions_L1/ctrl-s2 reactions_L1/ctrl-s3 flows_L1/net-s2 flows_L1/ctrl-s1 flows_L1/ctrl-s2 flows_L1/ctrl-s3 flows_L1/fresh-s1 (pid 2569176) 20.9 GB; memory log last written 1 min ago
