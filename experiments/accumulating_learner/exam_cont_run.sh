#!/bin/bash
# The exam continued (owner, 19 Dec 2026; design, stopping rule, confirmation sets and the test spacing in the research
# log). Draws the confirmation sets A and B per field, then runs the 24 lineages (exam_continue.py run). Normal priority,
# the exam's time limit (G2H_TIME_CAP=72000), 2 GB disk guard on /SSD. Owner, 22 Dec: practice slots held for a whole
# batch in waiting order, 5 slots (memory checked first); flows tested on set A. A restart resumes every lineage from
# its saved steps (the sets step finds its files and draws nothing).
# Owner, 25 Dec: memory clean-up after each training, MALLOC_ARENA_MAX=4, practice saved every 100 problems.
# Log: g2h/exam_cont/run.log (and progress.log). Usage: SPACING=<k> W=<workers> exam_cont_run.sh
cd /tmp
: "${SPACING:?set SPACING (the owner-approved test spacing, a multiple of 10)}"
export G2H_RUN=ladder OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/SSD/alex/tmp G2H_TIME_CAP=72000 SPACING
export LADDER_DREAM_POOLS=${LADDER_DREAM_POOLS:-5} LADDER_DREAM_WORKERS=${LADDER_DREAM_WORKERS:-8}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}      # owner, 25 Dec: fewer C-library memory pools (memfix_test.py)
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
L=$OUTS/g2h/exam_cont
mkdir -p $L
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
W=${W:-24}
setsid bash -c "$PYB -u $EXP/exam_continue.py $W sets && $PYB -u $EXP/exam_continue.py $W run" >> $L/run.log 2>&1 &
pid=$!
echo $pid > $L/run.pid
echo "== exam_cont_run at $(date -u): pid $pid (SPACING=$SPACING, W=$W, practice pools $LADDER_DREAM_POOLS x $LADDER_DREAM_WORKERS, G2H_TIME_CAP=$G2H_TIME_CAP, MALLOC_ARENA_MAX=$MALLOC_ARENA_MAX)" >> $L/run.log
while kill -0 $pid 2>/dev/null; do
  free=$(df --output=avail -B1M $OUTS | tail -1 | tr -d ' ')
  if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB at $(date -u): stopping the continued exam" >> $L/run.log; kill -TERM -- -$pid; exit 99; fi
  sleep 30
done
wait $pid
echo "== exam_cont_run exit $? at $(date -u)" >> $L/run.log
