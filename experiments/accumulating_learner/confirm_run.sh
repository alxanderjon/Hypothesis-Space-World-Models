#!/bin/bash
# Re-check of past mastery verdicts (owner, 19 Dec 2026; rule in the research log): for each rung given (default cr then
# q43r): draw and vet new held-out systems, search them with each re-checked lineage's passing-round guidance, judge,
# report. W workers (default 30), normal priority, the exam's time limit, 2 GB disk guard on /SSD.
# Log: g2h/ladder/confirm/run.log. Usage: confirm_run.sh [rungs]
cd /tmp
export G2H_RUN=ladder OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/SSD/alex/tmp G2H_TIME_CAP=72000
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
L=$OUTS/g2h/ladder/confirm
mkdir -p $L
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
W=${W:-30}
RUNGS=${*:-cr q43r}
setsid bash -c "for r in $RUNGS; do for st in gen search judge report; do echo \"== \$r \$st started at \$(date -u)\"; $PYB -u $EXP/confirm_mastery.py \$st \$r $W || exit \$?; done; echo \"== \$r done at \$(date -u)\"; done" >> $L/run.log 2>&1 &
pid=$!
echo $pid > $L/run.pid
echo "== confirm_run $RUNGS at $(date -u): pid $pid (G2H_TIME_CAP=$G2H_TIME_CAP, W=$W)" >> $L/run.log
while kill -0 $pid 2>/dev/null; do
  free=$(df --output=avail -B1M $OUTS | tail -1 | tr -d ' ')
  if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB at $(date -u): stopping the re-check" >> $L/run.log; kill -TERM -- -$pid; exit 99; fi
  sleep 30
done
wait $pid
echo "== confirm_run exit $? at $(date -u)" >> $L/run.log
