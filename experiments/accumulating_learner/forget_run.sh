#!/bin/bash
# The forgetting test after the final exam (approved design, 6 Dec: "Afterwards: the 28-system forgetting test on all 24
# final checkpoints"): forget_exam.py run, judge and report in turn, W workers (default 24), normal priority (the exam's
# own last step), under the 2 GB disk guard on /SSD. Logs g2h/forget_exam/run.log. Usage: forget_run.sh
cd /tmp
export G2H_RUN=ladder G2H_TIME_CAP=72000 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/SSD/alex/tmp   # the exam's time limit (14 Dec: the first run omitted it)
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
F=$OUTS/g2h/forget_exam
mkdir -p $F
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
W=${W:-24}
setsid bash -c "for s in run judge report; do echo \"== forget_exam \$s started at \$(date -u)\"; $PYB $EXP/forget_exam.py $W \$s || exit \$?; echo \"== forget_exam \$s done at \$(date -u)\"; done" >> $F/run.log 2>&1 &
pid=$!
echo $pid > $F/run.pid
echo "== forget_run at $(date -u): pid $pid"
while kill -0 $pid 2>/dev/null; do
  free=$(df --output=avail -B1M $OUTS | tail -1 | tr -d ' ')
  if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB at $(date -u): stopping the forgetting test"; kill -TERM -- -$pid; exit 99; fi
  sleep 30
done
wait $pid
echo "== forget_run exit $? at $(date -u)"
