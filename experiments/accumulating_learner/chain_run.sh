#!/bin/bash
# Owner, 19 Dec 2026 (evening): after the re-check of past mastery verdicts ends, (1) the test-spacing re-test
# (retest_spacing.py: 4 networks at 30 tasks re-tested on test3 with another random stream), then (2) the term-slice
# islands (term_islands.py: run, judge, report). Normal priority, the exam's time limit, 2 GB disk guard on /SSD.
# Logs: g2h/exam/retest/run.log and g2h/islands/term_run.log. Usage: chain_run.sh
cd /tmp
export G2H_RUN=ladder OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/SSD/alex/tmp G2H_TIME_CAP=72000
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
G=$OUTS/g2h
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
mkdir -p $G/exam/retest
RL=$G/exam/retest/run.log
TL=$G/islands/term_run.log
WAIT=$(cat $G/ladder/confirm/run.pid)
echo "== chain_run at $(date -u): waiting for the re-check (pid $WAIT) to end" >> $RL
while kill -0 $WAIT 2>/dev/null; do sleep 60; done
setsid bash -c "echo \"== retest started at \$(date -u)\" >> $RL; $PYB -u $EXP/retest_spacing.py 30 run >> $RL 2>&1 && $PYB -u $EXP/retest_spacing.py 30 report >> $RL 2>&1; echo \"== retest exit \$? at \$(date -u)\" >> $RL; echo \"== term_islands started at \$(date -u)\" >> $TL; for st in run judge report; do $PYB -u $EXP/term_islands.py 34 \$st >> $TL 2>&1 || exit \$?; done; echo \"== term_islands done at \$(date -u)\" >> $TL" &
pid=$!
echo $pid > $G/islands/term_run.pid
echo "== chain_run started the re-test and the term islands at $(date -u): pid $pid" >> $RL
while kill -0 $pid 2>/dev/null; do
  free=$(df --output=avail -B1M $OUTS | tail -1 | tr -d ' ')
  if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB at $(date -u): stopping" | tee -a $RL >> $TL; kill -TERM -- -$pid; exit 99; fi
  sleep 30
done
wait $pid
echo "== chain_run exit $? at $(date -u)" | tee -a $RL >> $TL
