#!/bin/bash
# Owner, 19 Dec 2026 (evening): the test-spacing re-test (retest_spacing.py) starts now, beside the re-check of past
# mastery verdicts; the term-slice islands (term_islands.py: run, judge, report) start when both have ended. Normal
# priority, the exam's time limit, 2 GB disk guard on /SSD. Replaces chain_run.sh (stopped before it started anything).
# Logs: g2h/exam/retest/run.log and g2h/islands/term_run.log. Usage: chain2_run.sh
cd /tmp
export G2H_RUN=ladder OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/SSD/alex/tmp G2H_TIME_CAP=72000
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
G=$OUTS/g2h
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
RL=$G/exam/retest/run.log
TL=$G/islands/term_run.log
guard() {   # stop process group $1 if /SSD falls below 2 GB free, while it lives
  while kill -0 $1 2>/dev/null; do
    free=$(df --output=avail -B1M $OUTS | tail -1 | tr -d ' ')
    if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB at $(date -u): stopping" | tee -a $RL >> $TL; kill -TERM -- -$1; return 99; fi
    sleep 30
  done
}
setsid bash -c "echo \"== retest started at \$(date -u)\"; $PYB -u $EXP/retest_spacing.py ${WR:-16} run && $PYB -u $EXP/retest_spacing.py ${WR:-16} report; echo \"== retest exit \$? at \$(date -u)\"" >> $RL 2>&1 &
rpid=$!
echo $rpid > $G/exam/retest/run.pid
guard $rpid &
WAIT=$(cat $G/ladder/confirm/run.pid)
while kill -0 $WAIT 2>/dev/null || kill -0 $rpid 2>/dev/null; do sleep 60; done
setsid bash -c "echo \"== term_islands started at \$(date -u)\"; for st in run judge report; do $PYB -u $EXP/term_islands.py ${WI:-34} \$st || exit \$?; done; echo \"== term_islands done at \$(date -u)\"" >> $TL 2>&1 &
ipid=$!
echo $ipid > $G/islands/term_run.pid
guard $ipid
wait $ipid
echo "== chain2_run exit $? at $(date -u)" | tee -a $RL >> $TL
