#!/bin/bash
# Owner, 19 Dec 2026 (evening): the term-slice islands (term_islands.py: run, judge, report) start now, beside the end
# of the test-spacing re-test (the re-check of past mastery verdicts has ended and freed its cores). Replaces
# chain2_run.sh's waiting part; this script also guards the re-test. Normal priority, the exam's time limit, 2 GB disk
# guard on /SSD for both runs. Logs: g2h/islands/term_run.log, g2h/exam/retest/run.log. Usage: W=<workers> term_run2.sh
cd /tmp
export G2H_RUN=ladder OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/SSD/alex/tmp G2H_TIME_CAP=72000
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
G=$OUTS/g2h
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
RL=$G/exam/retest/run.log
TL=$G/islands/term_run.log
rpid=$(cat $G/exam/retest/run.pid)
setsid bash -c "echo \"== term_islands started at \$(date -u)\"; for st in run judge report; do $PYB -u $EXP/term_islands.py ${W:-30} \$st || exit \$?; done; echo \"== term_islands done at \$(date -u)\"" >> $TL 2>&1 &
ipid=$!
echo $ipid > $G/islands/term_run.pid
echo "== term_run2 at $(date -u): term islands pid $ipid (W=${W:-30}); guarding the re-test (pid $rpid) too" | tee -a $RL >> $TL
while kill -0 $ipid 2>/dev/null || kill -0 $rpid 2>/dev/null; do
  free=$(df --output=avail -B1M $OUTS | tail -1 | tr -d ' ')
  if [ "$free" -lt 2048 ]; then
    echo "free disk ${free} MB < 2 GB at $(date -u): stopping" | tee -a $RL >> $TL
    kill -TERM -- -$ipid 2>/dev/null; kill -TERM -- -$rpid 2>/dev/null; exit 99
  fi
  sleep 30
done
wait $ipid 2>/dev/null
echo "== term_run2 exit at $(date -u)" | tee -a $RL >> $TL
