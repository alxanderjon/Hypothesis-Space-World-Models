#!/bin/bash
# The islands test (owner, 13 Dec 2026: "Start the islands test now, at low priority beside the exam, with K = 5 and the
# restart and pass rule as sent"): versions a, b, c and d in turn (d needs a's judged results), each judged under the
# definition, at nice 10 with W workers (default 20), under the 2 GB disk guard on /SSD. Logs g2h/islands/run.log.
# Usage: islands_run.sh [versions, default "a b c d"]
cd /tmp
export G2H_RUN=ladder OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/SSD/alex/tmp
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
I=$OUTS/g2h/islands
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
W=${W:-20}
VERS=${*:-a b c d}
setsid nice -n 10 bash -c "for v in $VERS; do echo \"== version \$v started at \$(date -u)\"; $PYB $EXP/islands.py $W \$v || exit \$?; echo \"== version \$v done at \$(date -u)\"; done" >> $I/run.log 2>&1 &
pid=$!
echo $pid > $I/run.pid
echo "== islands_run $VERS at $(date -u): pid $pid"
while kill -0 $pid 2>/dev/null; do
  free=$(df --output=avail -B1M $OUTS | tail -1 | tr -d ' ')
  if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB at $(date -u): stopping the islands test"; kill -TERM -- -$pid; exit 99; fi
  sleep 30
done
wait $pid
echo "== islands_run exit $? at $(date -u)"
