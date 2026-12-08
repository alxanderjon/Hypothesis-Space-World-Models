#!/bin/bash
# The final exam's early warnings (owner: check-ins and the warning watcher run while a test runs): every 10 minutes
# rebuild the status page (a scratch copy) and append each new warning (an ALERT line not seen before) to
# g2h/exam/alerts.log, which the session watches. Stops when g2h/exam/watch.stop exists.
G=/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h/exam
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PY=/home/alex/miniconda3/envs/NNlearning/bin/python
touch $G/alerts.log $G/alerts.seen
while [ ! -e $G/watch.stop ]; do
  $PY $EXP/exam_status.py $G/status_live.md 2>> $G/watch.err | grep "^ALERT" | while read -r line; do
    key=$(echo "$line" | sed -E 's/[0-9]+(\.[0-9]+)?/N/g')
    if ! grep -qxF "$key" $G/alerts.seen; then
      echo "$key" >> $G/alerts.seen
      echo "$(date -u +%F' '%H:%M) $line" >> $G/alerts.log
    fi
  done
  sleep 600
done
