#!/bin/bash
# The final exam's early warnings (owner: check-ins and the warning watcher run while a test runs): every 10 minutes
# rebuild the status page (a scratch copy) and append to g2h/exam/alerts.log, which the session watches, each warning
# that was not raised at the previous run: a new one, or one back after it had cleared. (exam_watch.sh, until 13 Dec,
# never raised a kind of warning twice, even after it had cleared.) A status page that fails to build is a warning too.
# Stops when g2h/exam/watch.stop exists.
G=/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h/exam
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PY=/home/alex/miniconda3/envs/NNlearning/bin/python
touch $G/alerts.log $G/alerts.prev
while [ ! -e $G/watch.stop ]; do
  $PY $EXP/exam_status.py $G/status_live.md > $G/alerts.out 2>> $G/watch.err
  rc=$?
  grep "^ALERT" $G/alerts.out > $G/alerts.now
  [ $rc -ne 0 ] && echo "ALERT (status) the status page failed to build (exit $rc; see g2h/exam/watch.err)" >> $G/alerts.now
  : > $G/alerts.keys
  while read -r line; do
    key=$(echo "$line" | sed -E 's/[0-9]+(\.[0-9]+)?/N/g')
    echo "$key" >> $G/alerts.keys
    grep -qxF "$key" $G/alerts.prev || echo "$(date -u +%F' '%H:%M) $line" >> $G/alerts.log
  done < $G/alerts.now
  mv $G/alerts.keys $G/alerts.prev
  sleep 600
done
