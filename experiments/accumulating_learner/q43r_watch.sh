#!/bin/bash
# q43r early warnings (owner, 3 Dec): every 10 minutes rebuild the status page (a scratch copy) and append each new
# warning (ALERT line not seen before) to g2h/q43r_alerts.log, which the session watches. Stops when q43r_watch.stop exists.
G=/home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PY=/home/alex/miniconda3/envs/NNlearning/bin/python
touch $G/q43r_alerts.log $G/q43r_alerts.seen
while [ ! -e $G/q43r_watch.stop ]; do
  $PY $EXP/q43r_status.py $G/q43r_status_live.md 2>> $G/q43r_watch.err | grep "^ALERT" | while read -r line; do
    if ! grep -qxF "$line" $G/q43r_alerts.seen; then
      echo "$line" >> $G/q43r_alerts.seen
      echo "$(date -u +%F' '%H:%M) $line" >> $G/q43r_alerts.log
    fi
  done
  sleep 600
done
