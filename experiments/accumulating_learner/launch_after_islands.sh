#!/bin/bash
# Owner, 20 Dec 2026: "Launch the exam when the term-slice islands finish." Waits for the islands' process to end; if
# its log ends with "term_islands done", launches the continued exam (SPACING=20 exam_cont_run.sh, which guards the disk
# and waits). Otherwise launches nothing and logs why. Log: g2h/exam_cont/run.log. Usage: launch_after_islands.sh
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
G=$OUTS/g2h
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
mkdir -p $G/exam_cont
IP=$(cat $G/islands/term_run.pid)
echo "== launch_after_islands at $(date -u): waiting for the term islands (pid $IP)" >> $G/exam_cont/run.log
while kill -0 $IP 2>/dev/null; do sleep 60; done
if grep -q "^== term_islands done" $G/islands/term_run.log; then
  echo "== the term islands are done; launching the continued exam at $(date -u)" >> $G/exam_cont/run.log
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> $G/exam_cont/run.log 2>&1
  cd $EXP && SPACING=20 W=${W:-24} bash ./exam_cont_run.sh
else
  echo "== NOT launching: the term islands ended without 'term_islands done' at $(date -u)" >> $G/exam_cont/run.log
fi
