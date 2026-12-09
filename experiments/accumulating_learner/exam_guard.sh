#!/bin/bash
# The disk guard for the exam's running processes (9 Dec; the owner's rule: stop writing if any disk in use falls below
# 2 GB free). All outputs go to /SSD: below 2 GB there, my runs are stopped (each by its own process group). The home
# disk holds only training files (LADDER_TMP), and every training writes its file only with 2 GB to spare after it (it
# waits otherwise), so below 2 GB on home nothing of mine writes there: logged, the runs go on (other users' files filled
# home on 9 Dec; the launchers' earlier guard would have stopped the exam for them). Usage: exam_guard.sh <pgid> [...]
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner/g2h)
LOG=$OUTS/exam/guard.log
echo "== guard at $(date -u): process groups $*" >> $LOG
while true; do
  alive=0
  for g in "$@"; do kill -0 -- -$g 2>/dev/null && alive=1; done
  [ $alive = 0 ] && { echo "== all guarded runs ended at $(date -u)" >> $LOG; exit 0; }
  ssd=$(df --output=avail -B1M $OUTS | tail -1 | tr -d ' ')
  home=$(df --output=avail -B1M /home/alex/ladder_tmp | tail -1 | tr -d ' ')
  if [ "$ssd" -lt 2048 ]; then
    echo "free disk ${ssd} MB < 2 GB on /SSD at $(date -u): stopping process groups $*" >> $LOG
    for g in "$@"; do kill -TERM -- -$g 2>/dev/null; done
    exit 99
  fi
  if [ "$home" -lt 2048 ]; then
    echo "$(date -u +%F' '%H:%M) home disk ${home} MB free (< 2 GB): trainings wait for space; runs go on" >> $LOG
  fi
  sleep 30
done
