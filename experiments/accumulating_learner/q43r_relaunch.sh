#!/bin/bash
# q43r relaunch (owner, 3 Dec: option 2; the 3,000-try budget decides every search, the time limit is a safety net on
# CPU time). Steps: rerun the first searches' clock-stopped equations; merge them into the first-search files; set the
# stale round-1 learning outputs aside (trained on clock-stopped first searches); the ladder run (all five arms, 3
# seeds; it reuses the first searches and the round's shared teacher dreams); the report; the forgetting test after
# q43r on every arm's final checkpoint. 2 GB guard on both disks; each step must succeed before the next.
cd /tmp
export G2H_RUN=ladder G2H_TIME_CAP=${CAP_SYSTEM:?set CAP_SYSTEM (CPU-s per system = 4 x per equation)} \
       LADDER_TMP=/home/alex/ladder_tmp TMPDIR=/SSD/alex/tmp LADDER_DREAM_WORKERS=12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
G=$OUTS/g2h; Q=$G/ladder/q43r
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
W=${W:-36}
mark() { $PYB $EXP/q43r_timeline.py "$1" "$2"; }
guarded() {   # run "$@" in its own process group with the disk guard; return its exit code
  setsid "$@" &
  local pid=$!
  echo $pid > $G/q43r_current.pid
  while kill -0 $pid 2>/dev/null; do
    for d in $OUTS /home/alex/ladder_tmp; do
      free=$(df --output=avail -B1M $d | tail -1 | tr -d ' ')
      if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB on $d at $(date -u): stopping"; kill -TERM -- -$pid; return 99; fi
    done
    sleep 30
  done
  wait $pid
}
echo "== q43r relaunch at $(date -u); time limit $G2H_TIME_CAP CPU-s per system; workers $W"
if [ ! -f $Q/blend-s1/r1_wake.clock_stopped.json ]; then
  mark "Rerun of clock-stopped equations" start
  guarded $PYB $EXP/rerun_capped.py $W run >> $G/q43r_rerun.log 2>&1 || { echo "== rerun failed ($?) at $(date -u)"; exit 1; }
  guarded $PYB $EXP/rerun_capped.py 1 merge >> $G/q43r_rerun.log 2>&1 || { echo "== merge refused ($?) at $(date -u): see q43r_rerun.log"; exit 1; }
  $PYB $EXP/q43r_prune_examples.py >> $G/q43r_rerun.log 2>&1 || { echo "== pruning cached examples failed at $(date -u)"; exit 1; }
  mark "Rerun of clock-stopped equations" end
fi
# trainings use only GPUs completely free when the ladder starts (it never joins another user's GPU at the start):
# wait until at least one is free
until nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' '$1 < 10 && $2 < 1000 {f=1} END {exit !f}'; do
  echo "   no completely free GPU at $(date -u); waiting"; sleep 600
done
mkdir -p $Q/stale_before_rerun
for d in $Q/*-s[123]; do
  for f in $d/learn1.pt $d/learn1_d*.npy $d/library_learn1_d*.npy; do
    [ -e $f ] && mv $f $Q/stale_before_rerun/$(basename $d)_$(basename $f)
  done
done
rm -f /home/alex/ladder_tmp/q43r-*learn1_examples.pkl
[ -f $G/ladder_q43r_run.log ] && [ ! -f $G/ladder_q43r_run.clock_stopped.log ] && mv $G/ladder_q43r_run.log $G/ladder_q43r_run.clock_stopped.log
mark "Round 1 learning" start
echo "== ladder run at $(date -u)"
guarded $PYB $EXP/ladder.py $W q43r run >> $G/ladder_q43r_run.log 2>&1 || { echo "== ladder run failed ($?) at $(date -u)"; exit 1; }
mark "Report and forgetting test" start
guarded $PYB $EXP/ladder.py 1 q43r report >> $G/ladder_q43r_report.log 2>&1 || { echo "== report failed at $(date -u)"; exit 1; }
grep -q "DROP-OFF" $Q/report.txt && echo "== q43r: DROP-OFF (no learner arm masters it)" || echo "== q43r mastered by a learner arm"
for step in run judge report; do
  guarded $PYB $EXP/forget_after.py $W q43r $step >> $G/forget_q43r_$step.log 2>&1 || { echo "== forgetting test $step failed at $(date -u)"; exit 1; }
done
mark "Report and forgetting test" end
echo "== q43r done at $(date -u)"
