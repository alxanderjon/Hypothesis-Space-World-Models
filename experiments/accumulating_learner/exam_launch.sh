#!/bin/bash
# The final exam (owner, 8 Dec 2026: approved as proposed; test3; own practice problems only; no time cuts; both retry
# rules in place; every free resource used). Two processes side by side, each in its own process group under the 2 GB
# disk guard on both disks: the made-up control's matched history (exam_ctrl.py build; the control's lineages wait for
# it) and the exam's 24 lineages (exam.py run). Trainings use only completely free GPUs (they wait for one).
# Usage: exam_launch.sh            (SMOKE=1 exam_launch.sh: the smoke test, in g2h/exam_smoke)
cd /tmp
export G2H_RUN=ladder G2H_TIME_CAP=72000 LADDER_TMP=/home/alex/ladder_tmp TMPDIR=/SSD/alex/tmp LADDER_DREAM_WORKERS=${DW:-8}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ "${SMOKE:-0}" = 1 ] && export EXAM_SMOKE=1
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
G=$OUTS/g2h; X=$G/$([ "${SMOKE:-0}" = 1 ] && echo exam_smoke || echo exam)
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
W=${W:-30}; WC=${WC:-12}
mkdir -p $X /home/alex/ladder_tmp /SSD/alex/tmp
guarded() {   # guarded <pid file> <command...>: run in its own process group with the disk guard; return its exit code
  local pf=$1; shift
  setsid "$@" &
  local pid=$!
  echo $pid > $pf
  while kill -0 $pid 2>/dev/null; do
    for d in $OUTS /home/alex/ladder_tmp; do
      free=$(df --output=avail -B1M $d | tail -1 | tr -d ' ')
      if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB on $d at $(date -u): stopping $*"; kill -TERM -- -$pid; return 99; fi
    done
    sleep 30
  done
  wait $pid
}
echo "== exam launch at $(date -u); workers $W (exam), $WC (control history); time limit $G2H_TIME_CAP CPU-s per system"
( guarded $X/ctrl.pid $PYB $EXP/exam_ctrl.py $WC build >> $X/ctrl_build.log 2>&1; echo "== control history exit $? at $(date -u)" ) &
guarded $X/exam.pid $PYB $EXP/exam.py $W run >> $X/run.log 2>&1
echo "== exam exit $? at $(date -u)"
wait
