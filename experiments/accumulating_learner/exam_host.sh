#!/bin/bash
# The held-GPU host (owner, 12 Dec): exam lineages move here at their next natural break; under the 2 GB disk
# guard on both disks. Usage: exam_host.sh <field>/<arm>-s<seed> [...]   (W search workers, default 16; P practice pools, default 3)
cd /tmp
export G2H_RUN=ladder G2H_TIME_CAP=72000 LADDER_TMP=/home/alex/ladder_tmp TMPDIR=/SSD/alex/tmp LADDER_DREAM_WORKERS=${DW:-8} LADDER_DREAM_POOLS=${P:-3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUTS=$(readlink -f /home/alex/Hypothesis-Space-World-Models/outputs/accumulating_learner)
X=$OUTS/g2h/exam
EXP=/home/alex/Hypothesis-Space-World-Models/experiments/accumulating_learner
PYB=/home/alex/miniconda3/envs/NNlearning/bin/python
W=${W:-16}
setsid $PYB $EXP/exam_host.py $W "$@" >> $X/resume.log 2>&1 &
pid=$!
echo $pid > $X/host.pid
echo "== exam_host $* at $(date -u): pid $pid"
while kill -0 $pid 2>/dev/null; do
  for d in $OUTS /home/alex/ladder_tmp; do
    free=$(df --output=avail -B1M $d | tail -1 | tr -d ' ')
    if [ "$free" -lt 2048 ]; then echo "free disk ${free} MB < 2 GB on $d at $(date -u): stopping exam_host"; kill -TERM -- -$pid; exit 99; fi
  done
  sleep 30
done
wait $pid
echo "== exam_host exit $? at $(date -u)"
