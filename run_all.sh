#!/usr/bin/env bash
# Runs every experiment. usage: ./run_all.sh path/to/Hydrophone.zip [parallel jobs]
set -euo pipefail
cd "$(dirname "$0")"
ZIP=$(realpath "$1"); JOBS=${2:-4}
export PYTHONPATH=.
mkdir -p results
run() { xargs -P"$JOBS" -L1 python3; }

python3 experiments/audit.py "$ZIP"
python3 -c "import sys; sys.path.insert(0, 'experiments'); from common import *; psd05(archive())"

{
  for r in hyb_4_5 sym_4_5 logpsd slopes_1 slopes_4 sym_1_1 sym_4_1 \
           hyb_64_t1 hyb_64_t3 hyb_64_t5 hyb_1632_t1 hyb_1632_t3 hyb_1632_t5 hyb_all_t1 hyb_all_t3; do
    echo "experiments/run_svm.py $r 12 condition,flow,layout"
  done
  for c in 1 2; do echo "experiments/run_svm.py hyb_4_5 $c condition,flow,layout"; done
  for p in condition flow layout; do
    for c in 1 2; do echo "experiments/run_rocket.py $c $p"; done
    for s in 42 0 1 2 3; do
      echo "experiments/run_rocket.py 12 $p $s"           # penalty: leave-one-window-out
      echo "experiments/run_rocket_grouped.py 12 $p $s"   # penalty: grouped inner recording votes
    done
  done
} | run

{
  for r in hyb_4_5 slopes_1; do echo "experiments/run_lag_clip.py $r $ZIP"; done
  echo "experiments/run_explain_nn.py $ZIP"
  echo "experiments/run_explain_svm.py"
  echo "experiments/run_explain_recordings.py"
  echo "experiments/run_mahalanobis.py"
  echo "experiments/run_session.py ND"
  echo "experiments/run_healthy.py"
  echo "experiments/run_inner.py"
  echo "experiments/run_stability.py"
  echo "experiments/run_calibrocket.py"
  echo "experiments/run_calibrocket.py 1000"
  for c in 12 1 2; do echo "experiments/run_calib.py hyb_4_5 $c"; echo "experiments/run_omitted.py hyb_4_5 $c"; done
  for r in slopes_1 slopes_4 sym_4_5; do echo "experiments/run_calib.py $r 12"; done
  echo "experiments/run_omitted.py slopes_1 12"
  for c in 12 1 2; do
    echo "experiments/run_noise.py hyb_4_5 $c query 60,50,40,30 10"
    echo "experiments/run_noise.py hyb_4_5 $c matched 60,40,20 10"
  done
  for r in slopes_1 slopes_4 sym_4_1 sym_4_5; do
    echo "experiments/run_noise.py $r 12 query 60,50,40,30 10"
    echo "experiments/run_noise.py $r 12 matched 60,40,20 10"
  done
  for r in hyb_4_5 slopes_1 slopes_4 sym_4_1 sym_4_5; do echo "experiments/run_noise.py $r 12 query 60,50,40,30 10 linear"; done
  for n in 60 50 40 30; do echo "experiments/run_noise.py rocket 12 query $n 10"; echo "experiments/run_noise.py rocketg 12 query $n 10"; done
  for n in 60 40 20; do echo "experiments/run_noise.py rocketg 12 matched $n 10"; done
  for n in 60 40 20; do echo "experiments/run_noise.py rocket 12 matched $n 5"; done
  for n in 60,50 40 30,20; do echo "experiments/run_1nn.py $n"; done
} | run

python3 experiments/summarise.py
python3 experiments/timing.py   # needs an otherwise idle machine
