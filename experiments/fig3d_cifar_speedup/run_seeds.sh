#!/usr/bin/env bash
# Fig. 3(d), CIFAR bars: CNN on CIFAR-10 (SiLU baseline) and CIFAR-100 (GELU baseline)
# against TG_A K=2 with the depth-graded c2 schedule, 3 seeds each (12 runs).
#
#   bash experiments/fig3d_cifar_speedup/run_seeds.sh                    # seeds 0 1 2, both datasets
#   bash experiments/fig3d_cifar_speedup/run_seeds.sh --seeds 0 --dataset cifar10
#
# Logs: experiments/fig3d_cifar_speedup/logs/<run>.jsonl
# Then: python scripts/speedup_from_logs.py   (rebuilds the speedup curves and summary)
set -euo pipefail
cd "$(dirname "$0")/../.."   # repository root

PY=${PYTHON:-python}
SEEDS="0 1 2"
DATASETS="cifar10 cifar100"
while [ $# -gt 0 ]; do
  case "$1" in
    --seeds)   SEEDS="$2"; shift 2;;
    --dataset) DATASETS="$2"; shift 2;;
    *) echo "unknown argument: $1"; exit 1;;
  esac
done

# Recipe recorded in data/results/fig3d_speedup.json
COMMON="--lr 1e-3 --batch-size 256 --weight-decay 1e-4 --epochs 30"
TG="--tau-init 1.702 --act-lr-scale 4.0 --c2-schedule 0,0,0,-0.05,-0.1,-0.1,-0.1"
TRAIN=experiments/fig3d_cifar_speedup/train.py

run() {  # dataset short-name activation seed [extra args]
  local ds=$1 short=$2 act=$3 seed=$4; shift 4
  echo "[$(date +%H:%M:%S)] ${short}_${act} seed ${seed}"
  $PY $TRAIN --dataset "$ds" --activation "$act" --seed "$seed" --tag "${short}_${act}" $COMMON "$@"
}

for seed in $SEEDS; do
  for ds in $DATASETS; do
    if [ "$ds" = cifar10 ]; then run cifar10 c10 silu "$seed"; run cifar10 c10 tgk2 "$seed" $TG; fi
    if [ "$ds" = cifar100 ]; then run cifar100 c100 gelu "$seed"; run cifar100 c100 tgk2 "$seed" $TG; fi
  done
done
echo "done. Next: python scripts/speedup_from_logs.py"
