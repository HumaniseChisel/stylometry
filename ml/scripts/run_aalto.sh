#!/usr/bin/env bash
# End to end on Aalto data: build the store, make user-disjoint splits,
# train, and evaluate on the held-out test users.
#   SRC=raw/datasets-aalto/Keystrokes.zip scripts/run_aalto.sh desktop 20000 [ksd.train args...]
set -euo pipefail
cd "$(dirname "$0")/.."
DEV="${1:-desktop}"; STEPS="${2:-20000}"; shift $(( $# > 2 ? 2 : $# ))
SRC="${SRC:?set SRC to the Aalto zip or extracted directory}"
mkdir -p data runs
if [ ! -f "data/aalto_$DEV.npz" ]; then
  python -m ksd.prepare aalto --device "$DEV" --src "$SRC" --out "data/aalto_$DEV.npz" \
    --splits "data/aalto_${DEV}_splits.json" --n-val 1000 --n-test 10000
fi
python -m ksd.train --store "data/aalto_$DEV.npz" --splits "data/aalto_${DEV}_splits.json" \
  --out "runs/aalto_$DEV" --max-len 100 --P 128 --K 4 --steps "$STEPS" --eval-every 1000 \
  --eval-max-users 1000 "$@"
python -m ksd.evaluate --store "data/aalto_$DEV.npz" --splits "data/aalto_${DEV}_splits.json" \
  --ckpt "runs/aalto_$DEV/best.pt" --part test --out "runs/aalto_$DEV/test_metrics.json"
