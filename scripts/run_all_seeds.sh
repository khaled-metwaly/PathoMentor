#!/usr/bin/env bash
# Train both arms x seeds 0-4 of one student at one FOV, one process per run, then run the statistics.
# usage: scripts/run_all_seeds.sh <fov> <data_root> <teacher_cache.npy> [out_dir] [seeds...]
# student: STUDENT=<name of a file in configs/students> (default deeplabv3plus)
# extra options for every run (e.g. --init-weights): EXTRA="..."
set -euo pipefail
FOV=${1:?fov (448 or 256)}; DATA=${2:?data root}; TEACHER=${3:?teacher cache .npy}; OUT=${4:-runs}
shift $(( $# < 4 ? $# : 4 )) || true
SEEDS=${*:-"0 1 2 3 4"}
STUDENT=${STUDENT:-deeplabv3plus}
for SEED in $SEEDS; do
  for ARM in baseline mentor; do
    NAME="${STUDENT}_${ARM}_fov${FOV}_seed${SEED}"
    if [ -f "$OUT/$NAME/${NAME}_results.json" ]; then echo "skip $NAME (done)"; continue; fi
    KD=(); [ "$ARM" = mentor ] && KD=(--teacher-cache "$TEACHER")
    python -m pathomentor.train --config "configs/students/$STUDENT.yaml" --run-name "$NAME" --arm "$ARM" \
      --fov "$FOV" --seed "$SEED" --data-root "$DATA" --out-dir "$OUT" "${KD[@]}" ${EXTRA:-}
  done
done
python -m pathomentor.compare --runs "$OUT" --out-dir "$OUT/compare"
