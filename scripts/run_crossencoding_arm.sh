#!/usr/bin/env bash
# A2 Phase 2: re-uploading arm on the ten held-out datasets.
#
# The original five already have re-uploading arms in outputs/a1_suite/reuploading.
# This fills in the held-out ten so the cross-encoding dissociation can be tested at
# n=15: does the class-mean cosine predict the classical-minus-QNN gap under static
# amplitude encoding but NOT under data re-uploading?
#
# Only fraction 1.0 is run -- the dataset-level analysis uses fraction 1.0 only.
# Launch from the repo root (a persisted cd into an output subdir has silently
# broken launches before).

set -u

REPO_ROOT="C:/Users/Huzaifa/Documents/Quantum2"
OUT_ROOT="${REPO_ROOT}/outputs/a1_expanded/reuploading"
cd "${REPO_ROOT}" || exit 1
mkdir -p "${OUT_ROOT}"

export PYTHONIOENCODING=utf-8

# Ordered fastest-first so partial results arrive early; musk (d=256, ~6.6k rows) last.
DATASETS="parkinsons sonar climate_crashes blood_transfusion diabetes credit_g qsar_biodeg banknote spambase musk"

for name in ${DATASETS}; do
    target="${OUT_ROOT}/${name}"
    if [ -f "${target}/results.csv" ]; then
        echo "[skip] ${name} already has results.csv"
        continue
    fi
    echo "=== [$(date +%H:%M:%S)] ${name} ==="
    python run_experiment.py \
        --dataset "${name}" \
        --seeds 10 \
        --epochs 80 \
        --fractions 1.0 \
        --no-checkpoints \
        --model-variant reuploading \
        --output-dir "${target}" \
        > "${OUT_ROOT}/${name}.log" 2>&1
    status=$?
    if [ ${status} -ne 0 ]; then
        echo "[FAIL] ${name} exited ${status}; see ${OUT_ROOT}/${name}.log"
    else
        echo "[done] ${name}"
    fi
done

echo "=== all datasets attempted at $(date +%H:%M:%S) ==="
