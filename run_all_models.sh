#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/opt/miniconda3/envs/asl/bin/python}"
WANDB_PROJECT="${WANDB_PROJECT:-binary-patient-classifier}"
DEVICE="${DEVICE:-auto}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LR="${LR:-0.001}"
SEED="${SEED:-7}"
DATA_ROOT="${DATA_ROOT:-/data/hwu/HSC Data}"
UNZIP_DATA="${UNZIP_DATA:-1}"

TRIAL_INDEX="${TRIAL_INDEX:-trial_index_all_extracted.csv}"
CACHE_PATH="${CACHE_PATH:-raw_imu_deep_cache_all_extracted_512.npz}"
ARRAY_DIR="${ARRAY_DIR:-raw_imu_arrays_all_extracted_512}"
NUM_FOLDS="${NUM_FOLDS:-5}"

echo "Using Python: ${PYTHON_BIN}"
echo "W&B project: ${WANDB_PROJECT}"
echo "Device: ${DEVICE}"
echo "Epochs: ${EPOCHS}"
echo "Data root: ${DATA_ROOT}"
echo "Unzip data: ${UNZIP_DATA}"
echo "Array dir: ${ARRAY_DIR}"
echo "CV folds: ${NUM_FOLDS}"

echo "Checking Python packages..."
"${PYTHON_BIN}" - <<'PY'
import h5py
import torch
import wandb

print("h5py", h5py.__version__)
print("torch", torch.__version__)
print("wandb", wandb.__version__)
print("mps_available", torch.backends.mps.is_available())
PY

if [[ "${UNZIP_DATA}" == "1" ]]; then
  echo "Unzipping dataset archives..."
  "${PYTHON_BIN}" unzip_dataset_archives.py "${DATA_ROOT}"
fi

echo "Building all-extracted raw IMU trial index..."
"${PYTHON_BIN}" build_walk_trial_index.py \
  --mode all-extracted \
  --output "${TRIAL_INDEX}"

echo "Extracting raw IMU arrays..."
"${PYTHON_BIN}" extract_raw_imu_arrays.py \
  --trial-index "${TRIAL_INDEX}" \
  --output-dir "${ARRAY_DIR}" \
  --target-len 512 \
  --overwrite

echo "Running CSV all-extracted baseline..."
"${PYTHON_BIN}" binary_patient_classifier.py \
  --subject-mode all-extracted \
  --output-dir binary_patient_results_all_extracted \
  --wandb-project "${WANDB_PROJECT}" \
  --wandb-run-name csv-all-extracted \
  --wandb-tags csv all-extracted

for MODEL in cnn lstm resnet1d; do
  echo "Running raw IMU model: ${MODEL}"
  "${PYTHON_BIN}" raw_imu_deep_classifier.py \
    --trial-index "${TRIAL_INDEX}" \
    --array-dir "${ARRAY_DIR}" \
    --cache-path "${CACHE_PATH}" \
    --cv-mode subject-kfold \
    --num-folds "${NUM_FOLDS}" \
    --device "${DEVICE}" \
    --model "${MODEL}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --seed "${SEED}" \
    --output-dir "raw_imu_deep_results_all_extracted_${MODEL}_5fold" \
    --wandb-project "${WANDB_PROJECT}" \
    --wandb-run-name "raw-imu-all-extracted-${MODEL}" \
    --wandb-tags raw-imu all-extracted "${MODEL}" \
    --wandb-mode online
done

echo "All model runs completed."
