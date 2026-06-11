# Raw IMU Deep Learning Baseline

## What This Uses

This baseline uses raw APDM `.h5` files extracted into NumPy arrays instead of
using APDM processed CSV features.

For each walking trial, the extraction script:

- Read `rawData/*.h5`
- Use six sensor locations:
  - `LEFT_FOOT`
  - `RIGHT_FOOT`
  - `LUMBAR`
  - `STERNUM`
  - `LEFT_WRIST`
  - `RIGHT_WRIST`
- Use two raw signals:
  - `Accelerometer`
  - `Gyroscope`
- Use xyz axes for each signal
- Produces a fixed tensor with shape:

```text
36 channels x 512 time steps
```

For the current all-data run, unzip everything first:

```bash
cd /data/hwu/binary_patient_classifier
/home/student/hwu/miniconda3/bin/python3 unzip_dataset_archives.py \
  "/data/hwu/HSC Data" \
  --dry-run

/home/student/hwu/miniconda3/bin/python3 unzip_dataset_archives.py \
  "/data/hwu/HSC Data"
```

Then build the all-extracted trial index and extract:

```bash
/home/student/hwu/miniconda3/bin/python3 build_walk_trial_index.py \
  --mode all-extracted \
  --output trial_index_all_extracted.csv

/home/student/hwu/miniconda3/bin/python3 extract_raw_imu_arrays.py \
  --trial-index trial_index_all_extracted.csv \
  --output-dir raw_imu_arrays_all_extracted_512 \
  --target-len 512 \
  --overwrite
```

The extraction output is:

```text
raw_imu_arrays_all_extracted_512/imu.npy
raw_imu_arrays_all_extracted_512/gt.npy
```

The older small raw `.h5` subset matched the CSV baseline `trial_predictions.csv`:

- 10 normal subjects
- 9 patient subjects
- 167 walking trials

## Models

The script supports three raw-IMU deep baselines:

```text
cnn
lstm
resnet1d
```

Default:

```text
resnet1d
```

`cnn` uses:

```text
Conv1d -> BatchNorm -> ReLU -> MaxPool
Conv1d -> BatchNorm -> ReLU -> MaxPool
Conv1d -> BatchNorm -> ReLU
AdaptiveAvgPool -> Linear binary head
```

`lstm` uses a one-layer bidirectional LSTM over the 512 time steps.

`resnet1d` uses residual 1D convolution blocks over the IMU sequence.

The current all-data evaluation is 5-fold subject-level cross-validation.
Each fold is trained through PyTorch Lightning, which owns the training loop,
optimizer stepping, accelerator handling, and prediction loop.

## Run

Use the miniconda Python where `h5py` and `torch` were installed:

```bash
cd /data/hwu/binary_patient_classifier
/home/student/hwu/miniconda3/bin/python3 raw_imu_deep_classifier.py \
  --trial-index trial_index_all_extracted.csv \
  --array-dir raw_imu_arrays_all_extracted_512 \
  --cv-mode subject-kfold \
  --num-folds 5
```

Choose another model:

```bash
/home/student/hwu/miniconda3/bin/python3 raw_imu_deep_classifier.py \
  --trial-index trial_index_all_extracted.csv \
  --array-dir raw_imu_arrays_all_extracted_512 \
  --cv-mode subject-kfold \
  --num-folds 5 \
  --model lstm \
  --output-dir raw_imu_deep_results_all_extracted_lstm_5fold

/home/student/hwu/miniconda3/bin/python3 raw_imu_deep_classifier.py \
  --trial-index trial_index_all_extracted.csv \
  --array-dir raw_imu_arrays_all_extracted_512 \
  --cv-mode subject-kfold \
  --num-folds 5 \
  --model cnn \
  --output-dir raw_imu_deep_results_all_extracted_cnn_5fold

/home/student/hwu/miniconda3/bin/python3 raw_imu_deep_classifier.py \
  --trial-index trial_index_all_extracted.csv \
  --array-dir raw_imu_arrays_all_extracted_512 \
  --cv-mode subject-kfold \
  --num-folds 5 \
  --model resnet1d \
  --output-dir raw_imu_deep_results_all_extracted_resnet1d_5fold
```

If `imu.npy` and `gt.npy` are missing, the training script can still build them
from the trial index. The explicit extraction script is preferred so data
preparation and training are separate.

```text
raw_imu_arrays_all_extracted_512/imu.npy
raw_imu_arrays_all_extracted_512/gt.npy
```

## Outputs

Results are saved to:

```text
raw_imu_deep_results_all_extracted_5fold/
```

Files:

- `channels_used.csv`
- `trial_predictions.csv`
- `subject_predictions.csv`
- `metrics.json`
- `run_summary.md`

## Current Standard Result

Standard run:

```text
model:  resnet1d
epochs: 10
device: CPU
```

```text
Accuracy:          1.0000
Balanced accuracy: 1.0000
ROC-AUC:           1.0000
Confusion matrix:  TN=71, FP=0, FN=0, TP=96
```

This is a technical proof of concept, not a clinically validated model.

The perfect score should be treated cautiously because the subset is small and
may contain protocol/session differences between patient and normal groups.
