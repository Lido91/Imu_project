# Binary Patient Classifier

This directory contains two baselines for binary patient detection from APDM IMU data.

- CSV baseline: uses APDM processed `Walk_trials.csv` gait features.
- Raw IMU deep baseline: extracts APDM raw `.h5` accelerometer and gyroscope sequences into `imu.npy` and `gt.npy`, then trains from those arrays.

Labels:

```text
normal/control = 0  (BSNC*)
patient        = 1  (CIP*)
```

The current experiments use walking trials only.

## Environment

Use this Python environment:

```bash
/home/student/hwu/miniconda3/bin/python3
```

Required packages for raw IMU deep learning:

```text
h5py
lightning
torch
numpy
```

They were installed into the miniconda Python during setup.

Check:

```bash
/home/student/hwu/miniconda3/bin/python3 - <<'PY'
import h5py, lightning, torch, numpy
print("h5py", h5py.__version__)
print("lightning", lightning.__version__)
print("torch", torch.__version__)
print("cuda available:", torch.cuda.is_available())
PY
```

Current note: CUDA may not be available on the lab machine depending on the installed PyTorch wheel and driver. CPU training works, but 5-fold deep models are slower on CPU.

## Directory Layout

Important files:

```text
binary_patient_classifier.py          # CSV-feature baseline
raw_imu_deep_classifier.py            # raw IMU deep-learning baseline
extract_raw_imu_arrays.py             # extracts raw H5 trials into imu.npy and gt.npy
build_walk_trial_index.py             # builds small or more-data trial indexes
unzip_dataset_archives.py             # extracts all dataset zip archives
BINARY_PATIENT_CLASSIFIER_PLAN.md     # original baseline plan
ANALYSIS_FOR_SLIDES.md                # result analysis for slides
RAW_IMU_DEEP_LEARNING_README.md       # raw IMU details
```

Existing result directories:

```text
binary_patient_results/               # CSV baseline results
raw_imu_deep_results/                 # standard raw IMU ResNet1D results
```

## Baseline 1: CSV APDM Feature Model

This uses APDM processed walking metrics from `Walk_trials.csv`.

Run:

```bash
cd /data/hwu/binary_patient_classifier
/home/student/hwu/miniconda3/bin/python3 binary_patient_classifier.py
```

Output:

```text
binary_patient_results/
```

Current result:

```text
Subjects: 19
Trials:   167
Features: 134 numeric APDM walking features
Accuracy: 0.9222
Balanced accuracy: 0.9286
ROC-AUC: 0.9827
Confusion matrix: TN=69, FP=2, FN=11, TP=85
```

## Full All-Data Raw IMU Run

This is the current workflow requested for the all-data 5-fold run.

Step 1: unzip all APDM dataset archives.

Preview first:

```bash
cd /data/hwu/binary_patient_classifier
/home/student/hwu/miniconda3/bin/python3 unzip_dataset_archives.py \
  "/data/hwu/HSC Data" \
  --dry-run
```

Run the extraction:

```bash
/home/student/hwu/miniconda3/bin/python3 unzip_dataset_archives.py \
  "/data/hwu/HSC Data"
```

If running locally on this machine, use:

```bash
cd /Users/lido/Workplace/binary_patient_classifier
/opt/miniconda3/bin/python unzip_dataset_archives.py \
  "/Users/lido/Data/HSC Data" \
  --dry-run

/opt/miniconda3/bin/python unzip_dataset_archives.py \
  "/Users/lido/Data/HSC Data"
```

Step 2: build an index over every extracted walking trial that has a matching raw `.h5`.

```bash
/home/student/hwu/miniconda3/bin/python3 build_walk_trial_index.py \
  --mode all-extracted \
  --output trial_index_all_extracted.csv
```

Expected output:

```text
trial_index_all_extracted.csv
```

Step 3: extract raw IMU arrays.

```bash
/home/student/hwu/miniconda3/bin/python3 extract_raw_imu_arrays.py \
  --trial-index trial_index_all_extracted.csv \
  --output-dir raw_imu_arrays_all_extracted_512 \
  --target-len 512 \
  --overwrite
```

Expected output:

```text
raw_imu_arrays_all_extracted_512/imu.npy
raw_imu_arrays_all_extracted_512/gt.npy
raw_imu_arrays_all_extracted_512/trial_metadata.csv
raw_imu_arrays_all_extracted_512/channels_used.csv
raw_imu_arrays_all_extracted_512/metadata.json
raw_imu_arrays_all_extracted_512/label_summary.json
```

`imu.npy` has shape:

```text
num_trials x 36 channels x 512 time steps
```

`gt.npy` has shape:

```text
num_trials
```

Step 4: run 5-fold subject-level cross-validation on all data.

```bash
/home/student/hwu/miniconda3/bin/python3 raw_imu_deep_classifier.py \
  --trial-index trial_index_all_extracted.csv \
  --array-dir raw_imu_arrays_all_extracted_512 \
  --cv-mode subject-kfold \
  --num-folds 5 \
  --model resnet1d \
  --epochs 10 \
  --batch-size 16 \
  --output-dir raw_imu_deep_results_all_extracted_resnet1d_5fold
```

Run the other deep models on the same extracted data:

```bash
/home/student/hwu/miniconda3/bin/python3 raw_imu_deep_classifier.py \
  --trial-index trial_index_all_extracted.csv \
  --array-dir raw_imu_arrays_all_extracted_512 \
  --cv-mode subject-kfold \
  --num-folds 5 \
  --model cnn \
  --epochs 10 \
  --batch-size 16 \
  --output-dir raw_imu_deep_results_all_extracted_cnn_5fold

/home/student/hwu/miniconda3/bin/python3 raw_imu_deep_classifier.py \
  --trial-index trial_index_all_extracted.csv \
  --array-dir raw_imu_arrays_all_extracted_512 \
  --cv-mode subject-kfold \
  --num-folds 5 \
  --model lstm \
  --epochs 10 \
  --batch-size 16 \
  --output-dir raw_imu_deep_results_all_extracted_lstm_5fold
```

Step 5: or run the full pipeline with one script.

```bash
PYTHON_BIN=/home/student/hwu/miniconda3/bin/python3 \
DATA_ROOT="/data/hwu/HSC Data" \
UNZIP_DATA=1 \
WANDB_PROJECT=binary-patient-classifier \
DEVICE=auto \
EPOCHS=10 \
BATCH_SIZE=16 \
NUM_FOLDS=5 \
./run_all_models.sh
```

Set `UNZIP_DATA=0` if the archives are already extracted. Set `WANDB_PROJECT=""` if you do not want online logging.

## Raw IMU Details

This directly reads raw APDM `.h5` files matched to the same small subset as the CSV baseline.
Training is managed with PyTorch Lightning. The current all-data run uses 5-fold subject-level CV; the older small-subset run used leave-one-subject-out CV.

Input tensor per trial:

```text
36 channels x 512 time steps
```

Channels:

```text
6 sensor locations x 2 signals x 3 axes
```

Sensor locations:

```text
LEFT_FOOT
RIGHT_FOOT
LUMBAR
STERNUM
LEFT_WRIST
RIGHT_WRIST
```

Signals:

```text
Accelerometer xyz
Gyroscope xyz
```

Supported models:

```text
cnn
lstm
resnet1d
```

Recommended baseline:

```text
resnet1d
```

Older small-subset ResNet1D result:

```text
Subjects: 19
Trials:   167
Channels: 36
Accuracy: 1.0000
Balanced accuracy: 1.0000
ROC-AUC: 1.0000
Confusion matrix: TN=71, FP=0, FN=0, TP=96
```

This perfect score should be treated cautiously because the subset is small.

## Older More-Data Notes

The small subset uses only:

```text
normal:  BSNC027-BSNC036
patient: CIP001-CIP010, excluding missing extracted CIP008
```

Use the full workflow above for the current all-data run. It unzips first, builds `trial_index_all_extracted.csv`, extracts `imu.npy` and `gt.npy`, then runs 5-fold CV.

## Rebuild the Small Index Explicitly

The raw script can still use the existing CSV-baseline `trial_predictions.csv`, but if you want a clean standalone small trial index:

```bash
/home/student/hwu/miniconda3/bin/python3 build_walk_trial_index.py \
  --mode small \
  --output trial_index_small.csv
```

Then run:

```bash
/home/student/hwu/miniconda3/bin/python3 raw_imu_deep_classifier.py \
  --trial-index trial_index_small.csv \
  --array-dir raw_imu_arrays_small_512 \
  --model resnet1d \
  --output-dir raw_imu_deep_results_small_resnet1d
```

## Evaluation

Current all-data raw IMU runs use:

```text
5-fold subject-level cross-validation
```

Each fold:

```text
test  = all walking trials from the held-out subjects in that fold
train = all walking trials from the remaining subjects
```

The final accuracy is pooled over all test-fold trial predictions.

There is no separate validation set in the current setup.

## Output Files

Each deep run writes:

```text
channels_used.csv
trial_predictions.csv
subject_predictions.csv
metrics.json
run_summary.md
```

Key files for slides:

```text
metrics.json
subject_predictions.csv
trial_predictions.csv
ANALYSIS_FOR_SLIDES.md
```

## Important Cautions

Do not overclaim the current result.

- The current subset is small.
- Patient and control data may differ in protocol, date, session, or export workflow.
- Perfect or near-perfect scores may reflect dataset/protocol separation, not only disease biology.
- More-data experiments should prioritize matched walking conditions:
  - `normal_walk`
  - `fast_walk`
  - `wwht`
- `other_walk` should be analyzed carefully because it may exist in only one group.

Recommended slide language:

```text
Raw IMU deep learning shows strong feasibility on the current extracted APDM walking subset, but larger protocol-matched validation is required.
```
