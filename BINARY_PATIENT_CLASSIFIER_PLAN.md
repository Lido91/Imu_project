# Binary Patient Detection Baseline Plan

## Goal

Build a small proof-of-concept binary classifier that detects patient subjects from APDM IMU exports.

- Patient class: `CIP*` subjects from `HSC Data/Yi_CIPN-F APDM IMU Files`
- Normal class: `BSNC*` subjects from `HSC Data/Yi_BSWAID APDM IMU Files`
- Label mapping: patient = `1`, normal/control = `0`
- First version uses only extracted APDM CSV features, not raw `.h5` files.

## Data Subset

Use a fixed small subset so the experiment is easy to audit.

- Normal subjects: `BSNC027` through `BSNC036`
- Patient subjects: `CIP001` through `CIP010`
- Task: `Walk_trials.csv` only
- Do not unzip archives for this baseline.
- Include all already-extracted visits/sessions for the selected subjects.

## Feature Strategy

Each row of a `Walk_trials.csv` file is one trial sample.

Keep numeric APDM feature columns and exclude text/metadata columns such as:

- subject group and subject ID
- subject name/date fields
- record date/time
- condition
- file name
- trial notes
- analysis log

Preserve metadata for debugging and output:

- subject ID
- source group
- label
- condition
- file name
- CSV path

Normalize walking condition names into broad groups:

- `normal_walk`: `Normal`, `Normal Pace`, `Normal Walk`
- `fast_walk`: `Fast`, `Fast Pace`, `Fast Walk`
- `wwht`: `WWHT Horz`, `WWHT - Horizonatal`, `WWHT`

## Model And Evaluation

Use a deterministic NumPy logistic-regression baseline:

- median imputation for missing values
- standard scaling from training data only
- class-balanced sample weights
- leave-one-subject-out cross-validation

Report:

- accuracy
- balanced accuracy
- ROC-AUC
- confusion matrix
- per-subject mean patient probability

## Outputs

The implementation should write outputs to `binary_patient_results/`:

- `features_used.csv`
- `trial_predictions.csv`
- `subject_predictions.csv`
- `metrics.json`
- `run_summary.md`

## Acceptance Criteria

- The script discovers both patient and normal extracted CSVs.
- At least 5 subjects per class are loaded.
- Splits are by subject, never by trial.
- The model trains and evaluates without requiring `pandas`, `sklearn`, or raw HDF5 readers.
- The output files are deterministic for the same inputs and seed.
- The report clearly states that this is a technical proof of concept, not a clinically validated model.
