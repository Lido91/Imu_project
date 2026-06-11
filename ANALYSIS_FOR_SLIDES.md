# Binary Patient Detection: Result Analysis for Slides

## 1. Experiment Overview

This proof-of-concept experiment tests whether APDM-exported walking features can separate patient subjects from normal controls.

- Patient group: `CIP*` subjects from `Yi_CIPN-F APDM IMU Files`
- Normal/control group: `BSNC*` subjects from `Yi_BSWAID APDM IMU Files`
- Input data: extracted `Walk_trials.csv` files only
- Raw IMU `.h5` files were not used
- Model target: binary classification
  - `0`: normal/control
  - `1`: patient

This is a technical feasibility baseline, not a clinically validated diagnostic model.

## 2. Dataset Used

The baseline intentionally uses a small extracted subset.

| Group | Subjects | Trial samples |
|---|---:|---:|
| Normal/control | 10 | 71 |
| Patient | 9 | 96 |
| Total | 19 | 167 |

Normal subjects:

```text
BSNC027, BSNC028, BSNC029, BSNC030, BSNC031,
BSNC032, BSNC033, BSNC034, BSNC035, BSNC036
```

Patient subjects:

```text
CIP001, CIP002, CIP003, CIP004, CIP005,
CIP006, CIP007, CIP009, CIP010
```

`CIP008` was part of the planned numeric range, but no extracted `Walk_trials.csv` was found for it in the current data layout, so it was not included.

The final feature matrix contained:

- 167 trial rows
- 134 numeric APDM walking features
- subject-level leave-one-subject-out evaluation

## 3. Model Setup

The model is a lightweight NumPy logistic-regression baseline.

Pipeline:

1. Load extracted `Walk_trials.csv`
2. Keep only numeric APDM gait features
3. Remove metadata/text columns such as subject ID, file name, condition, notes, and analysis log
4. Median-impute missing values using training data only
5. Standardize features using training data only
6. Train a class-balanced logistic regression model
7. Evaluate with leave-one-subject-out cross-validation

The split is subject-level, not trial-level. This is important because trial-level random splits would leak subject identity across train and test.

## 4. Main Results

Trial-level performance:

| Metric | Value |
|---|---:|
| Accuracy | 0.9222 |
| Balanced accuracy | 0.9286 |
| ROC-AUC | 0.9827 |
| Patient recall / sensitivity | 0.8854 |
| Normal recall / specificity | 0.9718 |

Confusion matrix:

|  | Predicted normal | Predicted patient |
|---|---:|---:|
| True normal | 69 | 2 |
| True patient | 11 | 85 |

Interpretation:

- The model separates the two groups well on this small subset.
- False positives are low: only 2 normal trials were classified as patient.
- False negatives are higher: 11 patient trials were classified as normal.
- The subject-level means were all on the correct side of the threshold, even though some individual patient trials were misclassified.

## 5. Subject-Level Pattern

All 19 evaluated subjects were correctly classified after averaging trial-level patient probabilities by subject.

Normal subjects had low mean patient probability:

| Subject | Mean patient probability |
|---|---:|
| BSNC036 | 0.013 |
| BSNC033 | 0.020 |
| BSNC031 | 0.031 |
| BSNC028 | 0.084 |
| BSNC030 | 0.108 |
| BSNC027 | 0.115 |
| BSNC034 | 0.131 |
| BSNC032 | 0.171 |
| BSNC029 | 0.206 |
| BSNC035 | 0.265 |

Patient subjects had high mean patient probability:

| Subject | Mean patient probability |
|---|---:|
| CIP006 | 0.730 |
| CIP005 | 0.791 |
| CIP003 | 0.820 |
| CIP001 | 0.856 |
| CIP010 | 0.970 |
| CIP007 | 0.978 |
| CIP002 | 0.985 |
| CIP004 | 0.987 |
| CIP009 | 0.993 |

This suggests that subject-level aggregation is more stable than individual-trial classification.

## 6. Condition-Level Performance

Walking trials were grouped into broad condition categories.

| Condition group | Trials | Patients | Controls | Accuracy | Mean patient probability |
|---|---:|---:|---:|---:|---:|
| `fast_walk` | 46 | 28 | 18 | 0.9348 | 0.5457 |
| `normal_walk` | 57 | 39 | 18 | 0.8772 | 0.6274 |
| `wwht` | 46 | 29 | 17 | 0.9565 | 0.6379 |
| `other_walk` | 18 | 0 | 18 | 0.9444 | 0.0519 |

Interpretation:

- `wwht` had the highest condition-level accuracy.
- `normal_walk` had the lowest condition-level accuracy, but still performed well.
- `other_walk` exists only in the normal/control group in this subset, so it should be treated carefully. It may reflect protocol mismatch rather than disease signal.

For slide reporting, the cleanest comparison should emphasize shared conditions:

- normal walking
- fast walking
- WWHT/head-turn walking

## 7. Key Takeaways

Main message:

> A simple model using processed APDM walking features can separate the small patient and normal-control subset with strong preliminary performance.

Supporting points:

- The model used only CSV-derived APDM gait features, not raw IMU time series.
- Subject-level evaluation avoids direct trial leakage.
- Trial-level ROC-AUC was high at 0.9827.
- Subject-level average probabilities separated all evaluated subjects correctly.
- The result supports further development on a larger, cleaner, protocol-aligned dataset.

## 8. Important Limitations

These results should not be overclaimed.

- The dataset subset is small: 19 evaluated subjects.
- Only extracted files were used; zipped exports were not processed.
- The patient and normal groups come from different folders and may have protocol/date/session differences.
- Some condition names differ across groups and were normalized manually.
- `other_walk` appears only in controls in this subset and could introduce protocol bias.
- The model was evaluated for technical feasibility, not clinical validity.
- No external validation set was used.
- No raw IMU `.h5` sequence modeling was performed.

## 9. Suggested Slide Structure

Recommended 6-slide version:

1. **Problem**
   - Goal: distinguish CIPN patient subjects from normal controls using APDM IMU walking data.

2. **Data**
   - Show patient vs normal folders.
   - Mention `Walk_trials.csv`, 19 subjects, 167 trials, 134 features.

3. **Pipeline**
   - CSV loading -> numeric APDM features -> subject-level split -> logistic regression -> predictions.

4. **Main Results**
   - Table with accuracy, balanced accuracy, ROC-AUC, sensitivity, specificity.
   - Confusion matrix.

5. **Subject-Level Separation**
   - Bar plot of mean patient probability per subject.
   - Controls should be below 0.5; patients above 0.5.

6. **Limitations And Next Steps**
   - Small subset, protocol mismatch, zipped data not included.
   - Next: process all exports, align conditions, add robust validation, compare CSV vs raw H5 models.

## 10. Suggested Figures

Useful figures for slides:

- Confusion matrix heatmap
- Bar chart of mean patient probability by subject
- ROC curve
- Condition-level accuracy bar chart
- Simple pipeline diagram

Suggested caption:

> Leave-one-subject-out evaluation on a small extracted subset shows promising separation between CIPN patient and normal-control subjects using APDM walking metrics.

## 11. Next-Step Plan

Recommended next implementation steps:

1. Include all zipped APDM exports without manually extracting them.
2. Restrict analysis to matched walking conditions across groups.
3. Add a subject-level final classifier by aggregating trial probabilities.
4. Add model interpretability, such as feature coefficients or permutation importance.
5. Compare this CSV-feature baseline against raw `.h5` IMU sequence models.
6. Create plots directly from `trial_predictions.csv` and `subject_predictions.csv` for slides.

## 12. Raw IMU Deep Learning Follow-Up

A direct raw-IMU deep learning baseline was also implemented after installing `h5py` and `torch`.

Input:

- Raw APDM `.h5` files matched to the same 167 walking trials
- Six sensor locations:
  - left foot
  - right foot
  - lumbar
  - sternum
  - left wrist
  - right wrist
- Signals:
  - accelerometer xyz
  - gyroscope xyz
- Total input channels:
  - `6 sensors x 2 signals x 3 axes = 36 channels`
- Each trial was resampled to 512 time steps.

Models:

- `cnn`: small 1D CNN
- `lstm`: bidirectional LSTM baseline
- `resnet1d`: residual 1D CNN baseline
- CPU training
- Leave-one-subject-out cross-validation
- Same 19 subjects and 167 trials as the CSV baseline

The standard raw IMU result below uses `resnet1d`.

| Model | Input | Accuracy | Balanced accuracy | ROC-AUC | Confusion matrix |
|---|---|---:|---:|---:|---|
| CSV baseline | APDM processed walking features | 0.9222 | 0.9286 | 0.9827 | TN=69, FP=2, FN=11, TP=85 |
| Raw IMU ResNet1D | Raw accelerometer + gyroscope | 1.0000 | 1.0000 | 1.0000 | TN=71, FP=0, FN=0, TP=96 |

Interpretation:

- Direct raw IMU sequence modeling performed very strongly on this small subset.
- The raw model reduced patient false negatives from 11 to 0 at trial level.
- The standard ResNet1D run made no false positive normal-control trials.
- This suggests raw time-series information may add discriminative signal beyond APDM summary metrics.

Important caution:

- The dataset is still very small.
- The model has many more degrees of freedom than logistic regression.
- A perfect score on this small subset is a warning sign that more validation is needed.
- The result may reflect protocol/session/site differences, not only disease biology.
- This should be presented as a promising feasibility result, not final clinical evidence.

Suggested slide message:

> Direct raw IMU modeling with ResNet1D improved preliminary leave-one-subject-out performance compared with APDM summary features, but the perfect small-subset score requires validation on a larger and protocol-matched cohort.
