# Binary Patient Classifier Run Summary

This is a technical proof of concept, not a clinically validated model.

## Data

- Normal subjects: 17
- Patient subjects: 25
- Trial samples: 338
- Input files: extracted `Walk_trials.csv` only
- Raw `.h5` files: not used

## Metrics

- Accuracy: 0.8018
- Balanced accuracy: 0.8337
- ROC-AUC: 0.9251276233692569
- Patient precision: 0.9625
- Patient recall: 0.7163
- Patient F1-score: 0.8213
- Confusion matrix: {'tn': 117, 'fp': 6, 'fn': 61, 'tp': 154}
