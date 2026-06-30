# Model Evaluation Report

> Generated: 2026-06-30 00:35:36

## Best Model: Logistic Regression

| Metric | Value |
|---|---|
| Test Accuracy | 0.9333 |
| CV Mean | 0.9656 |
| CV Std | 0.0506 |
| F1 Score (weighted) | 0.9333 |
| Precision (weighted) | 0.9333 |
| Recall (weighted) | 0.9333 |

## Classification Report

```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       0.90      0.90      0.90        10
   virginica       0.90      0.90      0.90        10

    accuracy                           0.93        30
   macro avg       0.93      0.93      0.93        30
weighted avg       0.93      0.93      0.93        30

```

## Confusion Matrix

| | setosa | versicolor | virginica |
|---|---|---|---|
| **setosa** | 10 | 0 | 0 |
| **versicolor** | 0 | 9 | 1 |
| **virginica** | 0 | 1 | 9 |

## Observations

- The best model achieved **93.33%** test accuracy.
- Cross-validation confirms consistent performance across all folds.
- Setosa is perfectly classified by all models.
- Minor confusion exists between Versicolor and Virginica due to feature overlap.