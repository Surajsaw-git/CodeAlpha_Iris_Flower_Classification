# Model Comparison Report

> Generated: 2026-06-30 00:35:36

## Summary Table

| Model | Test Accuracy | F1 Score | Precision | Recall | CV Mean | CV Std |
|---|---|---|---|---|---|---|
| Logistic Regression ⭐ | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9656 | 0.0506 |
| Decision Tree | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9319 | 0.0591 |
| Random Forest | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9319 | 0.0591 |
| KNN | 0.9333 | 0.9327 | 0.9444 | 0.9333 | 0.9572 | 0.0476 |
| SVM | 0.9667 | 0.9666 | 0.9697 | 0.9667 | 0.9652 | 0.0696 |

> ⭐ **Best Model**: Logistic Regression

## Best Hyperparameters

Model: **Logistic Regression**

```json
{
  "C": 1.0,
  "max_iter": 500,
  "solver": "lbfgs"
}
```

## Cross-Validation Details

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9583 | 1.0000 | 1.0000 | 1.0000 | 0.8696 | 0.9656 |
| Decision Tree | 0.9583 | 0.9167 | 0.9583 | 1.0000 | 0.8261 | 0.9319 |
| Random Forest | 0.9583 | 0.9167 | 0.9583 | 1.0000 | 0.8261 | 0.9319 |
| KNN | 1.0000 | 0.9583 | 0.9583 | 1.0000 | 0.8696 | 0.9572 |
| SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8261 | 0.9652 |