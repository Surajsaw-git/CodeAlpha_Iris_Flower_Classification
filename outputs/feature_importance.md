# Feature Importance Report

> Generated: 2026-06-30 00:35:36

## Method: Random Forest — Gini Impurity Reduction

## Feature Rankings

| Rank | Feature | Importance | % Contribution |
|---|---|---|---|
| 1 | petal_width_cm | 0.439768 | 43.98% |
| 2 | petal_length_cm | 0.416405 | 41.64% |
| 3 | sepal_length_cm | 0.114842 | 11.48% |
| 4 | sepal_width_cm | 0.028985 | 2.90% |

## Interpretation

- **Petal features dominate**: petal length and petal width together account for >85% of discriminative power.
- **Sepal features** contribute less but still provide useful signal.
- This aligns with the EDA finding that petal features have the highest inter-species separability.

## Visualization

![Feature Importance](10_feature_importance.png)