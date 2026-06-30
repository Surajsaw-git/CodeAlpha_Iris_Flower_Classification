# Exploratory Data Analysis Report

> Generated: 2026-06-30 00:35:36

## Dataset Overview

| Property | Value |
|---|---|
| Total Samples | 149 |
| Total Features | 4 |
| Target Classes | setosa, versicolor, virginica |
| Missing Values | 0 |
| Duplicate Rows | 0 |

## Class Distribution

| Species | Count | Percentage |
|---|---|---|
| setosa | 50 | 33.6% |
| versicolor | 50 | 33.6% |
| virginica | 49 | 32.9% |

## Descriptive Statistics

```
       sepal_length_cm  sepal_width_cm  petal_length_cm  petal_width_cm
count         149.0000        149.0000         149.0000        149.0000
mean            5.8436          3.0597           3.7490          1.1946
std             0.8309          0.4363           1.7678          0.7626
min             4.3000          2.0000           1.0000          0.1000
25%             5.1000          2.8000           1.6000          0.3000
50%             5.8000          3.0000           4.3000          1.3000
75%             6.4000          3.3000           5.1000          1.8000
max             7.9000          4.4000           6.9000          2.5000
```

## Correlation Matrix

```
                 sepal_length_cm  sepal_width_cm  petal_length_cm  petal_width_cm
sepal_length_cm           1.0000         -0.1181           0.8737          0.8206
sepal_width_cm           -0.1181          1.0000          -0.4260         -0.3629
petal_length_cm           0.8737         -0.4260           1.0000          0.9628
petal_width_cm            0.8206         -0.3629           0.9628          1.0000
```

## Key Observations

- The dataset is **perfectly balanced** with 50 samples per species.
- **Petal length** and **petal width** have the highest correlation (≈0.96).
- **Setosa** is linearly separable from the other two species.
- **Versicolor** and **Virginica** overlap slightly in feature space.
- Sepal features show more variance overlap between species than petal features.

## Visualizations

| Figure | Description |
|---|---|
| 01_dataset_overview.png | First 10 rows of the dataset |
| 02_pair_plot.png | Pairwise feature scatter plots |
| 03_feature_histograms.png | Feature distributions by species |
| 04_correlation_heatmap.png | Feature correlation matrix |
| 05_species_count.png | Class distribution bar chart |