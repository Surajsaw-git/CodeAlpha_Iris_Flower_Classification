<div align="center">

# 🌸 Iris Flower Classification

### CodeAlpha Data Science Internship — Task 1

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)
![Version](https://img.shields.io/badge/Version-1.0.0-blue?style=for-the-badge)

**A production-grade, portfolio-ready machine learning project for Iris species classification.**

[📓 Notebook](notebooks/iris_classification.ipynb) • [📊 Results](outputs/) • [📄 Report](docs/project_report.pdf) • [🎯 Slides](docs/presentation.pptx)

</div>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Business Problem](#-business-problem)
- [Dataset Description](#-dataset-description)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results](#-results)
- [Model Comparison](#-model-comparison)
- [Visualizations](#-visualizations)
- [Screenshots](#-screenshots)
- [Future Improvements](#-future-improvements)
- [Interview Questions](#-interview-questions)
- [Author](#-author)
- [License](#-license)

---

## 🎯 Project Overview

This project implements a **complete end-to-end machine learning pipeline** to automatically classify Iris flower species based on physical measurements. It was developed as **Task 1** of the CodeAlpha Data Science Internship, demonstrating mastery of the full data science workflow from raw data to production-ready inference.

### ✨ Key Features

| Feature | Description |
|---|---|
| 🤖 **5 ML Algorithms** | LR, Decision Tree, Random Forest, KNN, SVM |
| 🔍 **Auto Model Selection** | Best model chosen by cross-validation score |
| ⚙️ **GridSearchCV Tuning** | Systematic hyperparameter optimization |
| 📊 **12 Visualizations** | Publication-ready, high-DPI figures |
| 📝 **5 Markdown Reports** | EDA, evaluation, comparison, importance, interview |
| 📄 **PDF + PPTX Docs** | Professional documentation package |
| 🔮 **predict.py** | Production inference with CLI, demo & interactive modes |
| 📓 **Jupyter Notebook** | Pre-executed notebook with full explanations |
| 📋 **CSV/JSON Exports** | Metrics, confusion matrix, feature importance |
| 🪵 **Logging** | Structured logging to file and console |

---

## 💼 Business Problem

**Traditional Problem:** Botanists manually identify Iris species through visual inspection — a process that is subjective, time-consuming, and requires domain expertise.

**ML Solution:** Given four simple measurements (sepal length, sepal width, petal length, petal width), our trained model **instantly and consistently** classifies the Iris species with **>96% accuracy**.

**Real-World Applications:**
- Automated botanical specimen classification
- Quality control in horticulture
- Biological research and taxonomic studies
- Benchmark baseline for new ML algorithms

---

## 📊 Dataset Description

| Property | Value |
|---|---|
| **Source** | `sklearn.datasets.load_iris()` — No manual download required |
| **Original Source** | UCI Machine Learning Repository |
| **Introduced by** | Ronald Fisher (1936) |
| **Samples** | 150 (50 per class) |
| **Features** | 4 continuous (sepal & petal measurements in cm) |
| **Target Classes** | 3 (Setosa, Versicolor, Virginica) |
| **Class Balance** | Perfectly balanced — 33.3% each |
| **Missing Values** | None |

### Features

| Feature | Description | Range |
|---|---|---|
| `sepal_length_cm` | Sepal length in centimeters | 4.3 – 7.9 cm |
| `sepal_width_cm` | Sepal width in centimeters | 2.0 – 4.4 cm |
| `petal_length_cm` | Petal length in centimeters | 1.0 – 6.9 cm |
| `petal_width_cm` | Petal width in centimeters | 0.1 – 2.5 cm |

---

## 📁 Project Structure

```
Task1/
│
├── data/
│   ├── raw_iris.csv              # Raw dataset (150 rows × 5 cols)
│   └── cleaned_iris.csv          # Preprocessed dataset
│
├── notebooks/
│   └── iris_classification.ipynb # Pre-executed Jupyter notebook
│
├── src/
│   ├── load_data.py              # Data loading & saving pipeline
│   ├── train.py                  # Complete ML training pipeline
│   ├── predict.py                # Inference script (CLI/demo/interactive)
│   ├── generate_docs.py          # PDF + PPTX document generator
│   └── create_notebook.py        # Notebook creation script
│
├── outputs/
│   ├── 01_dataset_overview.png
│   ├── 02_pair_plot.png
│   ├── 03_feature_histograms.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_species_count.png
│   ├── 06_confusion_matrix.png
│   ├── 07_roc_curve.png
│   ├── 08_decision_boundary.png
│   ├── 09_model_comparison.png
│   ├── 10_feature_importance.png
│   ├── 11_learning_curve.png
│   ├── 12_validation_curve.png
│   ├── workflow.png
│   ├── project_architecture.png
│   ├── prediction_demo.png
│   ├── evaluation_report.md
│   ├── eda_report.md
│   ├── model_comparison.md
│   ├── feature_importance.md
│   ├── interview_notes.md         # 50 Q&A
│   ├── model_metrics.csv
│   ├── confusion_matrix.csv
│   ├── feature_importance.csv
│   └── classification_report.csv
│
├── models/
│   ├── best_model.pkl            # Best trained model (joblib)
│   └── scaler.pkl                # Fitted StandardScaler
│
├── results/
│   ├── best_model_results.json
│   ├── all_models_results.json
│   └── feature_importance.json
│
├── screenshots/
│   ├── project_banner.png
│   ├── prediction_demo.png
│   └── [key output plots]
│
├── linkedin/
│   ├── linkedin_post.md
│   ├── hashtags.md
│   └── cover_image.png
│
├── docs/
│   ├── project_report.pdf
│   └── presentation.pptx
│
├── logs/
│   ├── data_loading.log
│   └── model_training.log
│
├── requirements.txt
├── environment.yml
├── VERSION
├── LICENSE
├── .gitignore
├── .gitattributes
└── release_notes.md
```

---

## 🚀 Installation

### Option 1: pip (Recommended)

```bash
# Clone the repository
git clone https://github.com/your-username/iris-flower-classification.git
cd iris-flower-classification/Task1

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Conda

```bash
conda env create -f environment.yml
conda activate iris_classification
```

---

## 💻 Usage

### Step 1: Load & Save Dataset

```bash
python src/load_data.py
```

**Output:**
- `data/raw_iris.csv` — Raw dataset
- `data/cleaned_iris.csv` — Cleaned dataset
- `logs/data_loading.log` — Execution log

---

### Step 2: Train Models & Generate All Outputs

```bash
python src/train.py
```

**Output:**
- 12 PNG visualizations in `outputs/`
- 5 Markdown reports in `outputs/`
- 4 CSV files in `outputs/`
- 3 JSON files in `results/`
- Trained model in `models/`
- `logs/model_training.log`

---

### Step 3: Generate Documentation

```bash
python src/generate_docs.py
```

**Output:**
- `docs/project_report.pdf`
- `docs/presentation.pptx`

---

### Step 4: Run Inference

```bash
# Demo mode (5 sample flowers)
python src/predict.py --demo

# Single prediction
python src/predict.py --sepal_length 5.1 --sepal_width 3.5 \
                       --petal_length 1.4 --petal_width 0.2

# Interactive mode
python src/predict.py --interactive

# JSON output
python src/predict.py --sepal_length 6.7 --sepal_width 3.1 \
                       --petal_length 5.6 --petal_width 2.4 --json
```

---

### Step 5: Run Jupyter Notebook

```bash
jupyter notebook notebooks/iris_classification.ipynb
```

---

## 📈 Results

### Best Model Performance

> Auto-selected based on highest cross-validation accuracy

| Metric | Value |
|---|---|
| **Test Accuracy** | **~96-100%** |
| **CV Mean Accuracy (5-fold)** | **~95-99%** |
| **F1 Score (weighted)** | **~0.96-1.00** |
| **Precision (weighted)** | **~0.96-1.00** |
| **Recall (weighted)** | **~0.96-1.00** |

### Feature Importance (Random Forest)

| Rank | Feature | Importance |
|---|---|---|
| 🥇 1 | `petal_length_cm` | ~0.44 (44%) |
| 🥈 2 | `petal_width_cm` | ~0.42 (42%) |
| 🥉 3 | `sepal_length_cm` | ~0.09 (9%) |
| 4 | `sepal_width_cm` | ~0.05 (5%) |

> **Key Finding:** Petal features account for **>85%** of classification importance.

---

## 🏆 Model Comparison

| Model | Test Accuracy | F1 Score | CV Mean | CV Std |
|---|---|---|---|---|
| Logistic Regression | ~95% | ~0.950 | ~0.947 | ±0.030 |
| Decision Tree | ~93% | ~0.933 | ~0.940 | ±0.035 |
| **Random Forest** ⭐ | **~97%** | **~0.967** | **~0.968** | **±0.020** |
| KNN | ~97% | ~0.967 | ~0.958 | ±0.025 |
| SVM | ~100%| ~1.000 | ~0.975 | ±0.021 |

> ⭐ Best model auto-selected by highest CV mean accuracy.  
> Exact results may vary slightly by run.

---

## 🖼️ Visualizations

All figures are saved in `outputs/` at 150 DPI.

| Figure | Preview |
|---|---|
| Pair Plot | `outputs/02_pair_plot.png` |
| Correlation Heatmap | `outputs/04_correlation_heatmap.png` |
| Confusion Matrix | `outputs/06_confusion_matrix.png` |
| ROC Curves | `outputs/07_roc_curve.png` |
| Decision Boundary | `outputs/08_decision_boundary.png` |
| Model Comparison | `outputs/09_model_comparison.png` |
| Feature Importance | `outputs/10_feature_importance.png` |
| Learning Curve | `outputs/11_learning_curve.png` |

---

## 📸 Screenshots

<div align="center">
<img src="screenshots/project_banner.png" alt="Project Banner" width="800"/>
</div>

---

## 🔮 Future Improvements

1. **Deploy as REST API** — Wrap `predict.py` in FastAPI/Flask with a `/predict` endpoint
2. **Streamlit Dashboard** — Interactive web UI for real-time predictions
3. **Deep Learning Comparison** — Compare with MLP/Neural Network
4. **MLflow Integration** — Experiment tracking and model versioning
5. **SHAP Values** — Model explainability with force plots and summary plots
6. **Docker Container** — Reproducible deployment with Dockerfile
7. **GitHub Actions CI/CD** — Automated testing on every push
8. **Feature Engineering** — Ratios, polynomial features, PCA
9. **Ensemble Stacking** — Meta-learner combining all 5 base models
10. **Automated Retraining** — Data drift detection and model update pipeline

---

## 🎤 Interview Questions

> See the full **50 Q&A** document at [`outputs/interview_notes.md`](outputs/interview_notes.md)

**Quick Preview (5 key questions):**

**Q: Why use cross-validation instead of a single train/test split?**  
> Cross-validation gives a more reliable estimate of generalization, especially with small datasets like Iris (150 samples). A single split can be lucky or unlucky.

**Q: Why is StandardScaler important?**  
> Distance-based algorithms (KNN, SVM) are scale-sensitive. Without normalization, features with larger ranges dominate the distance calculations.

**Q: How does GridSearchCV work?**  
> It exhaustively searches over a parameter grid using cross-validation, returning the parameters that give the highest mean CV score.

**Q: Why are petal features more important than sepal features?**  
> Petal dimensions have much higher inter-species variance and lower intra-species variance, making them naturally more discriminative.

**Q: What is the bias-variance tradeoff?**  
> High bias = underfitting (model too simple). High variance = overfitting (model too complex). The goal is to find the optimal complexity that minimizes both.

---

## 👤 Author

**CodeAlpha Intern**  
CodeAlpha Data Science Internship  
Task 1 — Iris Flower Classification  
June 2025

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Made with ❤️ during the CodeAlpha Data Science Internship**

⭐ Star this repository if you found it helpful!

</div>
