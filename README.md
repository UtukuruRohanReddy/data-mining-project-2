# 🫀 AI-Based Cardiovascular Disease Prediction
### Comparative Machine Learning & Neural Network Classification

> **Data Mining — Project 2** | Python · scikit-learn · pandas · matplotlib · seaborn

---

## 👥 Group Members

| Name | Enrollment Number |
|------|-------------------|
| **U. Rohan Reddy** | 2402320145 |
| **K. Tharun** | 2402320148 |
| **V. Bhupathi Sai** | 2402320146 |

---

## 📋 Problem Statement

Cardiovascular diseases are among the major causes of mortality worldwide. Early identification of individuals who may be at risk can help support timely medical assessment and preventive healthcare planning.

This project develops an **intelligent ML-based classification system** that predicts the likelihood of cardiovascular disease using patient health records and clinical parameters.

---

## 🏗️ Models Implemented

| # | Algorithm | Type |
|---|-----------|------|
| 1 | **Decision Tree** | Rule-based Induction |
| 2 | **Naive Bayes (Gaussian)** | Bayesian Classification |
| 3 | **K-Nearest Neighbor (KNN)** | Instance-based Learning |
| 4 | **Artificial Neural Network (ANN / MLP)** | Deep Learning (128→64→32) |

---

## 📊 Dataset

**Cardiovascular Disease Dataset** — `cardio_train.csv`
- **70,000** patient records (68,743 after cleaning)
- **13 features** (11 original + 2 engineered) + 1 binary target
- Balanced classes: **50.5% No CVD / 49.5% CVD**
- Source: [Kaggle – Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)

### Features

| Feature | Description |
|---------|-------------|
| `age` | Age in years |
| `gender` | 1 = Female, 2 = Male |
| `height` | Height (cm) |
| `weight` | Weight (kg) |
| `ap_hi` | Systolic blood pressure |
| `ap_lo` | Diastolic blood pressure |
| `cholesterol` | 1=Normal, 2=Above normal, 3=Well above normal |
| `gluc` | Glucose level (same scale) |
| `smoke` | Smoking status (binary) |
| `alco` | Alcohol intake (binary) |
| `active` | Physical activity (binary) |
| `bmi` | ⚙️ **Engineered** — Body Mass Index |
| `pulse_pressure` | ⚙️ **Engineered** — ap\_hi − ap\_lo |
| `cardio` | **Target**: 0 = No CVD, 1 = CVD |

---

## 🏆 Results Summary

| Model | Accuracy | Precision | Recall | F1-Score | CV Accuracy |
|-------|:--------:|:---------:|:------:|:--------:|:-----------:|
| Decision Tree ⭐ | **72.41%** | 0.7243 | **0.7146** | **0.7194** | 0.7298 |
| Naive Bayes | 70.89% | **0.7583** | 0.6044 | 0.6727 | 0.7139 |
| KNN (K=20) | 71.93% | 0.7446 | 0.6589 | 0.6992 | 0.7219 |
| ANN (MLP 128-64-32) | 72.78% | 0.7505 | 0.6741 | 0.7102 | **0.7351** |

> ⭐ **Best Model by F1-Score: Decision Tree** (72.41% Accuracy, F1 = 0.7194)

---

## 🔑 Key Findings

### Top 3 Cardiovascular Risk Factors (Decision Tree Feature Importance)
| Rank | Feature | Importance |
|------|---------|-----------|
| 🥇 1 | `ap_hi` — Systolic Blood Pressure | **73.87%** |
| 🥈 2 | `age` — Patient Age | **12.16%** |
| 🥉 3 | `cholesterol` — Cholesterol Level | **7.08%** |

### Decision Tree Root Rule
```
IF ap_hi <= 129.5  →  Likely No CVD
IF ap_hi >  129.5  →  Likely CVD  (further refined by age & cholesterol)
```

---

## 🚀 Setup & Run

### Prerequisites
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
```

### Run the Project
```bash
python cardiovascular_prediction.py
```

> Place `cardio_train.csv` in the same folder, or update `DATASET_PATH` in the script.

---

## 📂 Project Structure

```
Data-Mining-Project-2/
│
├── cardiovascular_prediction.py     # Main project script (all 4 models)
├── cardio_train.csv                 # Dataset (place here before running)
├── README.md                        # This file
├── .gitignore
│
└── outputs/
    ├── 01_model_comparison.png      # Bar chart – all 4 metrics side-by-side
    ├── 02_confusion_matrices.png    # Confusion matrix for all 4 models
    ├── 03_feature_importance.png    # Decision Tree feature importances
    ├── 04_knn_k_tuning.png          # KNN – K value vs CV Accuracy
    ├── 05_ann_loss_curve.png        # ANN training loss curve
    ├── 06_cv_boxplot.png            # 5-Fold CV distribution (boxplot)
    └── model_comparison_results.csv # All metrics in CSV format
```

---

## 🎯 Objectives Completed

1. ✅ Analyze patient health records & identify cardiovascular risk factors
2. ✅ Data cleaning, preprocessing, encoding & feature scaling (StandardScaler)
3. ✅ Implement Decision Tree, Naive Bayes, KNN & ANN classifiers
4. ✅ Train/evaluate all 4 models — 80/20 stratified split + 5-Fold Stratified CV
5. ✅ Compare using Accuracy, Precision, Recall, F1-Score & Confusion Matrix
6. ✅ Feature importance analysis (Decision Tree)
7. ✅ Strengths, weaknesses & limitations of each algorithm
8. ✅ Conceptual Intelligent Healthcare Prediction System design

---

## 📈 Data Preprocessing Pipeline

```
Raw CSV (70,000 rows)
   │
   ├─► Drop non-informative 'id' column
   ├─► Convert age: days → years
   ├─► Remove physiologically impossible values  →  68,743 clean rows
   ├─► Feature Engineering: BMI = weight / height²,  Pulse Pressure = ap_hi − ap_lo
   ├─► Train-Test Split: 80% / 20% (stratified by target)
   └─► StandardScaler (fitted on train only → applied to test)
```

---

## 🔬 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions |
| **Precision** | Of predicted CVD, how many are truly CVD |
| **Recall** | Of actual CVD cases, how many were detected |
| **F1-Score** | Harmonic mean of Precision & Recall *(primary metric)* |
| **Confusion Matrix** | TP / TN / FP / FN full breakdown |
| **5-Fold Stratified CV** | Generalization performance estimate |

---

## 🧠 Model Strengths & Weaknesses

| Model | Strengths | Weaknesses |
|-------|-----------|------------|
| **Decision Tree** | Interpretable rules, no scaling needed | Prone to overfitting |
| **Naive Bayes** | Very fast, probabilistic output | Assumes feature independence |
| **KNN** | Non-parametric, flexible | Slow inference, memory-heavy |
| **ANN (MLP)** | Models complex non-linear patterns | Black-box, requires scaling |

---

## 🏥 Conceptual Intelligent Healthcare Prediction System

```
 ┌────────────────────────────────────────────────────────────┐
 │      INTELLIGENT CVD PREDICTION SYSTEM (Best Model)       │
 └────────────────────────────────────────────────────────────┘

   Patient EHR Data
        │
        ▼
   Preprocessing & Feature Engineering (BMI, Pulse Pressure)
        │
        ▼
   ┌─────────────────────────────────────────┐
   │          Classifier Ensemble            │
   │  Decision Tree ★ | NB | KNN | ANN      │
   └─────────────────────────────────────────┘
        │
        ▼
   Risk Score: 0–100%  +  Explanation (Rules / SHAP)
        │
        ▼
   Clinical Dashboard  →  Alert System
     ┌──────────┐              ┌────────────────────┐
     │ LOW RISK │              │    HIGH RISK       │
     │ Lifestyle│              │ Physician Referral │
     │ Guidance │              │ Urgent Assessment  │
     └──────────┘              └────────────────────┘
```

---

## 📜 License

This project is submitted as an academic assignment for the Data Mining course.

---

*Department of Computer Science | Data Mining — Project 2*
