"""
==============================================================================
AI-Based Cardiovascular Disease Prediction
Comparative Machine Learning and Neural Network Classification
==============================================================================
Models: Decision Tree | Naive Bayes | KNN | ANN (MLP)
Dataset: cardio_train.csv (Kaggle - Cardiovascular Disease Dataset)
==============================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path

# ─── Matplotlib / Seaborn (graceful fallback if not installed) ───────────────
try:
    import matplotlib
    matplotlib.use('Agg')          # non-interactive backend – saves to file
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT = True
    print("[INFO] matplotlib & seaborn available – plots will be saved as PNG.")
except ImportError:
    PLOT = False
    print("[WARN] matplotlib/seaborn not installed – skipping all plots.")

# ─── Sklearn imports ─────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing   import StandardScaler
from sklearn.tree            import DecisionTreeClassifier, export_text
from sklearn.naive_bayes     import GaussianNB
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.neural_network  import MLPClassifier
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ─── Output directory ────────────────────────────────────────────────────────
OUT_DIR = Path(r"c:\Users\rohan\OneDrive\Desktop\LINKDIN\Data Mining\outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = r"c:\Users\rohan\OneDrive\Desktop\LINKDIN\Data Mining\cardio_train.csv"

DIVIDER  = "=" * 70
DIVIDER2 = "-" * 70

# =============================================================================
# 1. DATA LOADING & EXPLORATION
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 1 – DATA LOADING & EXPLORATION")
print(DIVIDER)

df = pd.read_csv(DATASET_PATH, sep=';')
print(f"\n  Dataset shape : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\n  Columns       : {list(df.columns)}")
print(f"\n  First 5 rows:")
print(df.head().to_string(index=False))
print(f"\n  Data Types:")
print(df.dtypes.to_string())
print(f"\n  Statistical Summary:")
print(df.describe().round(2).to_string())

# =============================================================================
# 2. DATA PREPROCESSING
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 2 – DATA PREPROCESSING")
print(DIVIDER)

# 2a. Missing values
missing = df.isnull().sum()
print(f"\n  Missing values per column:")
print(missing.to_string())
df.dropna(inplace=True)
print(f"\n  After dropping NaN rows: {df.shape[0]:,} rows")

# 2b. Drop ID column (non-informative)
if 'id' in df.columns:
    df.drop(columns=['id'], inplace=True)
    print("  Dropped 'id' column.")

# 2c. Convert age from days to years
df['age'] = (df['age'] / 365.25).round(1)
print("  Converted 'age' from days → years.")

# 2d. Remove physiologically impossible values
before = len(df)
df = df[
    (df['ap_hi'] >= 60)  & (df['ap_hi']  <= 300) &
    (df['ap_lo'] >= 40)  & (df['ap_lo']  <= 200) &
    (df['height'] >= 100) & (df['height'] <= 250) &
    (df['weight'] >= 30)  & (df['weight'] <= 250)
]
after = len(df)
print(f"  Removed {before - after:,} rows with impossible physiological values.")
print(f"  Clean dataset: {df.shape[0]:,} rows")

# 2e. Feature engineering
df['bmi'] = (df['weight'] / ((df['height'] / 100) ** 2)).round(2)
df['pulse_pressure'] = df['ap_hi'] - df['ap_lo']
print("  Added engineered features: 'bmi', 'pulse_pressure'")

# 2f. Class distribution
target_counts = df['cardio'].value_counts()
print(f"\n  Target distribution:")
print(f"    Non-Cardiovascular (0): {target_counts.get(0,0):,}  "
      f"({target_counts.get(0,0)/len(df)*100:.1f}%)")
print(f"    Cardiovascular     (1): {target_counts.get(1,0):,}  "
      f"({target_counts.get(1,0)/len(df)*100:.1f}%)")

# =============================================================================
# 3. FEATURE SELECTION & TRAIN-TEST SPLIT
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 3 – FEATURE SELECTION & TRAIN-TEST SPLIT")
print(DIVIDER)

FEATURE_COLS = ['age','gender','height','weight','ap_hi','ap_lo',
                'cholesterol','gluc','smoke','alco','active',
                'bmi','pulse_pressure']
TARGET_COL   = 'cardio'

X = df[FEATURE_COLS]
y = df[TARGET_COL]

print(f"\n  Features used ({len(FEATURE_COLS)}): {FEATURE_COLS}")
print(f"  Target       : {TARGET_COL}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n  Train set: {X_train.shape[0]:,} samples")
print(f"  Test  set: {X_test.shape[0]:,} samples")

# 3a. Feature scaling (required for KNN & ANN)
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print("  StandardScaler fitted on training data and applied to test data.")

# =============================================================================
# 4. HELPER FUNCTIONS
# =============================================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(name, model, X_tr, X_te, y_tr, y_te, use_scaled=False):
    """Train, predict, and return a metrics dict."""
    _Xtr = X_train_sc if use_scaled else X_tr
    _Xte = X_test_sc  if use_scaled else X_te

    model.fit(_Xtr, y_tr)
    y_pred = model.predict(_Xte)

    acc  = accuracy_score (y_te, y_pred)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec  = recall_score   (y_te, y_pred, zero_division=0)
    f1   = f1_score       (y_te, y_pred, zero_division=0)
    cm   = confusion_matrix(y_te, y_pred)

    cv_X = X_train_sc if use_scaled else X_tr
    cv_scores = cross_val_score(model, cv_X, y_tr, cv=cv, scoring='accuracy')

    return {
        'name'      : name,
        'model'     : model,
        'y_pred'    : y_pred,
        'accuracy'  : acc,
        'precision' : prec,
        'recall'    : rec,
        'f1'        : f1,
        'cv_mean'   : cv_scores.mean(),
        'cv_std'    : cv_scores.std(),
        'cm'        : cm,
        'report'    : classification_report(y_te, y_pred,
                          target_names=['No CVD','CVD'])
    }

def print_metrics(r):
    print(f"\n  {'Model':<30}: {r['name']}")
    print(f"  {'Accuracy':<30}: {r['accuracy']:.4f}  ({r['accuracy']*100:.2f}%)")
    print(f"  {'Precision':<30}: {r['precision']:.4f}")
    print(f"  {'Recall':<30}: {r['recall']:.4f}")
    print(f"  {'F1-Score':<30}: {r['f1']:.4f}")
    print(f"  {'CV Accuracy (5-Fold)':<30}: {r['cv_mean']:.4f} ± {r['cv_std']:.4f}")
    print(f"\n  Classification Report:\n{r['report']}")
    print(f"  Confusion Matrix:")
    print(f"              Predicted 0   Predicted 1")
    print(f"  Actual 0  :   {r['cm'][0][0]:>8,}    {r['cm'][0][1]:>8,}")
    print(f"  Actual 1  :   {r['cm'][1][0]:>8,}    {r['cm'][1][1]:>8,}")

# =============================================================================
# 5. MODEL 1 – DECISION TREE CLASSIFIER
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 4 – MODEL 1: DECISION TREE INDUCTION")
print(DIVIDER)

dt_model = DecisionTreeClassifier(
    max_depth=8, min_samples_split=50, min_samples_leaf=20,
    criterion='gini', random_state=42
)
r_dt = evaluate_model("Decision Tree", dt_model,
                       X_train, X_test, y_train, y_test, use_scaled=False)
print_metrics(r_dt)

print("\n  Decision Tree Rules (top 4 levels):")
print(export_text(r_dt['model'], feature_names=FEATURE_COLS, max_depth=4))

# Feature Importances
feat_imp_dt = pd.Series(r_dt['model'].feature_importances_, index=FEATURE_COLS)
feat_imp_dt = feat_imp_dt.sort_values(ascending=False)
print("  Feature Importances (Decision Tree):")
for f, v in feat_imp_dt.items():
    bar = "█" * int(v * 50)
    print(f"    {f:<20} {v:.4f}  {bar}")

# =============================================================================
# 6. MODEL 2 – NAIVE BAYES (GAUSSIAN)
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 5 – MODEL 2: BAYESIAN CLASSIFICATION (Naive Bayes)")
print(DIVIDER)

nb_model = GaussianNB()
r_nb = evaluate_model("Naive Bayes (Gaussian)", nb_model,
                       X_train, X_test, y_train, y_test, use_scaled=False)
print_metrics(r_nb)

# =============================================================================
# 7. MODEL 3 – K-NEAREST NEIGHBORS
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 6 – MODEL 3: K-NEAREST NEIGHBOR (KNN)")
print(DIVIDER)

# Find best K using cross-validation
print("  Tuning K (1–20) via 5-Fold CV on training set …")
k_scores = {}
for k in range(1, 21):
    knn_tmp = KNeighborsClassifier(n_neighbors=k)
    s = cross_val_score(knn_tmp, X_train_sc, y_train, cv=cv, scoring='accuracy')
    k_scores[k] = s.mean()

best_k = max(k_scores, key=k_scores.get)
print(f"  K scores: {', '.join([f'K={k}:{v:.4f}' for k,v in k_scores.items()])}")
print(f"  ► Best K = {best_k}  (CV Accuracy = {k_scores[best_k]:.4f})")

knn_model = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean')
r_knn = evaluate_model("KNN (K=%d)" % best_k, knn_model,
                        X_train, X_test, y_train, y_test, use_scaled=True)
print_metrics(r_knn)

# =============================================================================
# 8. MODEL 4 – ARTIFICIAL NEURAL NETWORK (MLP)
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 7 – MODEL 4: ARTIFICIAL NEURAL NETWORK (ANN / MLP)")
print(DIVIDER)

ann_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=300,
    batch_size=256,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=15,
    random_state=42
)
r_ann = evaluate_model("ANN (MLP 128-64-32)", ann_model,
                        X_train, X_test, y_train, y_test, use_scaled=True)
print_metrics(r_ann)
print(f"  ANN converged in {r_ann['model'].n_iter_} iterations.")
best_loss = r_ann['model'].best_loss_
if best_loss is not None:
    print(f"  ANN best validation loss : {best_loss:.6f}")
else:
    print(f"  ANN best validation loss : N/A (early stopping not triggered)")

# =============================================================================
# 9. COMPARATIVE RESULTS TABLE
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 8 – COMPARATIVE PERFORMANCE SUMMARY")
print(DIVIDER)

results = [r_dt, r_nb, r_knn, r_ann]
header  = f"\n  {'Model':<28} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'CV Acc':>10}"
print(header)
print("  " + "-" * 78)
for r in results:
    print(
        f"  {r['name']:<28} "
        f"{r['accuracy']:>10.4f} "
        f"{r['precision']:>10.4f} "
        f"{r['recall']:>10.4f} "
        f"{r['f1']:>10.4f} "
        f"{r['cv_mean']:>10.4f}"
    )
print("  " + "-" * 78)

best_model = max(results, key=lambda x: x['f1'])
print(f"\n  ★ Best Model by F1-Score : {best_model['name']}")
print(f"    Accuracy  : {best_model['accuracy']:.4f}")
print(f"    Precision : {best_model['precision']:.4f}")
print(f"    Recall    : {best_model['recall']:.4f}")
print(f"    F1-Score  : {best_model['f1']:.4f}")

# =============================================================================
# 10. STRENGTHS, WEAKNESSES & LIMITATIONS ANALYSIS
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 9 – STRENGTHS, WEAKNESSES & LIMITATIONS")
print(DIVIDER)

analysis = {
    "Decision Tree": {
        "Strengths": [
            "Highly interpretable – rules can be visualized",
            "No feature scaling needed",
            "Handles mixed feature types well",
            "Fast training and inference"
        ],
        "Weaknesses": [
            "Prone to overfitting without pruning",
            "Unstable – small data changes can alter structure",
            "Biased toward features with more levels"
        ],
        "Limitations": [
            "Less accurate than ensemble methods",
            "Struggles with continuous or complex decision boundaries"
        ]
    },
    "Naive Bayes (Gaussian)": {
        "Strengths": [
            "Extremely fast – both training and prediction",
            "Works well with small datasets",
            "Probabilistic output for risk scoring",
            "Handles missing data gracefully"
        ],
        "Weaknesses": [
            "Assumes feature independence (unrealistic in clinical data)",
            "Gaussian assumption may not hold for all features",
            "Cannot model complex feature interactions"
        ],
        "Limitations": [
            "Performance drops when features are correlated",
            "May under/overestimate probabilities"
        ]
    },
    "KNN": {
        "Strengths": [
            "Non-parametric – no model assumptions",
            "Naturally handles multi-class problems",
            "Adapts to complex decision boundaries"
        ],
        "Weaknesses": [
            "Computationally expensive at prediction time",
            "Sensitive to irrelevant or noisy features",
            "Requires careful feature scaling"
        ],
        "Limitations": [
            "Memory intensive – stores entire training set",
            "Performance degrades with high-dimensional data (curse of dimensionality)"
        ]
    },
    "ANN (MLP)": {
        "Strengths": [
            "Can model highly non-linear complex patterns",
            "Learns feature representations automatically",
            "High accuracy with sufficient data",
            "Early stopping prevents overfitting"
        ],
        "Weaknesses": [
            "Black-box – low interpretability",
            "Requires feature scaling",
            "Sensitive to hyperparameters"
        ],
        "Limitations": [
            "Computationally expensive to train",
            "Needs large training datasets for optimal performance",
            "Risk of overfitting if not regularized"
        ]
    }
}

for model_name, props in analysis.items():
    print(f"\n  ┌─ {model_name}")
    for category, points in props.items():
        print(f"  │  {category}:")
        for p in points:
            print(f"  │    • {p}")
    print(f"  └{'─'*60}")

# =============================================================================
# 11. FEATURE IMPORTANCE ANALYSIS
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 10 – FEATURE IMPORTANCE ANALYSIS")
print(DIVIDER)

print("\n  Decision Tree Feature Importances (ranked):")
print(f"  {'Rank':<6} {'Feature':<22} {'Importance':>12}")
print("  " + "-" * 42)
for rank, (feat, imp) in enumerate(feat_imp_dt.items(), 1):
    print(f"  {rank:<6} {feat:<22} {imp:>12.4f}")

print("\n  Interpretation:")
top3 = feat_imp_dt.head(3).index.tolist()
print(f"    Top 3 cardiovascular risk factors in this dataset:")
for i, f in enumerate(top3, 1):
    print(f"      {i}. {f}")

# =============================================================================
# 12. CONCEPTUAL INTELLIGENT HEALTHCARE SYSTEM DESIGN
# =============================================================================
print(f"\n{DIVIDER}")
print("  STEP 11 – CONCEPTUAL INTELLIGENT HEALTHCARE PREDICTION SYSTEM")
print(DIVIDER)

system_design = """
  ┌─────────────────────────────────────────────────────────────────────┐
  │       INTELLIGENT CARDIOVASCULAR DISEASE PREDICTION SYSTEM          │
  └─────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────┐
  │  DATA INPUT  │───►│ PREPROCESSING│───►│    FEATURE ENGINEERING   │
  │  EHR Records │    │ Clean / Scale│    │ BMI, Pulse Pressure, etc.│
  └──────────────┘    └──────────────┘    └──────────────────────────┘
                                                       │
                                                       ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │                    CLASSIFIER ENSEMBLE                           │
  │  ┌────────────┐ ┌───────────┐ ┌──────────┐ ┌────────────────┐  │
  │  │Decision    │ │  Naive    │ │   KNN    │ │   ANN / MLP    │  │
  │  │Tree        │ │  Bayes    │ │          │ │  (Best Model)  │  │
  │  └────────────┘ └───────────┘ └──────────┘ └────────────────┘  │
  └──────────────────────────────────────────────────────────────────┘
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
           ┌───────────────┐      ┌─────────────────┐
           │  RISK SCORING │      │   EXPLANATION   │
           │  0–100% Risk  │      │  SHAP / Rules   │
           └───────────────┘      └─────────────────┘
                    │
                    ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │                    CLINICAL DASHBOARD                            │
  │   Patient Risk Report │ Alert System │ Trend Analysis           │
  └──────────────────────────────────────────────────────────────────┘
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
  ┌─────────────┐     ┌────────────────────┐
  │  LOW RISK   │     │    HIGH RISK       │
  │  Lifestyle  │     │  Refer to Doctor   │
  │  Guidance   │     │  Urgent Assessment │
  └─────────────┘     └────────────────────┘

  Best Model Recommendation: {best}
  Rationale: Highest F1-Score ensures balanced sensitivity & specificity,
             which is critical in medical screening to minimize both
             False Negatives (missed CVD cases) and False Positives.
""".format(best=best_model['name'])

print(system_design)

# =============================================================================
# 13. PLOTS (only if matplotlib is available)
# =============================================================================
if PLOT:
    print(f"\n{DIVIDER}")
    print("  STEP 12 – GENERATING VISUALISATION PLOTS")
    print(DIVIDER)

    sns.set_theme(style='whitegrid', palette='muted')
    model_names = [r['name'] for r in results]

    # ── 13a. Comparative Bar Chart ──────────────────────────────────────────
    metrics_df = pd.DataFrame({
        'Model'    : model_names,
        'Accuracy' : [r['accuracy']  for r in results],
        'Precision': [r['precision'] for r in results],
        'Recall'   : [r['recall']    for r in results],
        'F1-Score' : [r['f1']        for r in results],
    }).set_index('Model')

    fig, ax = plt.subplots(figsize=(12, 6))
    metrics_df.plot(kind='bar', ax=ax, colormap='Set2', edgecolor='black', width=0.7)
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12)
    ax.set_xlabel('', fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right')
    plt.xticks(rotation=15, ha='right')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=7, padding=2)
    plt.tight_layout()
    p1 = OUT_DIR / "01_model_comparison.png"
    plt.savefig(p1, dpi=150)
    plt.close()
    print(f"  Saved → {p1}")

    # ── 13b. Confusion Matrices ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, r in zip(axes, results):
        sns.heatmap(r['cm'], annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No CVD','CVD'],
                    yticklabels=['No CVD','CVD'],
                    linewidths=0.5)
        ax.set_title(r['name'], fontsize=11, fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
    plt.suptitle('Confusion Matrices – All Models', fontsize=14, fontweight='bold')
    plt.tight_layout()
    p2 = OUT_DIR / "02_confusion_matrices.png"
    plt.savefig(p2, dpi=150)
    plt.close()
    print(f"  Saved → {p2}")

    # ── 13c. Feature Importance (Decision Tree) ──────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    feat_imp_dt.sort_values().plot(kind='barh', ax=ax, color='steelblue', edgecolor='black')
    ax.set_title('Feature Importance – Decision Tree', fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    p3 = OUT_DIR / "03_feature_importance.png"
    plt.savefig(p3, dpi=150)
    plt.close()
    print(f"  Saved → {p3}")

    # ── 13d. KNN – K vs Accuracy ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(list(k_scores.keys()), list(k_scores.values()),
            marker='o', color='coral', linewidth=2)
    ax.axvline(best_k, color='darkred', linestyle='--',
               label=f'Best K={best_k}')
    ax.set_title('KNN – K Value vs CV Accuracy', fontsize=14, fontweight='bold')
    ax.set_xlabel('K')
    ax.set_ylabel('CV Accuracy')
    ax.legend()
    plt.tight_layout()
    p4 = OUT_DIR / "04_knn_k_tuning.png"
    plt.savefig(p4, dpi=150)
    plt.close()
    print(f"  Saved → {p4}")

    # ── 13e. ANN Loss Curve ───────────────────────────────────────────────────
    if hasattr(r_ann['model'], 'loss_curve_'):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(r_ann['model'].loss_curve_,  label='Training Loss',   color='royalblue')
        if hasattr(r_ann['model'], 'validation_scores_'):
            ax.plot(r_ann['model'].validation_scores_, label='Validation Score',
                    color='darkorange', linestyle='--')
        ax.set_title('ANN Training Loss Curve', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch / Iteration')
        ax.set_ylabel('Loss')
        ax.legend()
        plt.tight_layout()
        p5 = OUT_DIR / "05_ann_loss_curve.png"
        plt.savefig(p5, dpi=150)
        plt.close()
        print(f"  Saved → {p5}")

    # ── 13f. CV Score Distribution ───────────────────────────────────────────
    cv_data = {}
    for r in results:
        X_use = X_train_sc if r['name'] in ['KNN (K=%d)' % best_k,
                                              'ANN (MLP 128-64-32)'] else X_train.values
        scores = cross_val_score(r['model'], X_use, y_train, cv=cv, scoring='accuracy')
        cv_data[r['name']] = scores

    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(cv_data.values(), labels=cv_data.keys(), patch_artist=True,
                    notch=True, vert=True)
    colors = ['#4CAF50','#2196F3','#FF9800','#9C27B0']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title('5-Fold Cross-Validation Accuracy Distribution', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('Model')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    p6 = OUT_DIR / "06_cv_boxplot.png"
    plt.savefig(p6, dpi=150)
    plt.close()
    print(f"  Saved → {p6}")

    print(f"\n  All plots saved to: {OUT_DIR}")
else:
    print("\n  [SKIP] Plot generation skipped (matplotlib not installed).")

# =============================================================================
# 14. SAVE RESULTS TO CSV
# =============================================================================
summary_df = pd.DataFrame([{
    'Model'    : r['name'],
    'Accuracy' : round(r['accuracy'],  4),
    'Precision': round(r['precision'], 4),
    'Recall'   : round(r['recall'],    4),
    'F1-Score' : round(r['f1'],        4),
    'CV_Accuracy': round(r['cv_mean'], 4),
    'CV_Std'   : round(r['cv_std'],    4),
} for r in results])

csv_path = OUT_DIR / "model_comparison_results.csv"
summary_df.to_csv(csv_path, index=False)
print(f"\n  Results saved to CSV → {csv_path}")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print(f"\n{DIVIDER}")
print("  PROJECT COMPLETE – FINAL SUMMARY")
print(DIVIDER)
print(f"""
  Dataset   : Cardiovascular Disease Dataset
  Samples   : {len(df):,} (after cleaning)
  Features  : {len(FEATURE_COLS)} (incl. 2 engineered)
  Split     : 80% train / 20% test  (stratified)
  CV        : 5-Fold Stratified Cross-Validation

  ╔══════════════════════════════════════════════════════════════╗
  ║            FINAL MODEL PERFORMANCE SUMMARY                  ║
  ╠════════════════════╦═══════════╦═══════════╦═══════════════╣
  ║ Model              ║  Accuracy ║  F1-Score ║  CV Accuracy  ║
  ╠════════════════════╬═══════════╬═══════════╬═══════════════╣""")

for r in results:
    star = " ★" if r['name'] == best_model['name'] else "  "
    print(f"  ║ {r['name']:<18}{star}║  {r['accuracy']:.4f}   ║  {r['f1']:.4f}   ║  {r['cv_mean']:.4f}       ║")

print(f"""  ╚════════════════════╩═══════════╩═══════════╩═══════════════╝

  RECOMMENDATION: {best_model['name']} is the best-performing model
  with an F1-Score of {best_model['f1']:.4f} and Accuracy of {best_model['accuracy']*100:.2f}%.

  This model is recommended for deployment in the conceptual
  Intelligent Healthcare Cardiovascular Prediction System.
""")
print(DIVIDER)
print("  END OF PROJECT EXECUTION")
print(DIVIDER)
