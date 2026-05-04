# =============================================================
#  Adult Income Classification — UCI Machine Learning Repository
#  Dataset : Census Income (Adult) — ID 2
#  Target  : Predict if income > 50K or <= 50K
#  Methods : Logistic Regression, Random Forest, Gradient Boosting
# =============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("  ADULT INCOME CLASSIFICATION — Machine Learning Project")
print("=" * 60)
print("\n[1] Downloading dataset from UCI repository...")

adult = fetch_ucirepo(id=2)
X_raw = adult.data.features.copy()
y_raw = adult.data.targets.copy()
print(f"    Dataset loaded: {X_raw.shape[0]} observations, {X_raw.shape[1]} features")

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
print("\n[2] Preprocessing data...")

for col in X_raw.select_dtypes(include="object").columns:
    X_raw[col] = X_raw[col].str.strip()
y_raw = y_raw.iloc[:, 0].str.strip()

mask_x = ~(X_raw == "?").any(axis=1)
X_raw  = X_raw[mask_x]
y_raw  = y_raw[mask_x]
print(f"    Rows after removing missing values: {X_raw.shape[0]}")

y_raw = y_raw.map({"<=50K": 0, ">50K": 1, "<=50K.": 0, ">50K.": 1}).astype(int)

num_cols = X_raw.select_dtypes(include=np.number).columns.tolist()
cat_cols = X_raw.select_dtypes(include="object").columns.tolist()

X_encoded = pd.get_dummies(X_raw, columns=cat_cols, drop_first=True)
print(f"    Total features after encoding: {X_encoded.shape[1]}")

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_raw, test_size=0.2, random_state=42, stratify=y_raw
)
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"    Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

# ─────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("\n[3] Generating EDA plots...")

X_plot = X_raw.copy()
X_plot["income"] = y_raw.values

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Adult Income Dataset — Exploratory Data Analysis (EDA)",
             fontsize=14, fontweight="bold", y=1.01)

# Target distribution
counts = y_raw.value_counts().sort_index()
axes[0,0].bar(["<=50K", ">50K"], counts.values,
              color=["#4C72B0","#DD8452"], edgecolor="white", linewidth=1.5)
for i, v in enumerate(counts.values):
    axes[0,0].text(i, v/2, f"{v:,}\n({v/len(y_raw):.1%})",
                   ha="center", va="center", fontsize=11,
                   color="white", fontweight="bold")
axes[0,0].set_title("Class Distribution (Target)")
axes[0,0].set_ylabel("Number of observations")
axes[0,0].set_ylim(0, max(counts.values) * 1.1)

# Age distribution
axes[0,1].hist(X_plot[X_plot["income"]==0]["age"], bins=30, alpha=0.7, label="<=50K", color="#4C72B0")
axes[0,1].hist(X_plot[X_plot["income"]==1]["age"], bins=30, alpha=0.7, label=">50K",  color="#DD8452")
axes[0,1].set_title("Age Distribution by Class")
axes[0,1].set_xlabel("Age")
axes[0,1].legend()

# Hours per week
axes[0,2].hist(X_plot[X_plot["income"]==0]["hours-per-week"], bins=25, alpha=0.7, label="<=50K", color="#4C72B0")
axes[0,2].hist(X_plot[X_plot["income"]==1]["hours-per-week"], bins=25, alpha=0.7, label=">50K",  color="#DD8452")
axes[0,2].set_title("Hours Worked per Week by Class")
axes[0,2].set_xlabel("Hours per week")
axes[0,2].legend()

# Education vs income
edu_rate = X_plot.groupby("education")["income"].mean().sort_values()
axes[1,0].barh(edu_rate.index, edu_rate.values * 100, color="#4C72B0", edgecolor="white")
axes[1,0].axvline(y_raw.mean()*100, color="red", linestyle="--", linewidth=1.5,
                  label=f"Average: {y_raw.mean():.1%}")
axes[1,0].set_title("% Income >50K by Education Level")
axes[1,0].set_xlabel("% >50K")
axes[1,0].legend(fontsize=8)
axes[1,0].tick_params(axis="y", labelsize=7)

# Occupation vs income
occ_rate = X_plot.groupby("occupation")["income"].mean().sort_values()
axes[1,1].barh(occ_rate.index, occ_rate.values * 100, color="#55A868", edgecolor="white")
axes[1,1].axvline(y_raw.mean()*100, color="red", linestyle="--", linewidth=1.5)
axes[1,1].set_title("% Income >50K by Occupation")
axes[1,1].set_xlabel("% >50K")
axes[1,1].tick_params(axis="y", labelsize=8)

# Correlation heatmap
corr_df = X_plot[num_cols + ["income"]].corr()
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[1,2], linewidths=0.5, linecolor="white", annot_kws={"size": 8})
axes[1,2].set_title("Numerical Features Correlation")
axes[1,2].tick_params(axis="x", rotation=45, labelsize=7)
axes[1,2].tick_params(axis="y", rotation=0,  labelsize=7)

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150, bbox_inches="tight")
plt.show()
print("    -> Saved: eda_plots.png")

# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────
print("\n[4] Training ML models...")

models = {
    "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting"   : GradientBoostingClassifier(n_estimators=100, random_state=42,
                                                        learning_rate=0.1, max_depth=4),
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    cv_s    = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    results[name] = {
        "model": model, "y_pred": y_pred, "y_proba": y_proba,
        "accuracy": acc, "auc": auc, "cv_mean": cv_s.mean(), "cv_std": cv_s.std()
    }
    print(f"    OK {name:25s} | Acc={acc:.4f} | AUC={auc:.4f} | CV={cv_s.mean():.4f}+-{cv_s.std():.4f}")

# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
best_name = max(results, key=lambda n: results[n]["auc"])
best      = results[best_name]

print(f"\n[5] Best model: {best_name}")
print(f"    Accuracy : {best['accuracy']:.4f}")
print(f"    ROC-AUC  : {best['auc']:.4f}")
print("\n    Classification Report:")
print(classification_report(y_test, best["y_pred"],
                             target_names=["<=50K", ">50K"], digits=4))

# ─────────────────────────────────────────────
# 6. RESULTS PLOTS
# ─────────────────────────────────────────────
print("\n[6] Generating results plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("ML Models Results — Adult Income Dataset", fontsize=13, fontweight="bold")

# Accuracy & AUC comparison
names = list(results.keys())
accs  = [results[n]["accuracy"] for n in names]
aucs  = [results[n]["auc"]      for n in names]
x_pos = np.arange(len(names))
w = 0.35
b1 = axes[0].bar(x_pos - w/2, accs, w, label="Accuracy", color="#4C72B0", edgecolor="white")
b2 = axes[0].bar(x_pos + w/2, aucs, w, label="ROC-AUC",  color="#DD8452", edgecolor="white")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(names, rotation=12, ha="right", fontsize=9)
axes[0].set_ylim(0.78, 0.98)
axes[0].set_title("Accuracy & ROC-AUC Comparison")
axes[0].legend()
for bar in list(b1) + list(b2):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

# ROC Curves
colors_roc = ["#4C72B0", "#55A868", "#DD8452"]
for i, (name, res) in enumerate(results.items()):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    axes[1].plot(fpr, tpr, lw=2, color=colors_roc[i],
                 label=f"{name} (AUC={res['auc']:.3f})")
axes[1].plot([0,1],[0,1], "k--", lw=1.5, label="Random")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curves")
axes[1].legend(fontsize=8)

# Confusion Matrix
cm = confusion_matrix(y_test, best["y_pred"])
ConfusionMatrixDisplay(confusion_matrix=cm,
                       display_labels=["<=50K", ">50K"]).plot(
    ax=axes[2], cmap="Blues", colorbar=False)
axes[2].set_title(f"Confusion Matrix - {best_name}")

plt.tight_layout()
plt.savefig("results_plots.png", dpi=150, bbox_inches="tight")
plt.show()

# Feature Importance
rf    = results["Random Forest"]["model"]
imp   = pd.Series(rf.feature_importances_, index=X_encoded.columns)
top15 = imp.nlargest(15).sort_values()

fig, ax = plt.subplots(figsize=(10, 6))
top15.plot(kind="barh", ax=ax, color="#4C72B0", edgecolor="white")
ax.set_title("Top 15 Feature Importances — Random Forest", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n" + "=" * 60)
print("  Project completed successfully!")
print("=" * 60)