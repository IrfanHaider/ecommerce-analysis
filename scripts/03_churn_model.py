"""
E-commerce Customer Analysis — Step 3: Churn Prediction Model
=============================================================
Input  : data/clean/rfm_segments.csv
Output : data/clean/churn_predictions.csv
         data/clean/model_metrics.json

Churn definition:
    A customer is "churned" if their recency score (r_score) is 1 or 2
    — meaning they haven't purchased in a long time relative to others.

Requirements:
    pip install pandas numpy scikit-learn
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)

RFM        = Path("data/clean/rfm_segments.csv")
OUTPUT     = Path("data/clean/churn_predictions.csv")
METRICS    = Path("data/clean/model_metrics.json")

print("── STEP 1: LOAD RFM DATA ─────────────────────────────────────")
df = pd.read_csv(RFM)
print(f"Customers : {len(df):,}")
print(df[["recency","frequency","monetary","r_score","f_score","m_score"]].describe().round(1))


# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — DEFINE CHURN LABEL
# ══════════════════════════════════════════════════════════════════════════
print("\n── STEP 2: DEFINE CHURN ──────────────────────────────────────")
# Churned = recency > 180 days (6 months without a purchase)
CHURN_DAYS = 180
df["churned"] = (df["recency"] > CHURN_DAYS).astype(int)
churn_rate = df["churned"].mean() * 100
print(f"Churn threshold    : {CHURN_DAYS} days inactive")
print(f"Churned customers  : {df['churned'].sum():,} ({churn_rate:.1f}%)")
print(f"Active customers   : {(df['churned']==0).sum():,} ({100-churn_rate:.1f}%)")


# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════
print("\n── STEP 3: FEATURES ──────────────────────────────────────────")
# Log-transform skewed columns
df["log_monetary"]  = np.log1p(df["monetary"])
df["log_frequency"] = np.log1p(df["frequency"])

# NOTE: recency is excluded — it directly defines the churn label
# The model learns from BUYING BEHAVIOUR to predict churn risk
features_final = [
    "log_frequency",
    "log_monetary",
    "f_score",
    "m_score",
    "rfm_total",
]
print(f"Features used : {features_final}")

X = df[features_final]
y = df["churned"]


# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════
print("\n── STEP 4: TRAIN/TEST SPLIT ──────────────────────────────────")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train : {len(X_train):,} rows")
print(f"Test  : {len(X_test):,} rows")


# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — TRAIN RANDOM FOREST
# ══════════════════════════════════════════════════════════════════════════
print("\n── STEP 5: RANDOM FOREST MODEL ───────────────────────────────")
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    random_state=42,
    class_weight="balanced",
)
rf.fit(X_train, y_train)
y_pred_rf  = rf.predict(X_test)
y_prob_rf  = rf.predict_proba(X_test)[:, 1]

acc_rf  = accuracy_score(y_test, y_pred_rf)
auc_rf  = roc_auc_score(y_test, y_prob_rf)
cv_rf   = cross_val_score(rf, X, y, cv=5, scoring="roc_auc").mean()

print(f"Accuracy  : {acc_rf:.3f}")
print(f"ROC-AUC   : {auc_rf:.3f}")
print(f"CV AUC    : {cv_rf:.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf, target_names=["Active","Churned"]))


# ══════════════════════════════════════════════════════════════════════════
# STEP 6 — LOGISTIC REGRESSION (comparison)
# ══════════════════════════════════════════════════════════════════════════
print("\n── STEP 6: LOGISTIC REGRESSION (COMPARISON) ─────────────────")
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

lr = LogisticRegression(random_state=42, class_weight="balanced", max_iter=1000)
lr.fit(X_train_sc, y_train)
y_pred_lr = lr.predict(X_test_sc)
y_prob_lr = lr.predict_proba(X_test_sc)[:, 1]

acc_lr = accuracy_score(y_test, y_pred_lr)
auc_lr = roc_auc_score(y_test, y_prob_lr)

print(f"Logistic Regression — Accuracy: {acc_lr:.3f}  ROC-AUC: {auc_lr:.3f}")
print(f"Random Forest       — Accuracy: {acc_rf:.3f}  ROC-AUC: {auc_rf:.3f}")
print(f"\n✅ Best model: {'Random Forest' if auc_rf >= auc_lr else 'Logistic Regression'}")


# ══════════════════════════════════════════════════════════════════════════
# STEP 7 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════
print("\n── STEP 7: FEATURE IMPORTANCE ────────────────────────────────")
importance = pd.DataFrame({
    "feature":   features_final,
    "importance": rf.feature_importances_,
}).sort_values("importance", ascending=False)
print(importance.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════
# STEP 8 — PREDICT ON ALL CUSTOMERS
# ══════════════════════════════════════════════════════════════════════════
print("\n── STEP 8: PREDICT ALL CUSTOMERS ────────────────────────────")
df["churn_probability"] = rf.predict_proba(X[features_final])[:, 1].round(3)
df["churn_prediction"]  = (df["churn_probability"] >= 0.5).astype(int)
df["churn_risk"] = pd.cut(
    df["churn_probability"],
    bins=[0, 0.3, 0.6, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

print(df["churn_risk"].value_counts().to_string())


# ══════════════════════════════════════════════════════════════════════════
# STEP 9 — SAVE OUTPUTS
# ══════════════════════════════════════════════════════════════════════════
print("\n── STEP 9: SAVE ──────────────────────────────────────────────")
cols_out = ["customer_id","recency","frequency","monetary",
            "r_score","f_score","m_score","rfm_total","segment",
            "churned","churn_probability","churn_prediction","churn_risk"]
df[cols_out].to_csv(OUTPUT, index=False)

metrics = {
    "random_forest": {
        "accuracy": round(acc_rf, 4),
        "roc_auc":  round(auc_rf, 4),
        "cv_auc":   round(cv_rf, 4),
    },
    "logistic_regression": {
        "accuracy": round(acc_lr, 4),
        "roc_auc":  round(auc_lr, 4),
    },
    "feature_importance": importance.set_index("feature")["importance"].round(4).to_dict(),
    "churn_rate_pct": round(churn_rate, 2),
    "total_customers": len(df),
}
with open(METRICS, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"✅  Predictions saved → {OUTPUT}")
print(f"✅  Metrics saved     → {METRICS}")
print(f"\n📊 Summary:")
print(f"   Total customers  : {len(df):,}")
print(f"   High risk        : {(df['churn_risk']=='High Risk').sum():,}")
print(f"   Medium risk      : {(df['churn_risk']=='Medium Risk').sum():,}")
print(f"   Low risk         : {(df['churn_risk']=='Low Risk').sum():,}")
print(f"   Model ROC-AUC    : {auc_rf:.3f}")
