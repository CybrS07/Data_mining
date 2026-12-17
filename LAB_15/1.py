#!/usr/bin/env python3
"""SoundWave churn: CatBoost + SHAP (lab activity code, Steps 1-6).

Install:  pip install catboost shap scikit-learn pandas matplotlib
Run:      python soundwave_catboost_shap.py
Plots are saved as PNG files in the current folder.
"""
import matplotlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import shap

REG_NO = 12  # registration number 012 (written as 12: a leading 0 is invalid in Python)


def save(name):
    plt.savefig(name, dpi=150, bbox_inches="tight")
    print("saved", name)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


# ---------- Step 2: create the SoundWave data ----------
rng = np.random.default_rng(REG_NO)
n = 2000
plan = rng.choice(["Free", "Basic", "Premium"], n, p=[0.4, 0.35, 0.25])
device = rng.choice(["Phone", "Laptop", "SmartTV"], n)
hours = np.clip(rng.normal(12, 6, n), 0.5, 40).round(1)
skips = np.clip(rng.poisson(8, n), 0, 30)
months = np.clip(rng.exponential(14, n), 1, 60).round().astype(int)
tickets = rng.poisson(1.0, n)

# ---- HIDDEN RULE (don't peek until the end!) ----
z = (-2.2
     + np.select([plan == "Free", plan == "Basic"], [1.2, 0.3], -0.8)
     - 0.12 * (hours - 12)
     + 0.08 * (skips - 8)
     - 0.03 * (months - 14)
     + 0.35 * tickets)
churn = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
# -------------------------------------------------

X = pd.DataFrame({"plan": plan, "device": device, "hours_per_week": hours,
                  "skips_per_day": skips, "months_member": months,
                  "support_tickets": tickets})
y = pd.Series(churn, name="churn")
print(X.head())
print("Churn rate:", round(y.mean(), 3))

# ---------- Step 3: split into train and test ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=REG_NO, stratify=y)
print(X_train.shape, X_test.shape)

# ---------- Step 4: train CatBoost ----------
cat_cols = ["plan", "device"]
model = CatBoostClassifier(iterations=300, depth=4,
                           learning_rate=0.1, random_seed=REG_NO, verbose=0)
model.fit(X_train, y_train, cat_features=cat_cols)
print("Accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 3))
print("ROC-AUC :", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))

# ---------- Step 5: CatBoost's built-in importance ----------
imp = pd.Series(model.get_feature_importance(), index=X.columns).sort_values(ascending=False)
print(imp.round(1))

# ---------- Step 6: SHAP ----------
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)
print(pd.Series(np.abs(shap_values.values).mean(0), index=X.columns)
      .sort_values(ascending=False).round(2))

shap.plots.bar(shap_values, show=False)
save("shap_bar.png")

shap.plots.beeswarm(shap_values, show=False)
save("shap_beeswarm.png")