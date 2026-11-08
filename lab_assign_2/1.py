import numpy as np, pandas as pd, matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# ---------- A. Load and investigate ----------
banknote_authentication = fetch_ucirepo(id=267)
X = banknote_authentication.data.features
y = banknote_authentication.data.targets
print(banknote_authentication.metadata)
print(banknote_authentication.variables)

y = y.iloc[:, 0]                      # one-column table -> simple column
df = X.copy(); df["class"] = y
print("Shape:", df.shape)
print("Class counts:\n", y.value_counts())
print("Feature ranges:\n", X.agg(["min", "max"]).T)
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Labels: 0 = genuine, 1 = forged (positive class)")

# One fixed stratified 80/20 split for all models
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
# Why split first: a scaler fitted on all data would leak test-set information into training.

# ---------- B. k-NN ----------
knn_raw = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)   # unscaled baseline

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
ks = [1, 3, 5, 7, 9, 15]
scaled_acc, raw_acc = [], []
for k in ks:
    scaled_acc.append(cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
                                      X_train, y_train, cv=cv).mean())
    raw_acc.append(cross_val_score(KNeighborsClassifier(n_neighbors=k),
                                   X_train, y_train, cv=cv).mean())
for k, s, r in zip(ks, scaled_acc, raw_acc):
    print(f"k={k:2d}  scaled CV acc={s:.4f}  unscaled CV acc={r:.4f}")

best_k = min(k for k, a in zip(ks, scaled_acc) if np.isclose(a, max(scaled_acc)))  # ties -> smaller k
print("Chosen k:", best_k)

plt.plot(ks, scaled_acc, "o-", label="Scaled k-NN")
plt.plot(ks, raw_acc, "s--", label="Unscaled k-NN")
plt.xlabel("k"); plt.ylabel("Mean 5-fold CV accuracy"); plt.title("k vs CV accuracy")
plt.xticks(ks); plt.legend(); plt.grid(alpha=.3)
plt.savefig("k_vs_accuracy.png"); plt.show()
# Scaling: features already have similar spreads, so it changes little (differences ~2 rows, within noise).

knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)).fit(X_train, y_train)

# ---------- C. Naive Bayes ----------
gnb = GaussianNB().fit(X_train, y_train)
print("Priors (genuine, forged):", gnb.class_prior_.round(4))
for c in [0, 1]:
    print(f"Within-class correlations, class {c}:\n", X_train[y_train == c].corr().round(3))
# skewness & curtosis are strongly correlated inside each class (~ -0.75 and -0.89),
# which breaks Naive Bayes' conditional-independence assumption.

# ---------- D. Final comparison on test set ----------
models = {"k-NN raw (k=5)": knn_raw, f"k-NN scaled (k={best_k})": knn_scaled, "GaussianNB": gnb}
rows, preds = [], {}
for name, m in models.items():
    p = m.predict(X_test); preds[name] = p
    tn, fp, fn, tp = map(int, confusion_matrix(y_test, p, labels=[0, 1]).ravel())
    print(name, "confusion matrix [[TN, FP], [FN, TP]]:", [[tn, fp], [fn, tp]])
    rows.append([name, accuracy_score(y_test, p), precision_score(y_test, p),
                 recall_score(y_test, p), f1_score(y_test, p), f"{fn} / {fp}", 10 * fn + fp])
results = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision (1)", "Recall (1)",
                                      "F1 (1)", "FN / FP", "Cost"]).set_index("Model")
print(results.round(4))
print("Lowest cost:", list(results.index[results["Cost"] == results["Cost"].min()]))

# ---------- E. Misclassified examples ----------
# k-NN made no errors, so look at GaussianNB's mistakes.
proba = gnb.predict_proba(X_test)
wrong = np.where(preds["GaussianNB"] != y_test.values)[0]
errs = X_test.iloc[wrong].copy()
errs["true"] = y_test.values[wrong]; errs["pred"] = preds["GaussianNB"][wrong]
errs["P(forged)"] = proba[wrong, 1]
errs["margin"] = abs(proba[wrong, 1] - proba[wrong, 0])
print("Most confident error:\n", errs.sort_values("margin").tail(1).round(3))
print("Least confident error:\n", errs.sort_values("margin").head(1).round(3))