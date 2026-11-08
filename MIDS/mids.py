# [markdown]
# # NightFest — Lab Midterm
# **Student / registration number:** ____
# **Partner (if any):** ____
# **Research question:** Is the flash sale the main explanation for transaction reviews?

# [markdown]
# ## Setup and dataset check
# The dataset is read from MIDS\NightFest_ticket_audit.csv

#
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv("C:\\Users\\Micheal\\Desktop\\UNDER WORKING\\Data_mining\\MIDS\\NightFest_ticket_audit.csv")
print(df.shape)
print(df.head())

# [markdown]
# ## A — Data integrity audit (6 marks)
# Record raw rows, duplicate transaction IDs, missingness, inconsistent categories and invalid ranges.
# Explain and apply your cleaning decisions. Save a cleaned dataframe as `clean_df`.

# 
# ---------- 1. Raw rows and duplicates ----------
raw_rows = len(df)
dup_ids = df["Transaction_ID"].duplicated().sum()     # repeated IDs
dup_rows = df.duplicated().sum()                      # rows identical in every column
print("Raw rows:", raw_rows)
print("Unique Transaction_IDs:", df["Transaction_ID"].nunique())
print("Duplicate Transaction_IDs:", dup_ids)
print("Fully identical duplicate rows:", dup_rows)

# Decision: every repeated ID is an exact copy of another row, so it is safe to drop the copies
clean_df = df.drop_duplicates().copy()
print("Rows after removing duplicates:", len(clean_df))

# ---------- 2. Missing values (before any fixing) ----------
print("\nMissing values per column:")
print(df.isna().sum()[df.isna().sum() > 0])
# Decision: missing numbers are kept as NaN for now and filled later (section D, using training data only).
# Missing categories are labelled "Unknown". Audit_Flag has no missing values, so no label is invented.

# ---------- 3. Inconsistent categories ----------
print("\nChannel before:", clean_df["Channel"].value_counts(dropna=False).to_dict())
print("Payment_Method before:", clean_df["Payment_Method"].value_counts(dropna=False).to_dict())

# Fix spelling/capitalisation: 'web' -> 'Web', 'APP' -> 'App', 'card' -> 'Card', 'wallet' -> 'Wallet'
clean_df["Channel"] = clean_df["Channel"].str.strip().str.title()
clean_df["Payment_Method"] = clean_df["Payment_Method"].str.strip().str.title()
# Assumption: 'E-Wallet' means the same as 'Wallet'
clean_df["Payment_Method"] = clean_df["Payment_Method"].replace({"E-Wallet": "Wallet"})
# Missing categories become their own group
clean_df["Channel"] = clean_df["Channel"].fillna("Unknown")
clean_df["Payment_Method"] = clean_df["Payment_Method"].fillna("Unknown")

print("Channel after:", clean_df["Channel"].value_counts().to_dict())
print("Payment_Method after:", clean_df["Payment_Method"].value_counts().to_dict())

# ---------- 4. Invalid numeric values ----------
# Rules: hour must be 0-23, tickets >= 1, account age >= 0, purchases >= 0, amount >= 0
invalid_rules = {
    "Purchase_Hour": (clean_df["Purchase_Hour"] < 0) | (clean_df["Purchase_Hour"] > 23),
    "Ticket_Count": clean_df["Ticket_Count"] < 1,
    "Account_Age_Days": clean_df["Account_Age_Days"] < 0,
    "Purchases_Last_24h": clean_df["Purchases_Last_24h"] < 0,
    "Amount_Paid_PKR": clean_df["Amount_Paid_PKR"] < 0,
}
print("\nInvalid numeric values:")
for col, bad in invalid_rules.items():
    print(col, ":", bad.sum())
    # Decision: do not delete the row. Mark the bad value as missing (NaN) so it is filled later.
    clean_df.loc[bad, col] = np.nan

# ---------- 5. Cleaned data ----------
clean_df = clean_df.reset_index(drop=True)
print("\nCleaned row count:", len(clean_df))
print("Review:", (clean_df["Audit_Flag"] == "Review").sum(), "| Clear:", (clean_df["Audit_Flag"] == "Clear").sum())

# [markdown]
# ## B — Competing explanations (5 marks)
# Quantify sales volume and Review rate by Sale_Phase. Supply two plots and two additional comparisons, with denominators.

#
clean_df["Is_Review"] = (clean_df["Audit_Flag"] == "Review").astype(int)

# Helper: number of transactions, number of reviews and review % for each group
def review_table(group_col):
    table = clean_df.groupby(group_col, observed=True)["Is_Review"].agg(["count", "sum", "mean"])
    table.columns = ["Transactions", "Reviews", "Review_Rate"]
    table["Review_%"] = (table["Review_Rate"] * 100).round(1)
    return table[["Transactions", "Reviews", "Review_%"]]

# ---------- Sale_Phase: number AND percentage ----------
phase_table = review_table("Sale_Phase").loc[["PreSale", "FlashSale", "Regular"]]
print(phase_table)

# ---------- Two plots ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].bar(phase_table.index, phase_table["Transactions"], color="steelblue")
axes[0].set_title("Number of transactions by Sale_Phase")
axes[0].set_ylabel("Transactions")
for i, n in enumerate(phase_table["Transactions"]):
    axes[0].text(i, n, str(n), ha="center", va="bottom")

axes[1].bar(phase_table.index, phase_table["Review_%"], color="tomato")
axes[1].set_title("Review % by Sale_Phase")
axes[1].set_ylabel("Review %")
for i, (pct, n) in enumerate(zip(phase_table["Review_%"], phase_table["Transactions"])):
    axes[1].text(i, pct, f"{pct}%\n(n={n})", ha="center", va="bottom")
axes[1].set_ylim(0, phase_table["Review_%"].max() + 6)

plt.tight_layout()
plt.show()

# ---------- Additional comparison 1: purchase frequency ----------
clean_df["Purchases_Band"] = pd.cut(clean_df["Purchases_Last_24h"], bins=[-1, 2, 4, 100],
                                    labels=["Low (0-2)", "Medium (3-4)", "High (5+)"])
print("\nReview % by purchases in the last 24 hours")
print(review_table("Purchases_Band"))

# ---------- Additional comparison 2: device sharing ----------
clean_df["Device_Band"] = pd.cut(clean_df["Accounts_On_Device_7d"], bins=[0, 1, 2, 100],
                                 labels=["1 account", "2 accounts", "3+ accounts"])
print("\nReview % by accounts on the same device")
print(review_table("Device_Band"))

# ---------- Extra: device sharing at kiosks versus other channels ----------
print("\nAverage accounts per device, by Channel")
print(clean_df.groupby("Channel")["Accounts_On_Device_7d"].agg(["count", "mean"]).round(2))
print("\nReview % by Channel")
print(review_table("Channel"))

# Interpretation (write in your own words):
# - Kiosk terminals are shared by many people by design, so a high accounts-per-device value
#   at a kiosk is normal and less suspicious than the same value on a personal phone.

# [markdown]
# ## C — Behavioural association rules (4 marks)
# Create a basket with categorical items and defensibly binned numeric variables. Generate at least 3 rules with support, confidence and lift.

#
# Each transaction becomes a "basket" of items such as "Sale_Phase=FlashSale"
basket = pd.DataFrame()
basket["Sale_Phase"] = "Sale_Phase=" + clean_df["Sale_Phase"]
basket["Channel"] = "Channel=" + clean_df["Channel"]
basket["Discount"] = "Discount=" + clean_df["Discount_Code"]

# Numeric variables are put into bands (NaN stays empty, so no item is created for it)
# Purchases_Last_24h: 5 or more is the high group (clear jump in Review % in section B)
basket["Purchases"] = pd.cut(clean_df["Purchases_Last_24h"], bins=[-1, 4, 100],
                             labels=["Purchases24h=Normal", "Purchases24h=High"])
# Accounts_On_Device_7d: 3 or more accounts is treated as heavy sharing
basket["Device"] = pd.cut(clean_df["Accounts_On_Device_7d"], bins=[0, 2, 100],
                          labels=["DeviceAccounts=Few", "DeviceAccounts=Many"])
# Minutes_Since_Previous_Purchase: 10 minutes or less means a rapid repeat purchase
basket["Gap"] = pd.cut(clean_df["Minutes_Since_Previous_Purchase"], bins=[-1, 10, 100000],
                       labels=["Gap=Rapid", "Gap=Normal"])
# Account_Age_Days: 30 days or less is a new account
basket["Account"] = pd.cut(clean_df["Account_Age_Days"], bins=[-1, 30, 10000],
                           labels=["Account=New", "Account=Established"])
# Target as an item
basket["Flag"] = "Audit=" + clean_df["Audit_Flag"]

# One-hot encode: True/False column for each item
basket = basket.astype(object)
onehot = pd.get_dummies(basket, prefix="", prefix_sep="").astype(bool)

# Apriori thresholds
MIN_SUPPORT = 0.05       # item set must appear in at least 5% of transactions (~26 rows)
MIN_CONFIDENCE = 0.40    # rule must be right at least 40% of the time
# (Review is only ~14% of the data, so a confidence of 40% is already about 3x the base rate)
frequent = apriori(onehot, min_support=MIN_SUPPORT, use_colnames=True)
rules = association_rules(frequent, metric="confidence", min_threshold=MIN_CONFIDENCE)
rules = rules[rules["lift"] > 1.2]    # keep only rules that beat chance clearly

def show(r):
    out = r.copy()
    out["antecedents"] = out["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    out["consequents"] = out["consequents"].apply(lambda s: ", ".join(sorted(s)))
    out = out[["antecedents", "consequents", "support", "confidence", "lift"]].round(3)
    return out.sort_values("lift", ascending=False)

print("Number of frequent item sets:", len(frequent))
print("Rules with Review as the consequent:")
review_rules = rules[rules["consequents"].apply(lambda s: s == frozenset({"Audit=Review"}))]
print(show(review_rules).to_string(index=False))

print("\nOther rules (consequent is not Review):")
other_rules = rules[~rules.index.isin(review_rules.index)]
print(show(other_rules).head(10).to_string(index=False))

# Interpretation (write in your own words):
# - Association only shows that items occur together. It does not show that one causes the other,
#   and a Review flag is not proof of fraud. Some patterns have innocent explanations
#   (e.g. a group buying tickets for friends, or a shared kiosk).

# [markdown]
# ## D — k-NN versus GaussianNB (10 marks)
# Use train/test = 75/25, stratify, random_state=42. Compare k=3,5,9; show scaled versus unscaled for one k. Evaluate Review as positive and include an all-Clear baseline.

#
# ---------- Features and target ----------
# Numeric predictors known at purchase time. No ID, date or Audit_Flag.
features = ["Purchase_Hour", "Ticket_Count", "Account_Age_Days", "Purchases_Last_24h",
            "Accounts_On_Device_7d", "Minutes_Since_Previous_Purchase", "Amount_Paid_PKR"]
X = clean_df[features]
y = (clean_df["Audit_Flag"] == "Review").astype(int)    # Review = 1 (positive), Clear = 0

# ---------- 75/25 stratified split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
print("Train:", X_train.shape, " Test:", X_test.shape)
print("Review in train:", y_train.sum(), " Review in test:", y_test.sum())

# ---------- Imputer and scaler: fit on TRAIN only ----------
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imp)
X_test_scaled = scaler.transform(X_test_imp)

# ---------- Helper to evaluate a model ----------
results = []
def evaluate(name, y_pred):
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 3),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 3),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 3),
        "F1": round(f1_score(y_test, y_pred, zero_division=0), 3),
        "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1],
    })
    print(f"\n{name}")
    print("Confusion matrix (rows = actual Clear/Review, columns = predicted Clear/Review):")
    print(cm)

# ---------- Baseline: predict Clear for everything ----------
evaluate("Baseline (all Clear)", np.zeros(len(y_test), dtype=int))

# ---------- k-NN with scaled data: k = 3, 5, 9 ----------
for k in [3, 5, 9]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    evaluate(f"k-NN k={k} (scaled)", knn.predict(X_test_scaled))

# ---------- k-NN with unscaled data (one k only: k=5) ----------
knn_unscaled = KNeighborsClassifier(n_neighbors=5)
knn_unscaled.fit(X_train_imp, y_train)
evaluate("k-NN k=5 (unscaled)", knn_unscaled.predict(X_test_imp))

# ---------- GaussianNB on the same predictors ----------
nb = GaussianNB()
nb.fit(X_train_imp, y_train)
evaluate("GaussianNB", nb.predict(X_test_imp))

# ---------- Summary table ----------
print("\n===== Summary (Review = positive class) =====")
print(pd.DataFrame(results).to_string(index=False))

# Notes (write in your own words):
# - Missed reviews (FN) and false alarms (FP) have different costs, so choose using recall and
#   precision, not accuracy alone. The all-Clear baseline has high accuracy but catches no reviews.
# - Unscaled k-NN: features with big numbers (Amount_Paid_PKR, Minutes...) dominate the distance.
# - GaussianNB limitation: it assumes each feature is normally distributed and independent of the
#   others given the class. Counts such as Purchases_Last_24h are skewed, and Ticket_Count and
#   Amount_Paid_PKR are strongly related, so the assumptions are not fully true.

# [markdown]
# ## E — Final memo (5 marks)
# Write your 250–350-word recommendation in a separate PDF. State which claim is supported, how you would use the model, and two limitations. Ensure all notebook cells execute in order.
