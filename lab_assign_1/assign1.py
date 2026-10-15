# DSC306 Assignment 1 - Q4: Market basket analysis of UniMart (one branch)
# Install once: pip install pandas matplotlib mlxtend
import time
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

FILE = "/home/cybes07/Desktop/Data_mining/lab_assign_1/unimart_transactions.csv"

# Branch rule from the assignment: last digit of reg no, divided by 3, take the remainder.
# remainder 0 -> Academic, 1 -> Library, 2 -> Hostel
REG_NO = "012"
BRANCH = ["Academic Block", "Library Block", "Hostel Block"][int(REG_NO[-1]) % 3]
print("Reg No", REG_NO, "->", BRANCH)

# ===================== 1. CLEAN THE DATA =====================
raw = pd.read_csv(FILE)

df = raw.drop_duplicates()                 # problem 1: exact duplicate rows (same row repeated)
df = df[df["Quantity"] != 0]               # problem 2: zero-quantity lines, nothing was sold

# problem 3: cancelled sales. A cancellation receipt "CUM101" has negative quantity and
# cancels the original receipt "UM101". Rename CUM101 -> UM101 so both share one invoice.
df["Invoice"] = df["InvoiceNo"].str.replace(r"^C(?=UM)", "", regex=True)

# Add quantities per invoice + item: a sale (+2) and its cancellation (-2) add up to 0.
df = df.groupby(["Invoice", "Branch", "ItemCode"], as_index=False)["Quantity"].sum()
df = df[df["Quantity"] > 0]                # keep only items that were really bought

# problem 4: SV900 (carry bag charge) and SV901 (student discount) are not products
df = df[~df["ItemCode"].str.startswith("SV")]

# problems 5 and 6: item names were typed inconsistently (extra spaces, upper/lower case)
# and some were blank. ItemCode is always reliable, so build one clean name per code.
names = raw.dropna(subset=["ItemDescription"]).groupby("ItemCode")["ItemDescription"].first()
names = names.str.strip().str.replace(r"\s+", " ", regex=True).str.title()
print("Rows:", len(raw), "->", len(df))

# ===================== 2. BUILD BASKETS =====================
# One row per receipt, one column per item. True = item is on that receipt.
# Quantity is ignored: an item is either in the basket or not.
store = pd.crosstab(df["Invoice"], df["ItemCode"]).astype(bool)      # all branches

d = df[df["Branch"] == BRANCH]
hostel = pd.crosstab(d["Invoice"], d["ItemCode"]).astype(bool)       # my branch only

print("Baskets", len(hostel), "| Items", hostel.shape[1],
      "| Density", round(hostel.values.mean(), 3),        # share of True cells in the table
      "| Avg size", round(hostel.sum(axis=1).mean(), 3))  # average items per receipt
print(hostel.mean().sort_values(ascending=False).head(5).round(3))  # top 5 items by support

# ===================== 3. SUPPORT SENSITIVITY =====================
# Count frequent itemsets at different minimum supports. Low support -> many itemsets
# (mostly noise); high support -> very few (real patterns are lost).
sups = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
counts = [len(apriori(hostel, min_support=s)) for s in sups]
print(dict(zip(sups, counts)))
plt.plot(sups, counts, "o-")
plt.xlabel("min_support"); plt.ylabel("frequent itemsets")
plt.show()

# ===================== 4. APRIORI vs FP-GROWTH =====================
# Run both algorithms 5 times at each support, report the average time,
# and check that both return exactly the same itemsets.
for s in [0.05, 0.01, 0.005]:
    times = []
    for f in (apriori, fpgrowth):
        t = time.time()
        for _ in range(5):
            res = f(hostel, min_support=s)
        times.append(round((time.time() - t) / 5, 4))   # average seconds per run
        if f is apriori:
            a = res                                      # keep Apriori's result to compare
    print(s, "apriori", times[0], "fpgrowth", times[1],
          "same:", set(a["itemsets"]) == set(res["itemsets"]))

# ===================== 5. RULES =====================
# Graded thresholds: min_support 0.05, min_confidence 0.60
freq = apriori(hostel, min_support=0.05, use_colnames=True)
rules = association_rules(freq, metric="confidence", min_threshold=0.60)
print("Itemsets by size:", freq["itemsets"].map(len).value_counts().sort_index().to_dict(),
      "| Rules:", len(rules))

# Show item names instead of codes, e.g. {ST115} -> "Stapler"
show = lambda s: ", ".join(names[c] for c in sorted(s))
rules["rule"] = rules["antecedents"].map(show) + " -> " + rules["consequents"].map(show)
cols = ["rule", "support", "confidence", "lift", "conviction"]

# Top 10 rules by lift (lift > 1 means the items are bought together more than by chance)
print(rules.sort_values("lift", ascending=False).head(10)[cols].round(3).to_string(index=False))

# Trap rules: lift close to 1, so the items are basically unrelated.
# They all end in Water Bottle, which is in about 60% of baskets, so it "goes with" everything.
trap = rules[(rules["lift"] >= 0.9) & (rules["lift"] <= 1.1)]
print("Trap rules:\n", trap[cols].round(3).to_string(index=False))
print("Water Bottle support:", round(hostel["DL201"].mean(), 3))

# Redundant rule: another rule has the same right side, a smaller left side (subset),
# and at least the same confidence. The longer rule adds nothing new.
redundant = [i for i, r in rules.iterrows()
             if any(o["consequents"] == r["consequents"] and o["antecedents"] < r["antecedents"]
                    and o["confidence"] >= r["confidence"] for _, o in rules.iterrows())]
print("Redundant:", len(redundant))
print(rules.loc[redundant, cols].round(3).to_string(index=False))

# ===================== 6. MY BRANCH vs ALL BRANCHES =====================
# Itemsets (size 2 or more) that are frequent in my branch but NOT frequent when all
# three branches are mixed. Mixing hides patterns that are local to one outlet.
store_sets = set(apriori(store, min_support=0.05, use_colnames=True)["itemsets"])
for items in freq["itemsets"]:
    if len(items) >= 2 and items not in store_sets:
        print(show(items),
              "| hostel", round(hostel[list(items)].all(axis=1).mean(), 3),   # support in my branch
              "| store", round(store[list(items)].all(axis=1).mean(), 3))     # support store-wide