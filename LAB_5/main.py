import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from mlxtend.frequent_patterns import apriori

# Data Prep
df = fetch_openml(name='tic-tac-toe', version=1, as_frame=True, parser='auto').frame
basket = pd.get_dummies(df)
supports = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]

# Curve 1: Single items (max_len = 1)
plt.figure()
plt.plot(supports, [len(apriori(basket, min_support=s, max_len=1)) for s in supports], 'b-o')
plt.title('max_len = 1')
plt.xlabel('min_support'); plt.ylabel('Number of Itemsets'); plt.grid(True)
plt.show()

# Curve 2: Pairs only (max_len = 2)
plt.figure()
plt.plot(supports, [len(apriori(basket, min_support=s, max_len=2)) for s in supports], 'g-o')
plt.title('max_len = 2')
plt.xlabel('min_support'); plt.ylabel('Number of Itemsets'); plt.grid(True)
plt.show()

# Curve 3: Triplets (max_len = 3)
plt.figure()
plt.plot(supports, [len(apriori(basket, min_support=s, max_len=3)) for s in supports], 'r-o')
plt.title('max_len = 3')
plt.xlabel('min_support'); plt.ylabel('Number of Itemsets'); plt.grid(True)
plt.show()

# Curve 4: Unrestricted length
plt.figure()
plt.plot(supports, [len(apriori(basket, min_support=s)) for s in supports], 'm-o')
plt.title('All Lengths')
plt.xlabel('min_support'); plt.ylabel('Number of Itemsets'); plt.grid(True)
plt.show()