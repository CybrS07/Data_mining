import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, cut_tree

# ---------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------
data = {
    'Student': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'],
    'Independent_Study': [1, 1, 3, 4, 6, 8, 9, 9],
    'Online_Learning': [1, 2, 2, 3, 4, 5, 7, 9]
}

df = pd.DataFrame(data)
X = df[['Independent_Study', 'Online_Learning']]
print(df)

# ---------------------------------------------------------------
# Task A - 8 x 8 Euclidean distance matrix (to check manual work)
# ---------------------------------------------------------------
dist_matrix = pd.DataFrame(squareform(pdist(X, metric='euclidean')),
                           index=df['Student'], columns=df['Student'])
print("\nEuclidean distance matrix:")
print(dist_matrix.round(2))

# ---------------------------------------------------------------
# Task B - Scatter plot and single linkage dendrogram
# ---------------------------------------------------------------
plt.figure(figsize=(6, 5))
plt.scatter(df['Independent_Study'], df['Online_Learning'], s=100)
for _, row in df.iterrows():
    plt.annotate(row['Student'], (row['Independent_Study'], row['Online_Learning']),
                 xytext=(6, 6), textcoords='offset points')
plt.xlabel('Independent study (hours)')
plt.ylabel('Online learning (hours)')
plt.title('Student Learning Habits')
plt.grid(True)
plt.show()

Z = linkage(X, method='single', metric='euclidean')

plt.figure(figsize=(10, 5))
dendrogram(Z, labels=df['Student'].tolist())
plt.title('Single Linkage Dendrogram')
plt.xlabel('Students')
plt.ylabel('Linkage distance')
plt.show()

# First two merges (compare with Task A)
print("\nSingle linkage matrix [cluster1, cluster2, distance, size]:")
print(Z)

# ---------------------------------------------------------------
# Task C - Compare linkage methods
# ---------------------------------------------------------------
methods = ['single', 'complete', 'average', 'ward']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, method in zip(axes.ravel(), methods):
    Z = linkage(X, method=method, metric='euclidean')
    dendrogram(Z, labels=df['Student'].tolist(), ax=ax)
    ax.set_title(f'{method.capitalize()} Linkage Dendrogram')
    ax.set_xlabel('Students')
    ax.set_ylabel('Linkage distance')
    print(f"\n{method.capitalize()} linkage matrix:")
    print(Z.round(3))
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Task D - Ward linkage, cut into k = 2, 3, 4 clusters
# ---------------------------------------------------------------
Z = linkage(X, method='ward')

for k in [2, 3, 4]:
    df['Cluster'] = cut_tree(Z, n_clusters=k).ravel()
    print(f"\nk = {k}")
    print(df)
    print(df.groupby('Cluster')['Student'].apply(list))

    plt.scatter(df['Independent_Study'], df['Online_Learning'],
                c=df['Cluster'], cmap='viridis', s=100)
    for _, row in df.iterrows():
        plt.annotate(row['Student'], (row['Independent_Study'], row['Online_Learning']),
                     xytext=(6, 6), textcoords='offset points')
    plt.xlabel('Independent study (hours)')
    plt.ylabel('Online learning (hours)')
    plt.title(f'Agglomerative Clustering (Ward, k = {k})')
    plt.colorbar(label='Cluster')
    plt.show()

# ---------------------------------------------------------------
# Task E - Effect of an unusual observation (student I)
# ---------------------------------------------------------------
df_orig = df[['Student', 'Independent_Study', 'Online_Learning']].copy()
df_new = pd.concat([df_orig,
                    pd.DataFrame({'Student': ['I'],
                                  'Independent_Study': [18],
                                  'Online_Learning': [1]})],
                   ignore_index=True)
X_new = df_new[['Independent_Study', 'Online_Learning']]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, method in zip(axes, ['single', 'complete', 'ward']):
    Z_orig = linkage(X, method=method)
    Z_new = linkage(X_new, method=method)

    df_orig[f'{method}_k3'] = cut_tree(Z_orig, n_clusters=3).ravel()
    df_new[f'{method}_k3'] = cut_tree(Z_new, n_clusters=3).ravel()

    dendrogram(Z_new, labels=df_new['Student'].tolist(), ax=ax)
    ax.set_title(f'{method.capitalize()} Linkage (with student I)')
    ax.set_xlabel('Students')
    ax.set_ylabel('Linkage distance')

    print(f"\n{method.capitalize()} - original (k = 3):")
    print(df_orig.groupby(f'{method}_k3')['Student'].apply(list))
    print(f"{method.capitalize()} - with student I (k = 3):")
    print(df_new.groupby(f'{method}_k3')['Student'].apply(list))
plt.tight_layout()
plt.show()
