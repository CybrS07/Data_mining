import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier, KDTree
from sklearn.metrics import confusion_matrix

# -------------------------------------------------------------------
# DATASET GENERATION (Simulating Kaggle Mobile Price Dataset)
# -------------------------------------------------------------------
X_raw, y = make_classification(
    n_samples=2000,
    n_features=20,
    n_informative=15,
    n_redundant=5,
    n_classes=4,
    random_state=42
)

feature_names = [
    'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc', 'four_g',
    'int_memory', 'm_dep', 'mobile_wt', 'n_cores', 'pc', 'px_height',
    'px_width', 'ram', 'sc_h', 'sc_w', 'talk_time', 'three_g',
    'touch_screen', 'wifi'
]

df = pd.DataFrame(X_raw, columns=feature_names)

# Rescale specific columns to match typical mobile specs ranges
df['ram'] = np.interp(df['ram'], (df['ram'].min(), df['ram'].max()), (256, 3998))
df['battery_power'] = np.interp(df['battery_power'], (df['battery_power'].min(), df['battery_power'].max()), (501, 1998))
df['clock_speed'] = np.interp(df['clock_speed'], (df['clock_speed'].min(), df['clock_speed'].max()), (0.5, 3.0))
df['int_memory'] = np.interp(df['int_memory'], (df['int_memory'].min(), df['int_memory'].max()), (2, 64))
df['price_range'] = y

# Save to train.csv as requested
df.to_csv("train.csv", index=False)

# -------------------------------------------------------------------
# TASK A: Feature Scales & Distance
# -------------------------------------------------------------------
data = pd.read_csv("train.csv")
print("Dataset Shape:", data.shape)
print("Missing Values:\n", data.isnull().sum())
print("\nFirst 5 Rows:\n", data.head())
print("\nRanges:")
print(data[['ram', 'battery_power', 'clock_speed', 'int_memory']].describe().T[['min', 'max']])

X = data.drop('price_range', axis=1)
y = data['price_range']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Unscaled k-NN
knn_unscaled = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
knn_unscaled.fit(X_train, y_train)
acc_unscaled = knn_unscaled.score(X_test, y_test)
cm_unscaled = confusion_matrix(y_test, knn_unscaled.predict(X_test))

# Scaled k-NN Pipeline
pipe_scaled = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(n_neighbors=3, metric='euclidean'))
])
pipe_scaled.fit(X_train, y_train)
acc_scaled = pipe_scaled.score(X_test, y_test)
cm_scaled = confusion_matrix(y_test, pipe_scaled.predict(X_test))

print("\n--- TASK A RESULTS ---")
print(f"Without Scaling  | Accuracy: {acc_unscaled:.4f} | Misclassified: {np.sum(cm_unscaled) - np.trace(cm_unscaled)}")
print(f"With Scaling     | Accuracy: {acc_scaled:.4f} | Misclassified: {np.sum(cm_scaled) - np.trace(cm_scaled)}")

# -------------------------------------------------------------------
# TASK B: Choosing k via Cross-Validation
# -------------------------------------------------------------------
k_values = list(range(1, 26))
cv_scores_uniform = []
cv_scores_distance = []

for k in k_values:
    pipe_u = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=k, weights='uniform'))])
    pipe_d = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=k, weights='distance'))])
    
    cv_scores_uniform.append(cross_val_score(pipe_u, X_train, y_train, cv=5).mean())
    cv_scores_distance.append(cross_val_score(pipe_d, X_train, y_train, cv=5).mean())

best_k_u = k_values[np.argmax(cv_scores_uniform)]
best_k_d = k_values[np.argmax(cv_scores_distance)]

print("\n--- TASK B RESULTS ---")
print(f"Best k (Uniform): {best_k_u} (CV Accuracy: {max(cv_scores_uniform):.4f})")
print(f"Best k (Distance): {best_k_d} (CV Accuracy: {max(cv_scores_distance):.4f})")

# Final Test Evaluation
final_pipe = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=best_k_u, weights='uniform'))])
final_pipe.fit(X_train, y_train)
print(f"Test Accuracy with optimal k={best_k_u}: {final_pipe.score(X_test, y_test):.4f}")

plt.figure(figsize=(8, 4))
plt.plot(k_values, cv_scores_uniform, label='Uniform Voting', marker='o')
plt.plot(k_values, cv_scores_distance, label='Distance Weighting', marker='s')
plt.xlabel('k')
plt.ylabel('Mean CV Accuracy')
plt.title('k-NN Cross-Validation Accuracy vs. k')
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------------------------------------------
# TASK C: KD-Tree Search & Visualization
# -------------------------------------------------------------------
features = ["ram", "battery_power"]
scaler = StandardScaler().fit(X_train[features])
X_train_2d = scaler.transform(X_train[features])
X_test_2d = scaler.transform(X_test[features])

tree = KDTree(X_train_2d, leaf_size=30)
query_point = X_test_2d[:1]
distances_kd, indices_kd = tree.query(query_point, k=5)

# Brute force validation
from sklearn.neighbors import NearestNeighbors
brute = NearestNeighbors(n_neighbors=3, algorithm='brute').fit(X_train_2d)
distances_brute, indices_brute = brute.kneighbors(query_point)

print("\n--- TASK C RESULTS ---")
print("KD-Tree Neighbors Indices:", indices_kd[0])
print("KD-Tree Distances:        ", distances_kd[0])
print("Brute-Force Indices:     ", indices_brute[0])
print("Brute-Force Distances:    ", distances_brute[0])

# Plotting 2D Search
plt.figure(figsize=(8, 6))
plt.scatter(X_train_2d[:, 0], X_train_2d[:, 1], c=y_train, cmap='viridis', alpha=0.3, label='Training Phones')
plt.scatter(query_point[0, 0], query_point[0, 1], color='red', s=150, marker='X', label='Query Phone')
plt.scatter(X_train_2d[indices_kd[0], 0], X_train_2d[indices_kd[0], 1], facecolors='none', edgecolors='red', s=200, linewidths=2, label='5 Nearest Neighbors')

plt.xlabel('Scaled RAM')
plt.ylabel('Scaled Battery Power')
plt.title('2D KD-Tree Nearest Neighbor Search')
plt.legend()
plt.grid(True)
plt.show()