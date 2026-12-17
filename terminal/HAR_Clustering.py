"""
DSC306 Final Project - Variation 6
Discovering human activities from smartphone sensor data WITHOUT labels.

What this script does:
  1. Loads the data (10,299 sensor windows, 561 features each)
  2. Prepares it (PCA to shrink 561 features to a few dozen)
  3. Runs 4 clustering methods: K-means, Spectral, Autoencoder + K-means, GMM
  4. Checks each method 3 ways: internal scores, stability, and true labels
     (including cluster-vs-activity and cluster-vs-subject tables)
  5. Compares all methods, for k = 6 and k = 2

Rule: the activity label and subject ID are NEVER given to the clustering.
      We only use them at the end to check how good the clusters are.

How to run:  python HAR_Clustering.py
Put har_combined.csv (or har_combined.zip) in the same folder as this file.
If neither is there, the script downloads the data itself.
Plots are saved in a "figures" folder. Tables are printed in the terminal.
"""

# ---------------------------------------------------------------------------
# 0. SETUP
# ---------------------------------------------------------------------------
import os

# Hide TensorFlow's long info messages (must be set BEFORE importing tensorflow)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
import zipfile
import urllib.request
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score, normalized_mutual_info_score)
from tensorflow import keras

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.precision", 3)

# Work inside the folder where this script is saved, so it always finds the data
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("figures", exist_ok=True)

# Fix random seeds so every run gives the same results
SEED = 42
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)


def save_plot(name):
    """Save the current plot as an image in the figures folder.
    The plot stays open, and all plots are shown in windows at the end of the script."""
    path = os.path.abspath(f"figures/{name}.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    print(f"   (plot saved: {path})")


def title(text):
    """Print a section heading in the terminal."""
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


# ---------------------------------------------------------------------------
# 1. LOAD THE DATA
# Dataset: Human Activity Recognition Using Smartphones (UCI, 2012).
# The original comes as separate train and test folders; we join them.
# ---------------------------------------------------------------------------
title("1. LOADING DATA")

# Use har_combined.csv if you have it, otherwise har_combined.zip, otherwise download
if os.path.exists("har_combined.csv"):
    DATA_FILE = "har_combined.csv"
else:
    DATA_FILE = "har_combined.zip"

if not os.path.exists(DATA_FILE):
    print("Dataset not found -> downloading from UCI (about 60 MB, please wait)...")
    url = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
    urllib.request.urlretrieve(url, "har.zip")
    zipfile.ZipFile("har.zip").extractall()
    zipfile.ZipFile("UCI HAR Dataset.zip").extractall()
    folder = "UCI HAR Dataset/"

    names = pd.read_csv(folder + "features.txt", sep=r"\s+", header=None)[1]
    # Some feature names repeat in the original file, so we add a number to make them unique
    names = [f"{n}_{i}" if dup else n for i, (n, dup) in enumerate(zip(names, names.duplicated(keep=False)))]
    activity_names = dict(pd.read_csv(folder + "activity_labels.txt", sep=r"\s+", header=None).values)

    parts = []
    for split in ["train", "test"]:
        X = pd.read_csv(f"{folder}{split}/X_{split}.txt", sep=r"\s+", header=None, names=names)
        subj = pd.read_csv(f"{folder}{split}/subject_{split}.txt", header=None)[0].rename("subject")
        act = pd.read_csv(f"{folder}{split}/y_{split}.txt", header=None)[0].map(activity_names).rename("activity")
        parts.append(pd.concat([subj, act, X], axis=1))
    pd.concat(parts, ignore_index=True).to_csv("har_combined.zip", index=False, float_format="%.6f",
                                               compression={"method": "zip", "archive_name": "har_combined.csv"})

print("Reading", DATA_FILE, "...")
df = pd.read_csv(DATA_FILE)
print("Rows and columns:", df.shape)

# Keep the labels aside - used ONLY for checking results at the end
activity = df["activity"].values
subject = df["subject"].values
X = df.drop(columns=["subject", "activity"]).values      # the 561 sensor features

# 1 = moving activity, 0 = still activity (used to check k = 2)
moving = np.isin(activity, ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"]).astype(int)


# ---------------------------------------------------------------------------
# 2. EXPLORE AND CLEAN
# ---------------------------------------------------------------------------
title("2. EXPLORING THE DATA")

print("Missing values :", df.isna().sum().sum())
print("Duplicate rows :", df.duplicated().sum())
print("Value range    : %.2f to %.2f" % (X.min(), X.max()))
print("\nWindows per activity:")
print(df["activity"].value_counts())
# No missing values or duplicates -> no rows removed.

df["activity"].value_counts().plot.bar(title="Windows per activity", figsize=(7, 4))
save_plot("01_activity_counts")


# ---------------------------------------------------------------------------
# 3. PREPARE THE DATA
# Scaling: the dataset authors already scaled every feature to [-1, 1], so we
#          keep that scale (standardising again would blow up noisy features).
# PCA:     many of the 561 features are near copies of each other. PCA squeezes
#          them into fewer, uncorrelated components that keep 90% of the information.
# ---------------------------------------------------------------------------
title("3. PREPARING THE DATA (PCA)")

pca = PCA(n_components=0.90, random_state=SEED)
X_pca = pca.fit_transform(X)
print(f"PCA reduced 561 features to {X_pca.shape[1]} components (90% of variance kept)")

# 2-D picture of the data coloured by the true activity (just for looking)
plt.figure(figsize=(7, 5))
for act in np.unique(activity):
    m = activity == act
    plt.scatter(X_pca[m, 0], X_pca[m, 1], s=3, label=act)
plt.legend(markerscale=4, fontsize=7)
plt.title("True activities on the first 2 PCA components")
save_plot("02_pca_true_activities")


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS FOR CHECKING RESULTS
# ---------------------------------------------------------------------------
results = []     # one row of scores per method, for the final comparison table


# A few easy-to-understand features used to describe (profile) each cluster
PROFILE_FEATURES = ["tBodyAccMag-mean()",      # how much the body moves
                    "tGravityAcc-mean()-X",    # which way gravity points = body/phone position
                    "angle(X,gravityMean)"]    # angle between the phone and gravity


def check_clusters(name, file_tag, labels):
    """Validate one clustering result exactly as the project asks:
    (a) internal scores, (c) ARI + NMI vs activity, cluster-by-activity and
    cluster-by-subject tables, then name and profile every cluster."""
    scores = {
        "method": name,
        # (a) INTERNAL scores - need no labels
        "silhouette": silhouette_score(X_pca, labels, sample_size=4000, random_state=SEED),  # higher = better
        "davies_bouldin": davies_bouldin_score(X_pca, labels),                               # lower = better
        # (c) EXTERNAL scores - compare with the true activity (1 = perfect, 0 = random)
        "ARI": adjusted_rand_score(activity, labels),
        "NMI": normalized_mutual_info_score(activity, labels),
    }
    results.append(scores)
    print(pd.Series(scores).drop("method").round(3).to_string())

    # Cross-table 1: how many windows of each ACTIVITY fall into each cluster
    act_table = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(activity, name="activity"))
    print("\nCluster vs activity:")
    print(act_table)
    plt.figure(figsize=(8, 3.5))
    sns.heatmap(act_table, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name}: cluster vs activity")
    save_plot(f"{file_tag}_cluster_vs_activity")

    # Cross-table 2: how many windows of each PERSON fall into each cluster
    # (if one person fills most of a cluster, it groups people, not activities)
    subj_table = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(subject, name="subject"))
    print("\nCluster vs subject:")
    print(subj_table)
    plt.figure(figsize=(14, 3.5))
    sns.heatmap(subj_table, cmap="Greens")
    plt.title(f"{name}: cluster vs subject")
    save_plot(f"{file_tag}_cluster_vs_subject")

    # Name and profile every cluster: majority activity, purity, biggest person, average features
    profile = df[PROFILE_FEATURES].groupby(pd.Series(labels, name="cluster")).mean()
    profile.insert(0, "size", act_table.sum(1))
    profile.insert(1, "name (majority activity)", act_table.idxmax(1))
    profile.insert(2, "purity_%", (100 * act_table.max(1) / act_table.sum(1)).round(1))
    profile.insert(3, "top_subject_%", (100 * subj_table.max(1) / subj_table.sum(1)).round(1))
    print("\nCluster names and profiles:")
    print(profile)


def stability(run_method):
    """
    (b) STABILITY: run the method 3 times, each time on a random 80% of the data
    with a different seed. Then measure how much the runs agree (ARI, 1 = identical).
    """
    rng = np.random.default_rng(SEED)
    n = len(X_pca)
    runs = []
    for seed in range(3):
        rows = np.sort(rng.choice(n, int(0.8 * n), replace=False))
        labels = np.full(n, -1)                     # -1 = row not used in this run
        labels[rows] = run_method(X_pca[rows], seed)
        runs.append(labels)
    agreements = []
    for a, b in combinations(runs, 2):
        both = (a >= 0) & (b >= 0)                  # compare only rows used in both runs
        agreements.append(adjusted_rand_score(a[both], b[both]))
    return np.mean(agreements)


stability_scores = {}
k2_scores = {}     # how well k = 2 matches moving vs still


# ---------------------------------------------------------------------------
# 4. METHOD 1 (BASELINE): K-MEANS
# How it works: place k centres, give each point to its nearest centre,
# move each centre to the middle of its points, repeat until nothing changes.
# ---------------------------------------------------------------------------
title("4. K-MEANS")

# Choose k with evidence: elbow plot (inertia) and silhouette for k = 2..10
ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X_pca)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X_pca, km.labels_, sample_size=4000, random_state=SEED))
    print(f"   k={k}: silhouette = {sil[-1]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(ks, inertia, "o-"); ax[0].set_title("Elbow plot"); ax[0].set_xlabel("k")
ax[1].plot(ks, sil, "o-"); ax[1].set_title("Silhouette vs k"); ax[1].set_xlabel("k")
save_plot("03_kmeans_choose_k")
print("Best silhouette at k =", list(ks)[int(np.argmax(sil))], "-> strongest split is 2 groups")


def kmeans(data, k, seed=SEED):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(data)


km6 = kmeans(X_pca, 6)
k2_scores["K-means"] = adjusted_rand_score(moving, kmeans(X_pca, 2))
check_clusters("K-means (k=6)", "kmeans", km6)
stability_scores["K-means (k=6)"] = stability(lambda d, s: kmeans(d, 6, s))


# ---------------------------------------------------------------------------
# 5. METHOD 2 (ADVANCED): SPECTRAL CLUSTERING
# How it works:
#   1. connect every point to its n_neighbors most similar points (a graph)
#   2. use the eigenvectors of this graph to give each point new coordinates
#      where well-connected points sit close together
#   3. run K-means on those new coordinates
# Why: it follows connections, so it can find curved / stretched groups
#      that plain K-means (which likes round groups) misses.
# ---------------------------------------------------------------------------
title("5. SPECTRAL CLUSTERING")


def spectral(data, k, seed=SEED, neighbors=20):
    return SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=neighbors,
                              assign_labels="cluster_qr", random_state=seed).fit_predict(data)


# Tune n_neighbors using the silhouette score (no labels used to choose)
best_sil, best_nn = -1, None
for nn in [10, 20, 40]:
    sil_nn = silhouette_score(X_pca, spectral(X_pca, 6, neighbors=nn), sample_size=4000, random_state=SEED)
    print(f"   n_neighbors={nn}: silhouette = {sil_nn:.3f}")
    if sil_nn > best_sil:
        best_sil, best_nn = sil_nn, nn
print("Chosen n_neighbors =", best_nn)

sc6 = spectral(X_pca, 6, neighbors=best_nn)
k2_scores["Spectral"] = adjusted_rand_score(moving, spectral(X_pca, 2, neighbors=best_nn))
check_clusters("Spectral (k=6)", "spectral", sc6)
stability_scores["Spectral (k=6)"] = stability(lambda d, s: spectral(d, 6, s, best_nn))


# ---------------------------------------------------------------------------
# 6. METHOD 3 (ADVANCED): AUTOENCODER + K-MEANS
# How it works: a neural network learns to squeeze each 561-number input into
# just 10 numbers (the "code") and rebuild the input from them:
#     561 -> 128 -> 32 -> [10] -> 32 -> 128 -> 561
# To rebuild well, the 10-number code must keep the most important patterns.
# We then run K-means on the 10-number codes.
# Deep models vary between runs, so we train 3 times with 3 seeds.
# ---------------------------------------------------------------------------
title("6. AUTOENCODER + K-MEANS (training 3 times, takes a minute)")


def train_autoencoder(seed):
    keras.utils.set_random_seed(seed)
    inp = keras.Input(shape=(561,))
    x = keras.layers.Dense(128, activation="relu")(inp)          # encoder
    x = keras.layers.Dense(32, activation="relu")(x)
    code = keras.layers.Dense(10)(x)                              # the 10-number code
    x = keras.layers.Dense(32, activation="relu")(code)          # decoder
    x = keras.layers.Dense(128, activation="relu")(x)
    out = keras.layers.Dense(561, activation="tanh")(x)          # tanh gives values in [-1, 1] like the input

    model = keras.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")                   # loss = how badly it rebuilds the input
    history = model.fit(X, X, epochs=60, batch_size=128, validation_split=0.2, verbose=0,
                        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    encoder = keras.Model(inp, code)                              # keep only the compressing half
    return encoder.predict(X, verbose=0), history


ae_labels, ae_codes, ae_aris = [], [], []
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
for i, seed in enumerate([1, 2, 3]):
    codes, history = train_autoencoder(seed)
    labels = kmeans(codes, 6)
    ae_codes.append(codes)
    ae_labels.append(labels)
    ae_aris.append(adjusted_rand_score(activity, labels))
    print(f"   run {i + 1} (seed {seed}): ARI vs activity = {ae_aris[-1]:.3f}")
    # Training and validation loss should fall together (if validation rises -> overfitting)
    axes[i].plot(history.history["loss"], label="train")
    axes[i].plot(history.history["val_loss"], label="validation")
    axes[i].set_title(f"Autoencoder loss, seed {seed}")
    axes[i].legend()
save_plot("04_autoencoder_loss")
print("ARI over 3 runs: mean %.3f, std %.3f" % (np.mean(ae_aris), np.std(ae_aris)))

middle = int(np.argsort(ae_aris)[1])            # use the middle run (not the luckiest) for the comparison
ae6 = ae_labels[middle]
k2_scores["Autoencoder"] = adjusted_rand_score(moving, kmeans(ae_codes[middle], 2))
check_clusters("Autoencoder+K-means (k=6)", "autoencoder", ae6)
# Stability here = agreement between the 3 separately trained networks
stability_scores["Autoencoder+K-means (k=6)"] = np.mean(
    [adjusted_rand_score(a, b) for a, b in combinations(ae_labels, 2)])


# ---------------------------------------------------------------------------
# 7. METHOD 4 (OUR CHOICE): GAUSSIAN MIXTURE MODEL (GMM)
# Why: each cluster is a Gaussian "cloud" with its own shape and size, and every
# window gets a PROBABILITY for each cluster (e.g. 50% sitting / 50% standing),
# so uncertain windows can be flagged instead of forced into one group.
# Tuning: choose the number of components with BIC (lower = better).
# ---------------------------------------------------------------------------
title("7. GAUSSIAN MIXTURE MODEL")


def gmm(data, k, seed=SEED):
    return GaussianMixture(n_components=k, covariance_type="full", random_state=seed).fit(data).predict(data)


bics = []
for k in ks:
    bics.append(GaussianMixture(n_components=k, covariance_type="full", random_state=SEED).fit(X_pca).bic(X_pca))
    print(f"   k={k}: BIC = {bics[-1]:.0f}")
plt.figure(figsize=(6, 3.5)); plt.plot(ks, bics, "o-"); plt.xlabel("k"); plt.title("GMM: BIC vs k")
save_plot("05_gmm_bic")
# BIC keeps falling on big datasets, so we use k = 6 to match the client's question.

gm6 = gmm(X_pca, 6)
k2_scores["GMM"] = adjusted_rand_score(moving, gmm(X_pca, 2))
check_clusters("GMM (k=6)", "gmm", gm6)
stability_scores["GMM (k=6)"] = stability(lambda d, s: gmm(d, 6, s))


# ---------------------------------------------------------------------------
# 8. COMPARE ALL METHODS
# ---------------------------------------------------------------------------
title("8. COMPARISON OF ALL METHODS (k = 6)")

summary = pd.DataFrame(results).set_index("method")
summary["stability"] = pd.Series(stability_scores)
print(summary.round(3))
print("\nBest method (highest ARI):", summary["ARI"].idxmax())

print("\nk = 2: does each method split MOVING vs STILL? (ARI, 1 = perfect)")
for name, score in k2_scores.items():
    print(f"   {name:<12} {score:.3f}")

# Plot: clusters of each method on the first 2 PCA components (compare with plot 02)
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, (name, labels) in zip(axes, [("K-means", km6), ("Spectral", sc6), ("Autoencoder", ae6), ("GMM", gm6)]):
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, s=3, cmap="tab10")
    ax.set_title(name)
save_plot("06_clusters_on_pca")

title("DONE - all plots saved in: " + os.path.abspath("figures"))

# Open every plot in its own window. The script ends when you close all the windows.
print("Opening plot windows... close them all to finish.")
plt.show()