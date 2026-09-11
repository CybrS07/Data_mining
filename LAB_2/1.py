# Complete Lab Code Implementation
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Load dataset
iris = load_iris(as_frame=True)
df = iris.frame

# Rename columns and clean
df.columns = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
    "Species",
]
df = df.drop_duplicates()
df = df.drop(columns=["Id"], errors="ignore")

# Part 1: Histograms
for col in ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]:
  sns.histplot(data=df, x=col, kde=True)
  plt.show()

# Part 2: Boxplots
sns.boxplot(data=df, x="Species", y="PetalLengthCm")
plt.show()
sns.boxplot(data=df, x="Species", y="SepalLengthCm")
plt.show()

# Part 3: Scatter Plot & Pairplot
sns.scatterplot(data=df, x="PetalLengthCm", y="PetalWidthCm", hue="Species")
plt.show()

sns.pairplot(df, hue="Species")
plt.show()

# Part 4: Correlation Matrix & Heatmap
numeric_df = df.drop(columns="Species").select_dtypes(include="number")
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.show()

# Part 6: Groupby Species
print(df.groupby("Species", observed=True).mean())