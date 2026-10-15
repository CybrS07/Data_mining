# ==========================================
# DATA MINING LAB REVISION ACTIVITY - TITANIC
# ==========================================

# ------------------------------------------
# Part 1 - Load the Titanic Dataset
# ------------------------------------------
from sklearn.datasets import fetch_openml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

titanic = fetch_openml("titanic", version=1, as_frame=True)
df = titanic.frame
df = df.head(200).copy()


# ------------------------------------------
# Task 1 - Inspect the Dataset
# ------------------------------------------
print(df.head())
print(df.tail())
print(df.shape)
print(df.dtypes)
print(df.describe())

# Q1. 200 rows, 14 columns
# Q2. pclass, age, sibsp, parch, fare
# Q3. sex, embarked, survived
# Q4. Column data types, total non-null counts, and memory usage.


# ------------------------------------------
# Task 2 - Investigate Missing Values
# ------------------------------------------
df.isnull().sum()

# Q5. body
# Q6. Missing values can cause algorithm failure, introduce bias, or distort metrics.


# ------------------------------------------
# Task 3 - Examine Missing Age Values
# ------------------------------------------
df[df['age'].isnull()]
df['age'].mean()
df['age'].median()
df['age'] = df['age'].fillna(df['age'].median())
df['age'].isnull().sum()
#Q7. Why might the median be preferable to the mean when a numerical variable contains extreme observations?
#mean can produce outlier

# ------------------------------------------
# Task 4 - Check for Duplicate Records
# ------------------------------------------
df.duplicated()
df.duplicated().sum()
df[df.duplicated()]
print(len(df))
df = df.drop_duplicates()
print(len(df))
#Q8. Why can duplicate observations distort a data-mining result?
# it overrepresent the data cauing an 


# ------------------------------------------
# Task 5 - Explore Categorical Variables
# ------------------------------------------
for col in ['sex', 'embarked', 'pclass']:
    print(df[col].unique())
    print(df[col].value_counts())

#Q9. Which variable represents passenger gender?
#Q10. Which variable represents the port of embarkation?
#Q11. Is pclass truly continuous numerical data simply because it contains numbers 1, 2 and 3? Explain.
# Q9. sex
# Q10. embarked
# Q11. No, pclass is ordinal categorical


# ------------------------------------------
# Task 6 - Visualize Passenger Classes
# ------------------------------------------
df['pclass'].value_counts().sort_index().plot(kind='bar')
plt.title('Passenger Count by Class')
plt.xlabel('Passenger Class')
plt.ylabel('Count')
plt.show()

df['sex'].value_counts().plot(kind='bar')
plt.title('Passenger Count by Sex')
plt.xlabel('Sex')
plt.ylabel('Count')
plt.show()

# Q12. Class 1 (1st Class)


# ------------------------------------------
# Task 7 - Investigate Fare for Outliers
# ------------------------------------------
df['fare'].describe()

plt.boxplot(df['fare'].dropna())
plt.title('Boxplot of Fare')
plt.show()

Q1 = df['fare'].quantile(0.25)
Q3 = df['fare'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df['Fare_Outlier'] = (df['fare'] < lower_bound) | (df['fare'] > upper_bound)
df['Fare_Outlier'].sum()
#Q13. How many observations are identified as potential fare outliers?
# Q13. 18
#Q14. Does an outlier automatically mean the observation is incorrect? Explain.
# Q14. No, outliers can represent valid, natural variations in data (e.g., luxury first-class tickets).


# ------------------------------------------
# Task 8 - Create Age Groups
# ------------------------------------------
bins = [-1, 12, 19, 39, 59, 100]
labels = ['Child', 'Teen', 'Young Adult', 'Middle Aged', 'Senior']
df['Age_Group'] = pd.cut(df['age'], bins=bins, labels=labels)

df[['age', 'Age_Group']]
print(df['Age_Group'].value_counts())

# Q15. Granular numerical precision and exact age differences.


# ------------------------------------------
# Task 9 - One-Hot Encode Gender
# ------------------------------------------
sex_dummies = pd.get_dummies(df['sex'], prefix='sex')
df = pd.concat([df, sex_dummies], axis=1)

# Q16. It avoids implying a false ordinal ranking or mathematical scale between categories.


# ------------------------------------------
# Task 10 - One-Hot Encode Embarkation Port
# ------------------------------------------
df['embarked'].unique()
embarked_dummies = pd.get_dummies(df['embarked'], prefix='embarked')
df = pd.concat([df, embarked_dummies], axis=1)

# Q17. It falsely implies an ordering (Southampton > Queenstown > Cherbourg) and unequal distance intervals between ports.


# ------------------------------------------
# Task 11 - Min-Max Normalization
# ------------------------------------------
df['Age_MinMax'] = (df['age'] - df['age'].min()) / (df['age'].max() - df['age'].min())
df['Fare_MinMax'] = (df['fare'] - df['fare'].min()) / (df['fare'].max() - df['fare'].min())

df[['age', 'Age_MinMax', 'fare', 'Fare_MinMax']]
df[['Age_MinMax', 'Fare_MinMax']].describe()

# Q18. 0
# Q19. 1
# Q20. Prevents variables with larger raw scales from disproportionately dominating distance calculations and model weights.


# ------------------------------------------
# Task 12 - Z-Score Standardization
# ------------------------------------------
df['Age_Z'] = (df['age'] - df['age'].mean()) / df['age'].std()
df['Fare_Z'] = (df['fare'] - df['fare'].mean()) / df['fare'].std()

df['Age_Z'].mean()
df['Fare_Z'].mean()

# Q21. The value is above the dataset mean.
# Q22. The value is below the dataset mean.
# Q23. The value is equal to or very close to the dataset mean.


# ------------------------------------------
# Task 13 - Compare Two Passengers Using Distance
# ------------------------------------------
p0 = df.loc[0, ['age', 'fare']].values
p1 = df.loc[1, ['age', 'fare']].values

p0_scaled = df.loc[0, ['Age_MinMax', 'Fare_MinMax']].values
p1_scaled = df.loc[1, ['Age_MinMax', 'Fare_MinMax']].values

manhattan_orig = np.sum(np.abs(p0 - p1))
euclidean_orig = np.sqrt(np.sum((p0 - p1) ** 2))

manhattan_scaled = np.sum(np.abs(p0_scaled - p1_scaled))
euclidean_scaled = np.sqrt(np.sum((p0_scaled - p1_scaled) ** 2))

# Q24. Yes.
# Q25. Unscaled variables with larger ranges disproportionately dictate distance metrics, distorting similarity results.


# ------------------------------------------
# Task 14 - Cosine Similarity
# ------------------------------------------
from sklearn.metrics.pairwise import cosine_similarity

features = df[['sibsp', 'parch', 'fare']].head(10).fillna(0)
sim_matrix = cosine_similarity(features)

sim_p0 = sim_matrix[0].copy()
sim_p0[0] = -1
most_similar_idx = np.argmax(sim_p0)

# Q26. A vector compared to itself shares the exact same orientation in feature space (angle = 0°).
# Q27. High similarity in vector direction/orientation regardless of magnitude.


# ------------------------------------------
# Task 15 - Command Recall Challenge
# ------------------------------------------
# A. df.head()
# B. df.shape
# C. df.isnull().sum()
# D. df.duplicated()
# E. df['sex'].value_counts()
# F. df['embarked'].unique()
# G. df['age'].fillna(df['age'].median(), inplace=True)
# H. df.drop_duplicates(inplace=True)
# I. pd.get_dummies(df)
# J. plt.boxplot(df['fare'].dropna())


# ------------------------------------------
# Task 16 - Debugging Challenge
# ------------------------------------------
# Error 1: df.head()
# Error 2: df['sex'].value_counts()
# Error 3: df.isnull().sum()
# Error 4: df.drop_duplicates()
# Error 5: df['age'].median()
# Error 6: pd.get_dummies(df['sex'])
# Error 7: plt.boxplot(df['fare'].dropna())


# ------------------------------------------
# Final Challenge
# ------------------------------------------
# Q28. Correct workflow:
# Check missing values -> Remove duplicates -> Scale variables -> Calculate distances -> Run clustering

# Q29. Fare will dominate because its scale difference (250) is overwhelmingly larger than age's scale difference (3).

# Q30.
# 1. df.isnull().sum()
# 2. df.fillna()
# 3. df.drop_duplicates()
# 4. pd.get_dummies()
# 5. pd.cut()