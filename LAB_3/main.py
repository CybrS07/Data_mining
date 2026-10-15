import pandas as pd
import numpy as np

df = pd.read_csv("LAB_3/Titanic-Dataset.csv")

# Basic Sets
#remove """ start and bottom of basic set 
"""      
print(df.head())
print(df.tail())
print(df.shape)
print(df.info()) #column with datatypes
print(df.describe()) # count, min, max, percentile
"""
# Data Quality
print(df['Embarked'].unique())
print(df['Fare'].unique())
print(df[['Age', 'Fare', 'Pclass']].describe())
print("\n")
df = df.sort_values('Fare', ascending=False)
print(df['Fare'])

# filling the empty/null vlaues, and removeing the unnecessary items
df = df.drop(columns=["PassengerId","Name","Fare","Cabin"])
print(df.info()) #column with datatypes
