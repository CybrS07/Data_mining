import pandas as pd
import numpy as np

# Load dataset without using index_col
df = pd.read_csv("LAB_1/Iris.csv")

# Drop duplicate rows and the 'Id' column
df = df.drop_duplicates()
df = df.drop(columns=["Id"], errors="ignore")

print(df.info())

 
""" Task#1: Display the first 10 rows of the dataset """
print("Task 1:")
print(df.head(10))
print("\n")

""" Task#2: Display the last 5 rows of the dataset """
print("Task 2:")
print(df.tail(5))
print("\n")

""" Task#3: Find the number of rows and columns using shape """
print("Task 3:")
print(df.shape)
print("\n")

""" Task#4: Display only the petal length column """
print("Task 4:")
print(df["PetalLengthCm"])
print("\n")

""" Task#5: Find the maximum value of each numerical column """
print("Task 5:")
print(df.select_dtypes(include="number").max())
print("\n")

""" Task#6: Find the minimum value of each numerical column """
print("Task 6:")
print(df.select_dtypes(include="number").min())
print("\n")

""" Task#7: Find the average of each numerical column """
print("Task 7:")
print(df.select_dtypes(include="number").mean())
print("\n")

""" Task#8: Count the number of observations for each species """
print("Task 8:")
print(df["Species"].value_counts())
print("\n")

""" Task#9: Calculate the percentage of observations belonging to each species """
print("Task 9:")
print(df["Species"].value_counts(normalize=True) * 100)
print("\n")

""" Task#10: Convert numerical species codes into actual species names (if encoded as 0, 1, 2) """
print("Task 10:")
species_mapping = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
if df["Species"].dtype != "object":
    df["Species"] = df["Species"].map(species_mapping)
print(df["Species"].head())
print("\n")

""" Task#12: Custom Data Analyst Questions """
print("Task 12:")
# Question 1: What is the average petal length for each species?
print("Average Petal Length by Species:")
print(df.groupby("Species")["PetalLengthCm"].mean())
print("\n")

# Question 2: Which species has the largest average sepal width?
print("Average Sepal Width by Species:")
print(df.groupby("Species")["SepalWidthCm"].mean())
print("\n")

