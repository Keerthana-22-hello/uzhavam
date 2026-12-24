import pandas as pd

# Load dataset
df = pd.read_csv("soil_dataset.csv")

# Basic information
print("\n--- DATASET OVERVIEW ---")
print("Shape:", df.shape)
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# First 10 records
print("\n--- FIRST 10 RECORDS ---")
print(df.head(10))

# Data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all"))