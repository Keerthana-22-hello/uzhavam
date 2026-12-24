import pandas as pd

# Read Excel file
df = pd.read_excel("soil_dataset.xlsx", engine="openpyxl")

# Save as CSV
df.to_csv("soil_dataset.csv", index=False)

print("Excel successfully converted to CSV!")
print(df.head())
print("Dataset shape:", df.shape)