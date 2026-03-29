import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("penguins.csv")

# 1. Check null values and count
print("Null values:\n", df.isnull().sum())

# 2. Visualize null values
plt.figure(figsize=(8,5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.show()

# 3. Handle null values
for col in df.select_dtypes(include=np.number).columns:
    df[col].fillna(df[col].mean(), inplace=True)

for col in df.select_dtypes(include='object').columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Verify nulls handled
print("After handling nulls:\n", df.isnull().sum())

# 4. Pair plot
sns.pairplot(df)
plt.show()

# 5. Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# 6. Boxplot for numerical features
plt.figure(figsize=(10,6))
df.boxplot()
plt.title("Boxplot of Numerical Features")
plt.show()

# 7. Count plot for Gender
plt.figure(figsize=(6,4))
sns.countplot(x='sex', data=df)
plt.title("Count Plot of Gender")
plt.show()