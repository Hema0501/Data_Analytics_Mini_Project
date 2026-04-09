import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

data = pd.read_csv("heart.csv")

print("Dataset Shape:", data.shape)
print("\nColumns:\n", data.columns)
print("\nFirst 5 Rows:\n", data.head())

print("\nStatistical Summary:\n", data.describe())


plt.figure()
data['target'].value_counts().plot(kind='pie', autopct='%1.1f%%', startangle=90)
plt.title("Heart Disease Distribution (0 = No Disease, 1 = Disease)")
plt.ylabel("")
plt.show()


plt.figure()
sns.histplot(data['age'], kde=True)
plt.title("Age Distribution")
plt.show()


plt.figure()
sns.countplot(x='sex', hue='target', data=data)
plt.title("Gender vs Heart Disease (0=Female, 1=Male)")
plt.show()


plt.figure()
sns.countplot(x='cp', hue='target', data=data)
plt.title("Chest Pain Type vs Disease")
plt.show()


plt.figure(figsize=(12,8))
corr = data.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


plt.figure()
sns.boxplot(x='target', y='chol', data=data)
plt.title("Cholesterol vs Disease")
plt.show()


plt.figure()
sns.boxplot(x='target', y='trestbps', data=data)
plt.title("Resting Blood Pressure vs Disease")
plt.show()


plt.figure()
sns.scatterplot(x='age', y='chol', hue='target', data=data)
plt.title("Age vs Cholesterol (Disease Impact)")
plt.show()


sns.pairplot(data[['age', 'chol', 'trestbps', 'thalach', 'target']], hue='target')
plt.show()


print("\nKey Insights:")
print("- Age increases risk of heart disease.")
print("- Higher cholesterol levels are common in patients with disease.")
print("- Chest pain type is a strong indicator.")
print("- Maximum heart rate (thalach) is inversely related to disease.")
print("- Blood pressure has moderate correlation with disease.")
