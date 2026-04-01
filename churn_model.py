# ================================
# Customer Churn Prediction Project
# ================================

# 📦 Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# ================================
# 📂 Load Dataset
# ================================
df = pd.read_csv("churn_data.csv")   # change file name if needed

print("Dataset Loaded ✅")
print(df.head())

# ================================
# 🧹 Data Cleaning
# ================================
df.drop_duplicates(inplace=True)

# Fill missing values
df.fillna(0, inplace=True)

# ================================
# ⚡ Feature Engineering
# ================================

# Total Spend
df['TotalSpend'] = df['MonthlyCharges'] * df['tenure']

# Avg Monthly Spend
df['AvgMonthlySpend'] = df['TotalSpend'] / (df['tenure'] + 1)

# Tenure Groups
df['TenureGroup'] = pd.cut(df['tenure'],
                          bins=[0,12,24,48,60,100],
                          labels=['0-1yr','1-2yr','2-4yr','4-5yr','5+yr'])

# ================================
# 🔄 Convert Categorical → Numeric
# ================================
df = pd.get_dummies(df, drop_first=True)

# ================================
# 🎯 Define Features & Target
# ================================
X = df.drop("Churn_Yes", axis=1)   # target column (adjust if needed)
y = df["Churn_Yes"]

# ================================
# ✂️ Train-Test Split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# ⚖️ Feature Scaling (Optional)
# ================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ================================
# 🤖 Train Model
# ================================
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Trained ✅")

# ================================
# 🔮 Predictions
# ================================
y_pred = model.predict(X_test)

# ================================
# 📊 Evaluation
# ================================

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\n🎯 Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n📊 Confusion Matrix:\n", cm)

# Classification Report
print("\n📈 Classification Report:\n")
print(classification_report(y_test, y_pred))

# ================================
# 📊 Plot Confusion Matrix
# ================================
plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ================================
# 🔍 Feature Importance
# ================================
feature_importance = pd.Series(model.feature_importances_, index=X.columns)
feature_importance = feature_importance.sort_values(ascending=False)

print("\n🔥 Top 10 Important Features:\n")
print(feature_importance.head(10))