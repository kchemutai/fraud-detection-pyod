# Fraud Detection using AutoEncoder (PyOD)

import pandas as pd
import numpy as np
from pyod.models.auto_encoder import AutoEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load dataset
df = pd.read_csv("creditcard.csv")

# Step 2: Explore data
print(df.head())
print(df.info())

# Step 3: Separate features and labels
X = df.drop("Class", axis=1)
y = df["Class"]

# Step 4: Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Step 6: Train AutoEncoder model
model = AutoEncoder(
    hidden_neuron_list=[64, 32, 32, 64],
    epoch_num=20,
    batch_size=32,
    contamination=0.017
)

model.fit(X_train)

# Step 7: Predictions
y_pred = model.predict(X_test)
y_scores = model.decision_function(X_test)

# Step 8: Evaluation
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nROC AUC Score:")
print(roc_auc_score(y_test, y_scores))

# Step 9: Visualization
sns.histplot(y_scores, bins=50)
plt.title("Anomaly Score Distribution")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()