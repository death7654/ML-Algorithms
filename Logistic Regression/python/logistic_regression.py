import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import numpy as np

data = load_breast_cancer()
X = data.data
y = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000, C=np.inf)
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"Training Set Accuracy: {train_acc * 100:.2f}%")
print(f"Test Set Accuracy:     {test_acc * 100:.2f}%")

model_full = LogisticRegression(max_iter=1000)
model_full.fit(X_scaled, y)
full_pred = model_full.predict(X_scaled)
print(f"Full Dataset Accuracy: {accuracy_score(y, full_pred) * 100:.2f}%")