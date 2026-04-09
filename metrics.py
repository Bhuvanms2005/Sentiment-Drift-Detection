import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("data/predictions.csv")

y_true = df["y_true"]
y_pred = df["y_pred"]

print("Accuracy:", accuracy_score(y_true, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))