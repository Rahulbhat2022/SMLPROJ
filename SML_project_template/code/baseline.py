import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

holdout = pd.read_csv("holdout.csv")
y = holdout["increase_stock"]

# Naive baseline: always guess low demand (0)
guess = [0] * len(y)

print("accuracy :", round(accuracy_score(y, guess), 3))
print("f1       :", round(f1_score(y, guess, zero_division=0), 3))
print("recall   :", round(recall_score(y, guess, zero_division=0), 3))
print("precision:", round(precision_score(y, guess, zero_division=0), 3))
