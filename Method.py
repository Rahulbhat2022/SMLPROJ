from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import pandas as pd

df = pd.read_csv("train.csv")
y = df["increase_stock"]
X = df.drop(columns=["increase_stock"])

parameters = {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]}
log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
clf = GridSearchCV(log, parameters, scoring="f1")

clf.fit(X, y)
print(clf.best_params_)

scores = cross_validate(clf, X, y, cv=10, scoring=["accuracy", "f1", "recall", "precision"])
for name in ["accuracy", "f1", "recall", "precision"]:
    s = scores["test_" + name]
    print(name, round(s.mean(), 3), round(s.std(), 3))

holdout_df = pd.read_csv("holdout.csv")
y_holdout = holdout_df["increase_stock"]
X_holdout = holdout_df.drop(columns=["increase_stock"])

y_pred = clf.best_estimator_.predict(X_holdout)

print("\n--- Holdout Set Performance (holdout.csv) ---")
print("accuracy :", round(accuracy_score(y_holdout, y_pred), 3))
print("f1       :", round(f1_score(y_holdout, y_pred), 3))
print("recall   :", round(recall_score(y_holdout, y_pred), 3))
print("precision:", round(precision_score(y_holdout, y_pred), 3))
print("confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y_holdout, y_pred))
