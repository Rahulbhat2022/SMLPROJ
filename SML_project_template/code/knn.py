import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load train and holdout sets
train_df = pd.read_csv("train.csv")
holdout_df = pd.read_csv("holdout.csv")

X_train = train_df.drop(columns=["increase_stock"])
y_train = train_df["increase_stock"]

X_holdout = holdout_df.drop(columns=["increase_stock"])
y_holdout = holdout_df["increase_stock"]

# 2. Pipeline with StandardScaler + KNN (scales features cleanly before distance calculation)
knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())

# 3. Tune hyperparameters (focusing on K, weights, and distance metric) using F1
param_grid = {
    "kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 11, 15, 21, 31],
    "kneighborsclassifier__weights": ["uniform", "distance"],
    "kneighborsclassifier__metric": ["euclidean", "manhattan"],
}

grid = GridSearchCV(knn_pipe, param_grid, scoring="f1")
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_)

# 4. Cross-validate best estimator across the same 4 metrics as Method.py
best_knn = grid.best_estimator_
scores = cross_validate(
    best_knn,
    X_train,
    y_train,
    cv=10,
    scoring=["accuracy", "f1", "recall", "precision"],
)

print("\n--- 10-Fold CV on train.csv (mean, std) ---")
for name in ["accuracy", "f1", "recall", "precision"]:
    s = scores["test_" + name]
    print(f"{name:10s}: mean={s.mean():.3f}, std={s.std():.3f}")

# 5. Plot K vs. mean CV F1 score (uniform weights, Euclidean distance)
cv_res = pd.DataFrame(grid.cv_results_)
curve_df = cv_res[
    (cv_res["param_kneighborsclassifier__weights"] == "uniform")
    & (cv_res["param_kneighborsclassifier__metric"] == "euclidean")
].sort_values("param_kneighborsclassifier__n_neighbors")

plt.figure(figsize=(6, 4))
plt.plot(
    curve_df["param_kneighborsclassifier__n_neighbors"],
    curve_df["mean_test_score"],
    marker="o",
)
plt.xlabel("K (n_neighbors)")
plt.ylabel("Mean CV F1 Score")
plt.title("KNN Tuning Curve (Uniform, Euclidean)")
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/knn_tuning_curve.pdf", bbox_inches="tight")
plt.show()

# 6. Evaluate tuned KNN model on holdout.csv (unseen split)
best_knn.fit(X_train, y_train)
y_holdout_pred = best_knn.predict(X_holdout)

print("\n--- Holdout Set Performance (holdout.csv) ---")
print("accuracy :", round(accuracy_score(y_holdout, y_holdout_pred), 3))
print("f1       :", round(f1_score(y_holdout, y_holdout_pred), 3))
print("recall   :", round(recall_score(y_holdout, y_holdout_pred), 3))
print("precision:", round(precision_score(y_holdout, y_holdout_pred), 3))

ConfusionMatrixDisplay.from_predictions(y_holdout, y_holdout_pred)
plt.title("KNN Confusion Matrix (Holdout Set)")
plt.tight_layout()
plt.savefig("plots/knn_confusion_matrix.pdf", bbox_inches="tight")
plt.show()

print(grid.best_params_)
