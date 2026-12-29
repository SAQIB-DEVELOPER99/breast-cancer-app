"""Train the breast cancer model and save it."""
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path("models/model.pkl")
MIN_RECALL = 0.90
MIN_AUC = 0.98


def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = 1 - data.target  # make 1 = malignant, 0 = benign
    return X, y


def train(X_train, y_train):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000)),
    ])
    grid = GridSearchCV(
        pipe,
                {"model__alpha": [100, 10, 2, 1, 0.2, 0.1]},,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="roc_auc",
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    model = train(X_train, y_train)

    recall = recall_score(y_test, model.predict(X_test))
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"Recall: {recall:.3f}  ROC-AUC: {auc:.3f}")

    if recall < MIN_RECALL or auc < MIN_AUC:
        raise SystemExit("Model is below target, not saved.")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "columns": list(X.columns)}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()