from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
import numpy as np

def make_model():
    """The production model. Shared with the backtest so both always use the same configuration."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=200, C=0.01, tol=0.001)
    )


def prepare_training_data(df):
    string_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

    X = df.drop(columns=string_cols + [
        "target","pts","pts_opp","won",
        "usg%_roll10","usg%_opp_roll10","usg%_roll10_opp_history","mp"
    ])
    y = df["target"]

    return X, y


def time_split(X, y, test_size=0.2):
    return train_test_split(
        X, y,
        test_size=test_size,
        shuffle=False
    )


def cross_validate_model(model, X, y):
    tscv = TimeSeriesSplit(n_splits=5)
    scores = cross_val_score(model, X, y, cv=tscv, scoring="accuracy")
    return np.mean(scores)

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

def train_and_evaluate(model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, y_pred)

    return model, val_accuracy

def retrain_full(model, X, y):
    model.fit(X, y)
    return model

import joblib
import json
import os
from datetime import datetime, timezone

METRICS_PATH = "model_metrics.json"

# Accuracy gate. Home teams win ~54% of games, so a model below MIN_ACCURACY is barely
# better than "always pick home" and something is broken. Real NBA models top out around
# 68-70%, so anything above MAX_ACCURACY almost certainly means data leakage.
# MAX_DROP is ~2 standard errors on a ~2,700-game validation set.
MIN_ACCURACY = 0.60
MAX_ACCURACY = 0.75
MAX_DROP = 0.02


class ModelGateError(Exception):
    pass


def check_accuracy_gate(val_accuracy, metrics_path=METRICS_PATH):
    problems = []
    if val_accuracy < MIN_ACCURACY:
        problems.append(f"below floor {MIN_ACCURACY:.2f}")
    if val_accuracy > MAX_ACCURACY:
        problems.append(f"above ceiling {MAX_ACCURACY:.2f} (likely data leakage)")

    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            previous = json.load(f)["val_accuracy"]
        if val_accuracy < previous - MAX_DROP:
            problems.append(f"dropped more than {MAX_DROP:.2f} from previous model ({previous:.4f})")

    if problems:
        raise ModelGateError(
            f"New model rejected, validation accuracy {val_accuracy:.4f}: " + "; ".join(problems)
            + ". Existing model_pipeline.pkl was kept."
        )


def save_metrics(val_accuracy, cv_score, n_rows, metrics_path=METRICS_PATH):
    with open(metrics_path, "w") as f:
        json.dump({
            "val_accuracy": round(val_accuracy, 4),
            "cv_accuracy": round(cv_score, 4),
            "training_rows": n_rows,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, f, indent=2)


def save_model(model):
    path = "model_pipeline.pkl"
    joblib.dump(model, path)

def train_pipeline(df):

    X, y = prepare_training_data(df)

    X_train, X_val, y_train, y_val = time_split(X, y)

    model = make_model()


    cv_score = cross_validate_model(model, X_train, y_train)

    model, val_accuracy = train_and_evaluate(
        model,
        X_train, y_train,
        X_val, y_val
    )

    print(f"Cross-val accuracy: {cv_score:.4f}")
    print(f"Validation accuracy: {val_accuracy:.4f}")

    # Raises (and the workflow fails without committing) if the new model looks wrong.
    check_accuracy_gate(val_accuracy)

    model_pipeline = retrain_full(model, X, y)
    save_model(model_pipeline)
    save_metrics(val_accuracy, cv_score, len(X))

    return val_accuracy