"""Split the data and show the leakage experiment."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import add_features

NUMERIC = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAKAGE = ["closure_request_logged", "next_cycle_recharge_inr"]


def make_preprocessor(numeric_cols):
    """One ColumnTransformer, fit on train only."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, CATEGORICAL),
    ])


def run_model(X_train, y_train, X_val, y_val, numeric_cols):
    """Fit a random forest and return val accuracy and F1."""
    model = Pipeline([
        ("prep", make_preprocessor(numeric_cols)),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return accuracy_score(y_val, pred), f1_score(y_val, pred)


def main():
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    data = add_features(subs, rech)
    # turn the Yes/No leakage column into 1/0 so it can be used as a number
    data["closure_request_logged"] = (data["closure_request_logged"] == "Yes").astype(int)

    X = data[NUMERIC + CATEGORICAL]
    y = data["churned"]
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=42
    )
    print(f"train: {len(X_train)} rows, churners {int(y_train.sum())}")
    print(f"val: {len(X_val)} rows, churners {int(y_val.sum())}")
    print(f"test: {len(X_test)} rows, churners {int(y_test.sum())}")

    # ColumnTransformer check: fit on train only
    prep = make_preprocessor(NUMERIC)
    prep.fit(X_train)
    X_train_t = prep.transform(X_train)
    print(f"\ntransformed train shape: {X_train_t.shape} (31 columns expected)")
    imputer = prep.named_transformers_["num"].named_steps["imputer"]
    print(f"median age from train imputer: {imputer.statistics_[1]}")
    scaler = prep.named_transformers_["num"].named_steps["scaler"]
    print(f"scaler mean tenure (train): {scaler.mean_[0]:.2f}")
    print(f"full-data mean tenure: {data['tenure_months'].mean():.2f}")

    # Leakage experiment on validation, median imputer, random forest
    X_leak_train = data.loc[X_train.index, NUMERIC + LEAKAGE + CATEGORICAL]
    X_leak_val = data.loc[X_val.index, NUMERIC + LEAKAGE + CATEGORICAL]
    acc, f1 = run_model(X_leak_train, y_train, X_leak_val, y_val, NUMERIC + LEAKAGE)
    print(f"\nwith leakage: val accuracy {acc:.3f}, F1 {f1:.3f}")
    acc, f1 = run_model(X_train, y_train, X_val, y_val, NUMERIC)
    print(f"without leakage: val accuracy {acc:.3f}, F1 {f1:.3f}")
    print("Leakage columns are never used as features after this check.")


if __name__ == "__main__":
    main()