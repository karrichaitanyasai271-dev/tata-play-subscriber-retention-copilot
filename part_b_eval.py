"""Find the cheapest threshold on validation, then test once and save."""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from features import add_features
from part_b_split import CATEGORICAL, NUMERIC, make_preprocessor

os.makedirs("outputs", exist_ok=True)
COST_FN = 1200
COST_FP = 300


def cost(y_true, pred):
    """Cost = 1200 x missed churners + 300 x needless offers."""
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return int(COST_FN * fn + COST_FP * fp)


def best_threshold(model, X_val, y_val):
    """Try 0.10 to 0.90 in steps of 0.05 on validation only."""
    probs = model.predict_proba(X_val)[:, 1]
    best_t, best_c = 0.5, None
    print("threshold: val cost")
    for i in range(10, 91, 5):
        t = i / 100
        c = cost(y_val, (probs >= t).astype(int))
        print(f"{t:.2f}: {c}")
        if best_c is None or c < best_c:
            best_t, best_c = t, c
    print(f"cheapest threshold: {best_t:.2f}, val cost {best_c}")
    return best_t, best_c


def test_once(name, model, threshold, X_test, y_test):
    """Use the test set once only and print the score."""
    probs = model.predict_proba(X_test)[:, 1]
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"\n{name} test: TN {tn}, FP {fp}, FN {fn}, TP {tp}")
    print(f"precision {precision_score(y_test, pred):.3f}, "
          f"recall {recall_score(y_test, pred):.3f}, "
          f"F1 {f1_score(y_test, pred):.3f}, cost {cost(y_test, pred)}")
    print(f"bars: cost <= 74160: {cost(y_test, pred) <= 74160}, "
          f"recall >= 0.55: {recall_score(y_test, pred) >= 0.55}, "
          f"F1 >= 0.50: {f1_score(y_test, pred) >= 0.50}")
    return probs


def main():
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    data = add_features(subs, rech)
    X = data[NUMERIC + CATEGORICAL]
    y = data["churned"]
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=42
    )

    # tuned models, trained on train only for the threshold search
    rf = Pipeline([
        ("prep", make_preprocessor(NUMERIC)),
        ("model", RandomForestClassifier(max_depth=8, max_features=5, n_estimators=100, random_state=42)),
    ])
    rf.fit(X_train, y_train)
    lr = Pipeline([
        ("prep", make_preprocessor(NUMERIC)),
        ("model", LogisticRegression(C=100, max_iter=1000)),
    ])
    lr.fit(X_train, y_train)

    print("Random forest:")
    rf_t, rf_val_cost = best_threshold(rf, X_val, y_val)
    print("\nLogistic regression:")
    lr_t, lr_val_cost = best_threshold(lr, X_val, y_val)
    print(f"\nvalidation costs: forest {rf_val_cost}, logistic {lr_val_cost}")

    # test once on the test set, using the models trained on train only
    rf_probs = test_once("Random forest", rf, rf_t, X_test, y_test)
    lr_probs = test_once("Logistic regression", lr, lr_t, X_test, y_test)
    print(f"\nno action cost: {1200 * int(y_test.sum())}")
    print(f"offer everybody cost: {300 * int((y_test == 0).sum())}")

    # select by validation cost only, then save that model
    if rf_val_cost <= lr_val_cost:
        selected, selected_probs = rf, rf_probs
        print("\nselected model: random forest (cheaper on validation)")
    else:
        selected, selected_probs = lr, lr_probs
        print("\nselected model: logistic regression (cheaper on validation)")
    joblib.dump(selected, "outputs/churn_model.joblib")
    print("saved: outputs/churn_model.joblib")
    # reload check
    reloaded = joblib.load("outputs/churn_model.joblib")
    same = (reloaded.predict_proba(X_test)[:, 1] == selected_probs).all()
    print(f"reload check, probabilities identical: {same}")

    scores = pd.DataFrame({
        "subscriber_id": X_test.index.map(lambda i: data.loc[i, "subscriber_id"]),
        "churn_probability": selected_probs,
        "churned": y_test.values,
    })
    scores.to_csv("outputs/test_scores.csv", index=False)
    print(f"saved: outputs/test_scores.csv, {len(scores)} rows")

    # top forest features
    prep = rf.named_steps["prep"]
    names = prep.get_feature_names_out()
    importances = rf.named_steps["model"].feature_importances_
    top = pd.Series(importances, index=names).sort_values(ascending=False).head(5)
    print("\ntop 5 forest features:")
    print(top.to_string())
    # logistic coefficients
    lr_names = lr.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(lr.named_steps["model"].coef_[0], index=lr_names)
    print("\nlogistic coefficients for support_calls_90d, tenure_months, n_failed_6m:")
    for key in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
        print(f"{key}: {coefs[key]:.2f}")


if __name__ == "__main__":
    main()