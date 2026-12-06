"""Spend model on non-churned subscribers and revenue at risk."""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)
FEATURES = [
    "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
    "sports_hours_per_week", "channels_watched", "add_on_count",
    "monthly_recharge_inr",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def main():
    subs = pd.read_csv("data/clean/subscribers.csv")
    scores = pd.read_csv("outputs/test_scores.csv")
    segments = pd.read_csv("outputs/segments.csv")

    # collinearity: pairs with |r| > 0.9 among the spend features
    corr = subs[FEATURES].corr()
    print("collinearity pairs |r| > 0.9:")
    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            r = corr.iloc[i, j]
            if abs(r) > 0.9:
                print(f"{FEATURES[i]} - {FEATURES[j]}: {r:.3f}")

    # spend model: churned = 0 only, target is next_cycle_recharge_inr
    data = subs[subs["churned"] == 0].dropna(subset=["next_cycle_recharge_inr"])
    X = data[FEATURES]
    y = data["next_cycle_recharge_inr"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nspend model: train {len(X_train)}, test {len(X_test)}")

    def show(name, model):
        pred = model.predict(X_test)
        print(f"{name}: test R2 {r2_score(y_test, pred):.3f}, "
              f"MAE {mean_absolute_error(y_test, pred):.1f}, "
              f"RMSE {np.sqrt(mean_squared_error(y_test, pred)):.1f}")
        return pred

    linear = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    linear.fit(X_train, y_train)
    show("Linear", linear)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        {"model__alpha": ALPHAS}, cv=5, scoring="r2",
    )
    ridge_grid.fit(X_train, y_train)
    print(f"Ridge best alpha: {ridge_grid.best_params_['model__alpha']}")
    show("Ridge", ridge_grid.best_estimator_)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=5000))]),
        {"model__alpha": ALPHAS}, cv=5, scoring="r2",
    )
    lasso_grid.fit(X_train, y_train)
    print(f"Lasso best alpha: {lasso_grid.best_params_['model__alpha']}")
    show("Lasso", lasso_grid.best_estimator_)
    lasso_coefs = pd.Series(
        lasso_grid.best_estimator_.named_steps["model"].coef_, index=FEATURES
    )
    print("Lasso coefficients:")
    print(lasso_coefs.round(2).to_string())
    print(f"Lasso zeroes: {list(lasso_coefs[lasso_coefs == 0].index)}")

    # stability: 5 x 80% subsamples, hours coefficient (as fitted, on scaled data)
    print("\nstability (hours coefficient over 5 x 80% subsamples):")
    for label, alpha in [("Linear", None), ("Ridge alpha=30", 30)]:
        coefs = []
        for k in range(5):
            sub = data.sample(frac=0.8, random_state=k)
            if alpha is None:
                m = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
            else:
                m = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])
            m.fit(sub[FEATURES], sub["next_cycle_recharge_inr"])
            coefs.append(m.named_steps["model"].coef_[FEATURES.index("hours_watched_per_week")])
        print(f"{label}: {np.round(coefs, 2)}, population std {np.std(coefs):.2f}")

    # revenue at risk: best model is Ridge, use it for every test subscriber
    best = ridge_grid.best_estimator_
    test = scores.merge(segments, on="subscriber_id").merge(
        subs[["subscriber_id"] + FEATURES], on="subscriber_id"
    )
    test["predicted_next_recharge_inr"] = best.predict(test[FEATURES])
    test["revenue_at_risk_inr"] = test["churn_probability"] * test["predicted_next_recharge_inr"]
    top15 = test.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    out = top15[[
        "subscriber_id", "churn_probability", "predicted_next_recharge_inr",
        "revenue_at_risk_inr", "segment_name", "churned",
    ]]
    out.to_csv("outputs/retention_priority.csv", index=False)
    print(f"\nsaved: outputs/retention_priority.csv, {len(out)} rows")
    print(f"churned in top 15: {int(out['churned'].sum())}")
    print(f"total revenue at risk in top 15: INR {out['revenue_at_risk_inr'].sum():.2f}")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()