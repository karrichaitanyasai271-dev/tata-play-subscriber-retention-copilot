"""Build the churn features from the clean tables."""
import pandas as pd

SNAP = pd.Timestamp("2026-03-31")
START_6M = pd.Timestamp("2025-10-01")


def add_features(subs, rech):
    """Add n_success_6m, n_failed_6m and recency_days to subscribers."""
    rech = rech.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    recent = rech[rech["recharge_date"] >= START_6M]
    counts = (
        recent.groupby(["subscriber_id", "status"])
        .size()
        .unstack(fill_value=0)
    )
    subs = subs.copy()
    subs["n_success_6m"] = subs["subscriber_id"].map(counts.get("success", 0)).fillna(0).astype(int)
    subs["n_failed_6m"] = subs["subscriber_id"].map(counts.get("failed", 0)).fillna(0).astype(int)
    last = (
        rech[rech["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )
    subs["recency_days"] = subs["subscriber_id"].map(last)
    subs["recency_days"] = (SNAP - subs["recency_days"]).dt.days
    return subs


def main():
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    out = add_features(subs, rech)
    print(f"rows: {len(out)}")
    print(f"missing recency_days: {int(out['recency_days'].isna().sum())}")
    print("n_success_6m:")
    print(out["n_success_6m"].value_counts().sort_index().to_string())
    print("n_failed_6m:")
    print(out["n_failed_6m"].value_counts().sort_index().to_string())
    print(out[["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()