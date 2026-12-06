"""KMeans segments, profiling and the new-subscriber check."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)
FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]


def main():
    subs = pd.read_csv("data/clean/subscribers.csv")
    scores = pd.read_csv("outputs/test_scores.csv")
    X = subs[FEATURES].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    print("K: inertia, silhouette")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(Xs)
        print(f"K={k}: {km.inertia_:.1f}, {silhouette_score(Xs, labels):.3f}")

    # choose K=4: the elbow flattens after 4 and the segments are clear
    k = 4
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    subs["segment_id"] = km.fit_predict(Xs)
    print(f"\nchosen K={k}, inertia {km.inertia_:.1f}")

    # profile each segment
    merged = subs.merge(scores[["subscriber_id", "churn_probability"]], on="subscriber_id", how="left")
    profile = merged.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
        mean_churn_prob=("churn_probability", "mean"),
    )
    print("\nsegment profile:")
    print(profile.round(2).to_string())

    # name segments: Premium = highest mean recharge, At-Risk = highest churn
    # the other two: lowest mean recharge is Budget, the remaining one is Steady
    premium_id = int(profile["mean_recharge"].idxmax())
    at_risk_id = int(profile["churn_rate"].idxmax())
    remaining = [sid for sid in profile.index if sid not in (premium_id, at_risk_id)]
    budget_id = int(profile.loc[remaining, "mean_recharge"].idxmin())
    names = {}
    for sid in profile.index:
        if sid == premium_id:
            names[sid] = "Premium"
        elif sid == at_risk_id:
            names[sid] = "At-Risk"
        elif sid == budget_id:
            names[sid] = "Budget"
        else:
            names[sid] = "Steady"
    print(f"\nnames: {names}")
    subs["segment_name"] = subs["segment_id"].map(names)

    out = subs[["subscriber_id", "segment_id", "segment_name"]]
    out.to_csv("outputs/segments.csv", index=False)
    print(f"saved: outputs/segments.csv, {len(out)} rows")

    # new subscriber: tenure 4, 15 hours, INR 520
    new = np.array([[4, 15, 520]], dtype=float)
    new_scaled = scaler.transform(new)
    dists = np.linalg.norm(km.cluster_centers_ - new_scaled, axis=1)
    print("\nnew subscriber (tenure 4, 15 hrs, INR 520):")
    for sid in range(k):
        print(f"segment {sid} ({names[sid]}): distance {dists[sid]:.2f}")
    hand_id = int(np.argmin(dists))
    pred_id = int(km.predict(new_scaled)[0])
    print(f"by hand: segment {hand_id} ({names[hand_id]})")
    print(f"by predict: segment {pred_id} ({names[pred_id]})")
    print(f"match: {hand_id == pred_id}")


if __name__ == "__main__":
    main()