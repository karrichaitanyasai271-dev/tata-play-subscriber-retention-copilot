"""Build a retention brief for each subscriber in retention_priority.csv."""
import json
import os
import sqlite3
import joblib
import pandas as pd
import mock_llm
from pydantic import BaseModel
from typing import Literal

from features import add_features
from llm_client import call_llm
from part_d_rag import build_collection, retrieve

os.makedirs("outputs", exist_ok=True)
_COLLECTION = None


class RetentionBrief(BaseModel):
    """One validated retention brief."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_collection():
    """Build the policy collection once and reuse it."""
    global _COLLECTION
    if _COLLECTION is None:
        _COLLECTION = build_collection(size=400, overlap=60)
    return _COLLECTION


def build_brief(subscriber_id):
    """Build and validate the retention brief for one subscriber."""
    # tenure and failed recharges from the Part A database
    conn = sqlite3.connect("data/tataplay.db")
    row = conn.execute(
        "SELECT tenure_months FROM subscribers WHERE subscriber_id = ?",
        (subscriber_id,),
    ).fetchone()
    tenure = int(row[0])
    n_failed = int(conn.execute(
        "SELECT COUNT(*) FROM recharges WHERE subscriber_id = ? "
        "AND status = 'failed' AND recharge_date >= '2025-10-01'",
        (subscriber_id,),
    ).fetchone()[0])
    conn.close()

    # rebuild the full features and re-score with the saved model
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    data = add_features(subs, rech)
    data = data.replace({None: pd.NA})
    model = joblib.load("outputs/churn_model.joblib")
    priority = pd.read_csv("outputs/retention_priority.csv")
    file_prob = float(priority.loc[priority["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0])
    from part_b_split import CATEGORICAL, NUMERIC
    X = data[data["subscriber_id"] == subscriber_id][NUMERIC + CATEGORICAL]
    prob = float(model.predict_proba(X)[0][1])
    assert round(prob, 4) == round(file_prob, 4), f"probability mismatch for {subscriber_id}"

    if prob >= 0.40:
        risk_band = "High"
    elif prob >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"
    segments = pd.read_csv("outputs/segments.csv")
    segment = str(segments.loc[segments["subscriber_id"] == subscriber_id, "segment_name"].iloc[0])

    # retrieve the top 3 policy chunks for this subscriber
    collection = get_collection()
    query = f"retention offer for a {risk_band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    top = retrieve(collection, query, k=3)
    context = "\n".join(f"[{f}]\n{t}" for f, t, _ in top)

    messages = [
        {"role": "system", "content": "RETENTION BRIEF\nWrite a retention brief as JSON with subscriber_id, risk_band, recommended_action and policy_source, using only the policy context."},
        {"role": "user", "content": (
            f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {risk_band}\n"
            f"tenure_months: {tenure}\nfailed_recharges_6m: {n_failed}\nsegment: {segment}\n\n"
            f"POLICY CONTEXT:\n{context}"
        )},
    ]
    reply = call_llm(messages)
    brief = RetentionBrief(**json.loads(reply))
    assert brief.subscriber_id == subscriber_id, "subscriber_id mismatch"
    assert brief.risk_band == risk_band, "risk_band mismatch"
    assert brief.policy_source in [
        "cancellation_policy.txt", "plan_change_policy.txt",
        "recharge_and_refund_policy.txt", "retention_offers_policy.txt",
        "technical_support_policy.txt",
    ], f"unknown policy source {brief.policy_source}"
    return brief


def main():
    mock_llm.reset()
    priority = pd.read_csv("outputs/retention_priority.csv")
    briefs = []
    for sid in priority["subscriber_id"]:
        brief = build_brief(sid)
        briefs.append(brief)
        print(f"{sid}: {brief.risk_band}, {brief.recommended_action} [{brief.policy_source}]")
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for b in briefs:
            f.write(json.dumps(b.model_dump()) + "\n")
    print(f"\nsaved: outputs/retention_briefs.jsonl, {len(briefs)} briefs")
    bands = pd.Series([b.risk_band for b in briefs]).value_counts()
    print(f"risk bands: {bands.to_dict()}")
    print(f"policy sources: {pd.Series([b.policy_source for b in briefs]).value_counts().to_dict()}")


if __name__ == "__main__":
    main()