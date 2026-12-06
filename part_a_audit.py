"""Audit the raw tables."""
import pandas as pd


def audit(df, name):
    print(f"\n=== {name} ===")
    print(f"shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("data types:")
    print(df.dtypes.to_string())
    print("\nmissing values (count and %):")
    missing = df.isna().sum()
    for col in df.columns:
        count = int(missing[col])
        pct = 100.0 * count / len(df) if len(df) else 0.0
        print(f"  {col}: {count} ({pct:.2f}%)")
    print(f"exact duplicate rows: {int(df.duplicated().sum())}")
    return df


def main():
    subs = pd.read_csv("data/raw/subscribers.csv")
    rech = pd.read_csv("data/raw/recharges.csv")

    audit(subs, "subscribers.csv")
    print(f"\ndistinct subscriber_id: {subs['subscriber_id'].nunique()}")
    print(f"blank age: {int(subs['age'].isna().sum())}")
    # age values outside 10-100, counting only the ones that are present
    age_num = pd.to_numeric(subs["age"], errors="coerce")
    print(f"age outside 10-100: {int(((age_num < 10) | (age_num > 100)).sum())}")
    print(f"blank payment_mode: {int(subs['payment_mode'].isna().sum())}")
    print(f"distinct raw city spellings: {subs['city'].nunique()}")
    print(f"distinct raw auto_renew spellings: {subs['auto_renew'].nunique()}")
    print(f"blank next_cycle_recharge_inr: {int(subs['next_cycle_recharge_inr'].isna().sum())}")

    audit(rech, "recharges.csv")
    print(f"\ndistinct recharge_id: {rech['recharge_id'].nunique()}")
    # amounts that are not plain numbers
    amount_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    print(f"amount_inr not plain numbers: {int(amount_num.isna().sum())}")
    print(f"distinct raw status spellings: {rech['status'].nunique()}")
    print(f"status spellings: {sorted(rech['status'].astype(str).unique())}")
    known_ids = set(subs["subscriber_id"].unique())
    print(f"rows whose subscriber_id does not exist in subscribers.csv: {int((~rech['subscriber_id'].isin(known_ids)).sum())}")


if __name__ == "__main__":
    main()