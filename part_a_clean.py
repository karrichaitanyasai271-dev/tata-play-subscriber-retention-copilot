"""Clean the raw tables and save the clean tables."""
import os
import pandas as pd

os.makedirs("data/clean", exist_ok=True)

# --- subscribers ---
subs = pd.read_csv("data/raw/subscribers.csv")
subs = subs.drop_duplicates()
print(f"subscribers after removing duplicates: {len(subs)}")

# city: trim spaces, ignore case, map old names to the 7 clean names
city_map = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
}
subs["city"] = subs["city"].astype(str).str.strip()
subs["city"] = subs["city"].str.lower().map(
    lambda c: city_map.get(c, c.title())
)

# auto_renew: map every spelling to Yes / No
auto_map = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)

# age outside 10-100 becomes missing; do not fill any missing value
subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = pd.NA

print("city counts:")
print(subs["city"].value_counts().to_string())
print("auto_renew counts:")
print(subs["auto_renew"].value_counts().to_string())
print(f"missing age: {int(subs['age'].isna().sum())}")
print(f"missing payment_mode: {int(subs['payment_mode'].isna().sum())}")
print(f"churned: {int(subs['churned'].sum())} ({100 * subs['churned'].mean():.2f}%)")

# --- recharges ---
rech = pd.read_csv("data/raw/recharges.csv")
rech = rech.drop_duplicates()
print(f"\nrecharges after removing duplicates: {len(rech)}")
known_ids = set(subs["subscriber_id"])
before = len(rech)
rech = rech[rech["subscriber_id"].isin(known_ids)]
print(f"recharges after removing unknown subscribers: {len(rech)} (removed {before - len(rech)})")

rech["status"] = rech["status"].astype(str).str.strip().str.lower()

# amount: try to convert to a number; where it fails, rebuild it from
# that subscriber's monthly_recharge_inr
monthly = subs.set_index("subscriber_id")["monthly_recharge_inr"]
amount_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
n_rebuilt = int(amount_num.isna().sum())
rech["amount_inr"] = amount_num
mask = rech["amount_inr"].isna()
rech.loc[mask, "amount_inr"] = rech.loc[mask, "subscriber_id"].map(monthly)
print(f"amounts rebuilt: {n_rebuilt}")

rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

print("status counts:")
print(rech["status"].value_counts().to_string())
total_success = rech.loc[rech["status"] == "success", "amount_inr"].sum()
print(f"total successful recharge amount: INR {int(total_success)}")

# --- save clean tables ---
plans = pd.read_csv("data/raw/plans.csv")
subs.to_csv("data/clean/subscribers.csv", index=False)
rech.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)
print("\nsaved: data/clean/subscribers.csv, data/clean/recharges.csv, data/clean/plans.csv")
print(f"clean subscribers rows: {len(subs)}, clean recharges rows: {len(rech)}")