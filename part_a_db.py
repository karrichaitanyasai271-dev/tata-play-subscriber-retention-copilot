"""Store the clean tables in SQLite and run the four queries."""
import sqlite3
import pandas as pd

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

conn = sqlite3.connect("data/tataplay.db")
subs.to_sql("subscribers", conn, if_exists="replace", index=False)
rech.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)
print("saved: data/tataplay.db (subscribers, recharges, plans)")

sql_text = open("sql/queries.sql").read()
queries = [q.strip() for q in sql_text.split(";") if q.strip()]

# Q1
q1 = pd.read_sql_query(queries[0], conn)
print("\nQ1 revenue by plan:")
print(q1.to_string(index=False))
check = (
    rech[rech["status"] == "success"]
    .merge(subs, on="subscriber_id")
    .merge(plans, on="plan_id")
    .groupby("plan_name")["amount_inr"]
    .agg(["sum", "mean", "count"])
)
print("\npandas check, Premium row:")
print(check.loc["Premium"].to_string())

# Q2
q2 = pd.read_sql_query(queries[1], conn)
print(f"\nQ2 never recharged: {len(q2)} subscribers")
print(f"of those, tenure 0: {int((q2['tenure_months'] == 0).sum())}")

# Q3
q3 = pd.read_sql_query(queries[2], conn)
print("\nQ3 rank-1 counts per city:")
print(q3[q3["rank_no"] == 1].groupby("city").size().to_string())
print("\nQ3 Kolkata first four rows:")
print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))
print(f"ROW_NUMBER = 1 per city: {int((q3['row_no'] == 1).sum())} (one per city)")

# Q4
q4 = pd.read_sql_query(queries[3], conn)
print("\nQ4 running total for TP00010:")
print(q4.to_string(index=False))
print(f"rows: {len(q4)}, final running total: {int(q4['running_total'].iloc[-1])}")

conn.close()