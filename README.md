# Tata Play Subscriber Retention & Support Copilot

## Overview

This project predicts which Tata Play subscribers will churn in April 2026, groups subscribers into segments, estimates the revenue at risk, and builds a support copilot that classifies tickets, extracts ticket fields, answers policy questions from retrieved policy text, and writes a retention brief for the subscribers most at risk.

The data is synthetic and in INR. The observation window ends on 2026-03-31 and the churn label is April 2026. All LLM calls go through the offline mock in mock_llm.py, so there is no paid service, no key and no network call to a real model. The live mode in llm_client.py is off by default and was never used here.

The selected churn model is a Random Forest (max_depth 8, max_features 5, n_estimators 100), chosen because it had the lowest validation cost. On the test set it scores precision 0.525, recall 0.718, F1 0.607 and cost INR 54,900, which passes all three test bars (cost at most INR 74,160, recall at least 0.55, F1 at least 0.50).

## Reproduce

Run these commands in order, in a clean folder, with Python 3.12. On Windows, use `.\venv\Scripts\Activate.ps1` instead of step 3.

1. `git clone https://github.com/karrichaitanyasai271-dev/tata-play-subscriber-retention-copilot`
2. `cd tata-play-subscriber-retention-copilot`
3. `python -m venv venv`
4. `source venv/bin/activate`
5. `pip install -r requirements.txt`
6. `python generate_data.py`
7. `python part_a_audit.py`
8. `python part_a_clean.py`
9. `python part_a_db.py`
10. `python features.py`
11. `python part_b_split.py`
12. `python part_b_train.py`
13. `python part_b_eval.py`
14. `python part_c_segments.py`
15. `python part_c_spend.py`
16. `python part_d_llm_demo.py`
17. `python part_d_classify.py`
18. `python part_d_extract.py`
19. `python part_d_rag.py`
20. `python copilot.py`

Step 6 prints `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. No step uses the test set for fitting, imputing, scaling, encoding or choosing a threshold. The test set is used once only, in step 13.

## Part A

Audit of the raw tables: subscribers has 2,415 rows and 17 columns, with 15 exact duplicate rows and 2,400 distinct subscriber IDs. Missing values are age 99 (4.10 percent), payment_mode 116 (4.80 percent) and next_cycle_recharge_inr 516 (21.37 percent). Age is outside 10 to 100 for 6 subscribers. City has 22 raw spellings and auto_renew has 6 raw spellings. Recharges has 13,055 rows and 6 columns, with 60 exact duplicate rows and 12,995 distinct recharge IDs. Amount is not a plain number in 366 rows, status has 6 spellings (FAILED, SUCCESS, Success, failed, pending, success) and 10 rows belong to a subscriber who does not exist in subscribers.csv. No missing value was filled in Part A.

Clean subscribers has 2,400 rows. City was mapped to 7 names: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156. Auto-renew is No 1,355 and Yes 1,045. Missing age is 104 and missing payment_mode is 114, both left as missing. Churned subscribers are 514, which is 21.42 percent.

Clean recharges has 12,985 rows after removing 10 rows for unknown subscribers. Status is success 11,442, failed 1,422 and pending 121. Amounts were rebuilt from the subscriber's monthly_recharge_inr in 364 rows. Total successful recharge amount is INR 6,457,573.

The clean tables are saved in data/clean/subscribers.csv, data/clean/recharges.csv and data/clean/plans.csv, and in data/tataplay.db. The four SQL queries are in sql/queries.sql.

Q1, revenue by plan from successful recharges only: Premium INR 1,471,199, average 860.35, 339 distinct subscribers; Standard INR 1,323,622, average 492.60, 559 subscribers; Standard HD INR 1,283,471, average 645.61, 407 subscribers; Premium Plus INR 1,262,398, average 1,075.30, 228 subscribers; Basic INR 782,554, average 326.61, 493 subscribers; Basic Lite INR 334,329, average 224.83, 298 subscribers. A pandas groupby gives the same Premium total and average, INR 1,471,199 and 860.35.

Q2, subscribers who never successfully recharged, found with a LEFT JOIN and the key IS NULL: 76 subscribers, of whom 68 have tenure 0. An INNER JOIN hides these 76, because it only keeps subscribers who have at least one matching successful recharge.

Q3, RANK, DENSE_RANK and ROW_NUMBER per city on total successful recharge amount, with ROW_NUMBER ties broken by subscriber_id: rank-1 counts are Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6 and Pune 4. Kolkata's first four rows are TP00074 with 6,876 and ranks 1, 1, 1; TP00917 with 6,876 and ranks 1, 1, 2; TP00143 with 6,582 and ranks 3, 2, 3; TP01355 with 6,582 and ranks 3, 2, 4. RANK gives the same rank to tied totals and skips the next rank, DENSE_RANK gives the same rank without skipping, and ROW_NUMBER gives every row a different number.

Q4, running total for TP00010 from successful recharges only: 5 rows, 2025-10-15 INR 498 running total 498, 2025-12-15 INR 498 running total 996, 2026-01-15 INR 498 running total 1,494, 2026-02-15 INR 498 running total 1,992, 2026-03-13 INR 498 running total 2,490.

## Part B

Features added as of 2026-03-31 are n_success_6m, n_failed_6m and recency_days. Recency is missing for 76 subscribers, the same 76 who never successfully recharged. The model uses 12 numeric features (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical features (city, plan_id, payment_mode, auto_renew).

The split is 20 percent test, stratified, random_state 42, then the rest split 0.25, stratified, random_state 42: train 1,440 rows with 308 churners, validation 480 rows with 103 churners, test 480 rows with 103 churners.

Leakage columns are closure_request_logged and next_cycle_recharge_inr. They are never used as features after the leakage check. With leakage, a Random Forest on validation scores accuracy 0.988 and F1 0.971. Without leakage it scores accuracy 0.823 and F1 0.514. The two leakage columns leak the April outcome, so the high score with them is not real.

One ColumnTransformer is fit on train only: numeric features use a median imputer and a scaler, categorical features use a most-frequent imputer and one-hot encoding. It gives 31 output columns. The median age from the train imputer is 38.0. The scaler mean tenure from train is 22.65, while the full-data mean tenure is 22.46, which shows the transformer was fit on train only.

Baselines on validation: majority accuracy 0.785 and F1 0. Logistic Regression accuracy 0.833, precision 0.646, recall 0.495 and F1 0.560. An unrestricted Decision Tree has train accuracy 1.000 and validation F1 0.459. A default Random Forest has train accuracy 1.000 and validation F1 0.514.

Depth sweep for the tree, depths 1 to 10, train accuracy and validation F1: depth 1, 0.815 and 0.434; depth 2, 0.832 and 0.413; depth 3, 0.839 and 0.408; depth 4, 0.844 and 0.422; depth 5, 0.863 and 0.529; depth 6, 0.883 and 0.545; depth 7, 0.908 and 0.488; depth 8, 0.924 and 0.489; depth 9, 0.944 and 0.468; depth 10, 0.957 and 0.440. The best depth is 6, with validation F1 0.545.

Tuning uses StratifiedKFold with 5 folds, scoring F1, on train only. Logistic Regression over C 0.01, 0.1, 1, 10, 100 gives best C 100, CV F1 0.507 with standard deviation 0.035. Random Forest over 45 combinations (max_depth 4, 6, 8; max_features 3, 4, 5; n_estimators 50, 100, 150, 200, 300), 225 fits, gives best max_depth 8, max_features 5, n_estimators 100, CV F1 0.439 with standard deviation 0.061.

Thresholds were searched on validation only, from 0.10 to 0.90 in steps of 0.05, with cost equal to 1,200 times false negatives plus 300 times false positives. The Random Forest is cheapest at threshold 0.30 with validation cost INR 53,100. Logistic Regression is cheapest at threshold 0.20 with validation cost INR 56,400.

Tested once, the Random Forest gives TN 310, FP 67, FN 29, TP 74, precision 0.525, recall 0.718, F1 0.607 and cost INR 54,900. Logistic Regression gives TN 275, FP 102, FN 17, TP 86, precision 0.457, recall 0.835, F1 0.591 and cost INR 51,000. No action costs INR 123,600 and offering everybody costs INR 113,100.

The Random Forest was selected because its validation cost (INR 53,100) is lower than Logistic Regression's (INR 56,400). The forest is cheaper where it matters for this business, because a missed churner costs INR 1,200 while a needless offer costs only INR 300, and the forest's threshold of 0.30 keeps false negatives low without letting false positives grow too far. Its test cost, recall and F1 also pass all three bars. The model is saved in outputs/churn_model.joblib, the reload check gives identical probabilities, and outputs/test_scores.csv has 480 rows with subscriber_id, churn_probability and churned. No test row was used for imputing, scaling, encoding or choosing the threshold.

Top forest features are support_calls_90d 0.196, recency_days 0.091, tenure_months 0.082, n_success_6m 0.079 and hd_hours_per_week 0.067. Logistic Regression coefficients are support_calls_90d plus 1.07, tenure_months minus 0.51 and n_failed_6m plus 0.21, so more support calls and more failed recharges raise churn risk, while longer tenure lowers it.

## Part C

KMeans uses tenure_months, hours_watched_per_week and monthly_recharge_inr, with a StandardScaler, n_init 10 and random_state 42. Inertia and silhouette for K 2 to 8 are: K 2, 3,728.2 and 0.420; K 3, 2,813.0 and 0.346; K 4, 2,193.9 and 0.340; K 5, 1,781.1 and 0.343; K 6, 1,502.5 and 0.344; K 7, 1,292.8 and 0.364; K 8, 1,191.4 and 0.336. K 4 was chosen, because the inertia keeps falling but the gain flattens after 4 and the four segments are easy to describe.

Segment profile for K 4: segment 0, Budget, size 593, mean tenure 23.58, mean hours 7.08, mean recharge INR 301.33, churn rate 0.22; segment 1, Steady, size 543, mean tenure 34.16, mean hours 22.24, mean recharge INR 559.73, churn rate 0.13; segment 2, Premium, size 480, mean tenure 34.20, mean hours 33.64, mean recharge INR 942.32, churn rate 0.11; segment 3, At-Risk, size 784, mean tenure 6.32, mean hours 14.85, mean recharge INR 513.51, churn rate 0.33. Premium is the segment with the highest mean monthly recharge and At-Risk is the segment with the highest churn rate. The segments are saved in outputs/segments.csv with 2,400 rows.

A new subscriber with tenure 4, 15 hours a week and INR 520 was assigned by hand: after scaling, the distances to the centroids are Budget 1.71, Steady 2.09, Premium 3.12 and At-Risk 0.15. By hand and by predict, the subscriber goes to segment 3, At-Risk, and the two agree.

Collinearity pairs with absolute correlation above 0.9 are hours_watched_per_week with hd_hours_per_week 0.979, hours with sports_hours_per_week 0.947, hours with channels_watched 0.938, hd_hours with sports_hours 0.927 and hd_hours with channels_watched 0.921.

The spend model predicts next_cycle_recharge_inr for churned equals 0 only, using 7 features: tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, add_on_count and monthly_recharge_inr. The split is test_size 0.2, random_state 42: train 1,508 and test 378. Linear Regression test R2 0.993, MAE 20.2 and RMSE 24.7. Ridge, best alpha 0.1 from GridSearchCV over 0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100 with 5-fold CV scoring R2, test R2 0.993, MAE 20.2 and RMSE 24.7. Lasso, best alpha 0.1 from the same grid, test R2 0.993, MAE 20.1 and RMSE 24.6. Lasso sets tenure_months and hours_watched_per_week to exactly 0.00, and channels_watched to 0.01, near zero. The Ridge CV scores are almost tied for the small alphas, so 0.1 is the best found here, not a copied value.

Stability over 5 subsamples of 80 percent, random_state 0 to 4, for the hours coefficient as fitted on scaled data: Linear Regression gives minus 4.12, minus 0.43, minus 3.06, 0.20 and minus 4.58, population standard deviation 1.94. Ridge with alpha 30 gives 11.76, 13.52, 13.04, 13.82 and 11.70, population standard deviation 0.88. Ridge is more stable than Linear Regression when the features are collinear.

Revenue at risk is churn_probability times predicted next recharge, using the best Ridge model. The top 15 subscribers are saved in outputs/retention_priority.csv. 12 of the 15 churned, and the total revenue at risk in the top 15 is INR 8,741.21. This list uses known test outcomes, because churn_probability comes from test_scores.csv and the churned column is the true April label, so it is a check of how much revenue was at risk, not a list that could have been made before April.

## Part D

llm_client.py has call_llm(messages, temperature 0.0, max_tokens 300) for model openai/gpt-4o-mini. It sends the Authorization Bearer header and Content-Type, returns the text only on a 200, retries a 429 only, at most 3 times, waiting 0.05 times 2 to the power n seconds, raises at once for 400, 401 and 404, and notes when finish_reason is length. The key comes from the environment only and is never in the code. LLM_MODE is live only when the environment sets it to live; by default the mock is used.

Demos in part_d_llm_demo.py, with reset before each run: no header gives 401, wrong URL gives 404, max_tokens 3 gives finish_reason length and text 'I do', with history the model answers 'Your name is Asha.' and alone it answers 'I do not know your name.', and 30 calls give exactly 3 rate-limited calls and 33 total post calls with retries.

Ticket classification uses a LangChain ChatPromptTemplate piped through a function and StrOutputParser. The function turns the prompt into messages with to_messages, using each message's type and content. 146 readable tickets were used, after dropping the 4 tickets whose text is '...'. The weak prompt gives 0 valid and 0 correct out of 146. The strong zero-shot prompt gives 146 valid and 123 correct out of 146, which is 84.25 percent. The few-shot prompt, strong plus 13 examples in Ticket and Label format, gives 146 valid and 142 correct out of 146, which is 97.26 percent. Each run recovers 18 rate limits. The 4 few-shot errors each mention two intents. Results are saved in outputs/ticket_classification.csv with 146 rows.

Ticket extraction uses a Pydantic TicketRecord with subscriber_id optional string, category one of billing, signal, plan_change, cancellation or other, urgency an integer from 1 to 5, and wants_refund a boolean. Hand demos: '3' becomes urgency 3 as an integer, urgency 9 fails with error type less_than_equal on field urgency, and category 'refund' fails with error type literal_error on field category. The chain uses PydanticOutputParser, the system message starts with TICKET EXTRACTOR and the human message is exactly the ticket text only. All 150 tickets were run in file order after reset, with up to 2 retries that append the bad reply and a user message starting with VALIDATION ERROR. Results: 118 valid first time, 28 valid after one retry and 4 manual_review, never a crash. 23 rate limits were recovered. Among the 146 valid records, 31 have wants_refund true and 75 have a null subscriber_id. Results are saved in outputs/ticket_extractions.jsonl with 150 lines.

RAG uses chunk_text with size 400 and overlap 60, starting at 0, 340, 680 and so on, with a start used only while start plus overlap is less than the text length. That gives 13 chunks: cancellation 2, plan change 3, recharge and refund 3, retention 3 and technical 2. The collection is in-memory ChromaDB with cosine space set explicitly, similarity is 1 minus distance, and the embedding is Chroma's built-in ONNXMiniLM_L6_V2, the same model as all-MiniLM-L6-v2. Retrieve returns the top 3 chunks.

Evaluation on the 16 questions in data/raw/policy_eval.csv: 12 out of 12 answerable questions have the correct file in the top 3 and in the top 1. Answerable top-1 similarity ranges from 0.334 to 0.637, mean 0.514. Unanswerable top-1 similarities are 0.069, minus 0.047, 0.295 and 0.304. The keyword baseline, using question words minus the STOP words in mock_llm, gets 9 out of 12 correct. The threshold is 0.32 and the margin is 0.030, which is the minimum answerable similarity 0.334 minus the maximum unanswerable similarity 0.304.

The answer function returns exactly 'I don't have enough information to answer that.' below the threshold, without calling the model. Above the threshold it calls the model with a system message starting with POLICY ASSISTANT telling it to use only the context, and a user message in the format CONTEXT with each retrieved chunk under its file name, then QUESTION with the question. Grounded answers contain the expected fact in 12 out of 12 answerable questions, and the fallback is used in 4 out of 4 unanswerable questions. Without grounding, all 12 answerable questions get the same confident invented answer, 'As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.' With chunks of 200 and overlap 30 there are 25 chunks, the fact is in the top 3 in 12 out of 12 in this run, and grounded answers contain the fact in 8 out of 12. Results are saved in outputs/rag_eval.csv with 16 rows.

Retention briefs use copilot.py build_brief(subscriber_id) for the 15 subscribers in retention_priority.csv. Tenure and failed recharges are read by SQL from data/tataplay.db, the full features are rebuilt with the same features.py function used in Part B, the saved model re-scores each subscriber and the probability matches the file probability to 4 decimals, the risk band is High at 0.40 or above, Medium at 0.20 or above, otherwise Low, and the segment comes from segments.csv. The top 3 policy chunks are retrieved with the query 'retention offer for a High risk subscriber with X months tenure and Y failed recharges', with the risk band, tenure and failed count filled in. The system message starts with RETENTION BRIEF and the user message is in the FACTS format with subscriber_id, risk_band, tenure_months as an integer, failed_recharges_6m as an integer and segment, followed by POLICY CONTEXT with each chunk under its file name. Each brief is validated as a RetentionBrief with subscriber_id, risk_band, recommended_action and policy_source, and the checks confirm the ID and band match and the policy source is a real policy file.

The offer rule is: High with 3 or more failed recharges gets an auto-renew setup call and a 7-day grace extension; else High with tenure 12 or more gets a 15 percent loyalty discount on the next 3 recharges; else High gets a free add-on pack for 2 months; Medium or Low gets no retention offer. Results: 15 valid briefs, 14 High and 1 Medium, 4 setup calls, 4 discounts, 6 add-on packs and 1 no offer, all with policy source retention_offers_policy.txt. TP01015 has churn probability 0.40, right on the High boundary, so it is High here; in a run where it falls just below 0.40 it would be Medium and get no offer. Results are saved in outputs/retention_briefs.jsonl with 15 lines.

## Limitations and Next Steps

1. The data is synthetic, generated by generate_data.py with fixed rules, so the churn patterns, prices and ticket texts do not come from real Tata Play subscribers and may not transfer to real customers.
2. The project covers one time window only, recharges from October 2025 to March 2026 and churn in April 2026, so it cannot show whether the model stays good in other months or after a price or plan change.
3. All LLM calls use the deterministic mock in mock_llm.py, not a real model, so classification, extraction, answers and briefs follow the mock's keyword rules and will not behave the same with a real model, new wording or a ticket the rules do not cover.
4. The retention priority list uses known test outcomes, because it is built from test_scores.csv, so it measures revenue that was at risk in hindsight and cannot be used as a live list without re-scoring new subscribers first.
5. The retrieval margin is thin, about 0.03, with the lowest answerable top-1 similarity at 0.334 and the highest unanswerable at 0.304, so a small change in wording, chunking or embedding could move a question across the 0.32 threshold.
6. The churn model is a single Random Forest on one split, with no calibration, no fairness check across cities or plans, and no monitoring for drift, so its probabilities should be checked again before they are used to contact customers.

Next steps are to test the model on a later month of real or newly generated data, to replace the mock with a real model behind the same llm_client.py interface and re-run the Part D evaluation, to widen the retrieval margin by adding more policy text or a better chunking rule, and to build the retention briefs into a live queue that re-scores subscribers daily instead of from the test set.