# Model Card: DeliveryIQ Late-Risk Classifier v1

## Intended use
Warn QuickBite operations and customers **at checkout** when an order has a high risk of arriving more than 30 minutes late, so staff can add a rider, set a realistic ETA, or offer a voucher.
The score is decision *support* for a human, not an automatic decision.

## Problem framing and leakage check
- **Target `y`:** `is_late` (1 = delivered more than 30 minutes after checkout).
- **Safe features `X`** (all known at checkout): `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`, plus two derived from those columns: `estimated_total_mins = estimated_prep_mins + 2 * distance_km` (the 2 min/km pace is an assumption) and `distance_band` (short <=3 km, medium 3-6 km, long >6 km).
- **Rejected columns:**
  - `delivery_mins`: future leakage. `is_late` is exactly `delivery_mins > 30` in all 300 rows, so using it would be cheating (a test checks this).
  - `actual_prep_mins`: future leakage. It is only known after the kitchen finishes.
  - `order_id`: an identifier with no predictive meaning.
- The dataset has no names, phone numbers or CNICs. If a real feed had them, they would be dropped as well.

## Dataset
`data/delivery_orders.csv`: 300 **fictional** QuickBite orders, 37 late (12.3%). Distances run 1-8 km, 1-6 items, 7-15 min estimated prep.
Stratified split **60 / 20 / 20** (180 train / 60 validation / 60 sealed test), `random_state=42`, done **before** any imputer, encoder or scaler is fitted. Late orders: 23 train / 7 validation / 7 test.

## Model and pipeline
One scikit-learn `Pipeline`: `ColumnTransformer` (median `SimpleImputer` + `StandardScaler` on numbers; most-frequent `SimpleImputer` + `OneHotEncoder` on `distance_band`) followed by the classifier.
Each family was tuned with `GridSearchCV` (4-fold, scored by PR-AUC) on the **training rows only**. Saved with `joblib.dump()` and reloaded with `joblib.load()` in `predict.py`. Built with scikit-learn 1.10.0.

## Validation metrics (same 60 validation rows for every model)
Precision, recall and F1 here use the default 0.5 cutoff, so all models are compared the same way.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| DummyClassifier (always "on time") | 0.00 | 0.00 | 0.00 | 0.12 |
| **LogisticRegression (class_weight=None)** | 0.67 | 0.57 | 0.62 | **0.76** |
| DecisionTree (max_depth=3) | 0.50 | 0.71 | 0.59 | 0.41 |
| RandomForest (max_depth=3, 100 trees) | 0.75 | 0.43 | 0.55 | 0.70 |

**Why LogisticRegression:** best PR-AUC, which does not depend on a cutoff, and it is simple to explain.
Its strongest signals are peak hour, rain and long estimated total time. Item count barely matters.
The gap between models is small because there are only 7 late orders in validation.

## Chosen cutoff and reason: 0.40
I picked the cutoff on validation by maximizing **F2**, which counts recall twice as much as precision. The reason is the cost trade-off:
- **False positive (FP):** an unnecessary warning or voucher. A small, bounded cost.
- **False negative (FN):** a missed late order, so cold food and an unhappy customer who was never warned. Costlier. (No real PKR costs were given, so this ordering is an assumption.)

0.35 and 0.40 tie on F2 (0.83). I took 0.40 because it has the same recall with fewer false alarms.

| Set | Cutoff | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| Validation | 0.40 | 51 | 2 | 1 | 6 | 0.75 | 0.86 | 0.80 |
| **Sealed test (scored once)** | 0.40 | 51 | 2 | 2 | 5 | **0.71** | **0.71** | **0.71** |

The validation score is optimistic because the cutoff was tuned on those same rows. **0.71 F1 on the test set is the honest figure.** With only 7 late orders in each split, one order moves recall by 14 percentage points, so treat these numbers as rough.
Raising the cutoff to 0.50 would drop validation recall from 0.86 to 0.57.

## Error analysis (validation, cutoff 0.40)
- **False alarm (order 223):** 6.8 km, 5 items, 13 min est. prep, dry, peak hour. Score 0.70, but it arrived in **28 min**, only 2 minutes inside the limit. Long peak-hour orders are usually late in the training data, so the warning was reasonable but wrong this time. A voucher would have been wasted.
- **Missed late order (order 240):** 3.4 km, 5 items, 13 min est. prep, dry, off-peak. Score **0.008**. The kitchen took 15 min instead of the estimated 13, and delivery took 31 min, **1 minute over the limit**. Nothing at checkout hinted at this, because the delay came from the kitchen *after* checkout. A checkout-time signal such as the kitchen's current queue length might help, but this dataset does not have one.

## Subgroup checks and limitations
Held-out rows only (validation + test, 120 orders, 14 late), cutoff 0.40:

| Group | Orders | Late | Caught | Recall | Warning rate |
|---|---|---|---|---|---|
| Rainy | 22 | 3 | 3 | 1.00 | 14% |
| Dry | 98 | 11 | 8 | 0.73 | 12% |
| Peak hour | 40 | 10 | 9 | 0.90 | 32% |
| Off-peak | 80 | 4 | 2 | 0.50 | 2% |
| Long (>6 km) | 38 | 12 | 10 | 0.83 | 37% |
| Medium (3-6 km) | 48 | 2 | 1 | 0.50 | 2% |

- The model is mainly a "long distance + peak hour" detector. It **misses most off-peak and medium-distance late orders** (2 of 4, and 1 of 2), though the groups are tiny.
- **Fairness:** the dataset has no area, customer or rider fields, so I could not check fairness across neighborhoods or people. Distance is a strong signal, so far-away areas will get more warnings. If those warnings were used to refuse orders or raise prices, those areas would be treated worse. This needs a per-area check on real data first.
- Only 300 fictional orders, 37 of them late. Real orders will differ.
- The model has only seen 1-8 km, 1-6 items and 7-15 min prep. Outside that it extrapolates, so the app shows a warning for such inputs.

## Drift and monitoring
Monsoon weather, a new delivery area, a rider shortage, or changed kitchen times would all shift the patterns.
Track weekly: the share of orders warned, the real late rate, and recall on late orders. Retrain on fresh data if recall falls clearly below about 0.7 or the late rate moves a lot.

## When NOT to use this model
- **Do not use ML for deterministic rules.** The delivery charge is `distance_km * PKR 50`. That is plain arithmetic, so a model could only make it less accurate.
- Do not use the score to automatically refuse orders, fine riders, or change prices.
- Do not trust it for orders far outside the training ranges (for example 20 km), or for areas it has no data on.
