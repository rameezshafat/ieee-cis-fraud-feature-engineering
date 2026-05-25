# Fraud Detection Pipeline — Code Walkthrough

> **Goal of this document:** Build a complete mental model of `fraud_detection_pipeline_v2.ipynb` — every cell explained as inputs → logic → outputs, with clear links between them.

---

## Big Picture First

The pipeline answers one question: **given a transaction record, what is the probability it is fraudulent?**

This is a binary classification problem on the [IEEE-CIS Kaggle dataset](https://www.kaggle.com/c/ieee-fraud-detection). The target variable `isFraud` is 1 for ~3.5 % of rows — meaning the data is heavily imbalanced.

The pipeline moves through eight stages:

```
RAW DATA
   │
   ▼
PREPROCESSING          ← clean, reduce, encode, D-column normalization
   │
   ▼
CHRONOLOGICAL SPLIT    ← train (65%) / val (15%) / test (20%)
   │
   ▼
FEATURE ENGINEERING    ← frequency, combo freq, deep aggregations,
                          C-col aggs, UID (card1+addr1+D1n), OOF encoding
   │
   ▼
HYPERPARAMETER TUNING  ← Optuna TPE × 3 models (100 trials each)
   │
   ▼
EVALUATION             ← per-model train/val/test AUC + overfitting metrics
   │
   ▼
ENSEMBLE               ← weighted blend, validated on test
   │
   ▼
UID POSTPROCESSING     ← replace per-transaction pred with per-UID mean pred
   │
   ▼
HYPOTHESIS TEST        ← bootstrap paired test: does FE significantly improve AUC?
```

The primary metric is **ROC-AUC** — it measures how well the model *ranks* fraud above legitimate transactions across all thresholds, regardless of class imbalance.

---

## Cell-by-Cell Breakdown

---

### Cell 1 — Imports

**Inputs:** Nothing (environment setup only).

**Logic:**
- Loads all required libraries: `pandas`/`numpy` for data, `XGBClassifier`/`LGBMClassifier`/`CatBoostClassifier` for models, `optuna` for hyperparameter search, `sklearn.metrics` for evaluation.
- Sets `SEED = 42` and calls `np.random.seed(SEED)` so every random operation in the notebook produces the same result on every run.
- Suppresses irrelevant warnings and sets display options.

**Key assumption:** All libraries are installed. `optuna` is new here — it was not in v1.

**Output:** A reproducible environment ready for the pipeline.

**Used later:** Every subsequent cell depends on these imports.

---

### Cell 2 — Config

**Inputs:** Filesystem (searches for a `data/` folder up to 3 parent directories).

**Logic:**
Sets up two groups of constants:

*Filesystem paths:*
- `DATA_DIR` → where the raw CSV files live.
- `ARTIFACT_DIR` → where trained models and outputs are saved.

*Column definitions:*
- `C_COLS`, `M_COLS` → groups of related columns in the dataset.
- `FREQ_ENCODE_COLS` → columns that will be frequency-encoded (`card1`, `card2`, `card3`, `addr1`, `P_emaildomain`, `R_emaildomain`).
- `AGG_KEYS` → columns used as group-by keys for aggregation features.
- `AGG_TARGET = "TransactionAmt"` → the column being aggregated.

*Tuning constants:*
- `V_MISSING_THR = 0.90` → drop any V-column with more than 90 % missing values.
- `OPTUNA_TRIALS = 100` → number of hyperparameter search iterations per model (doubled from v1's 50 for wider search coverage).
- `EARLY_STOP_RNDS = 100` → stop training a model if validation AUC hasn't improved for 100 rounds (allows deeper exploration before cutting off).
- `TRAIN_QUANTILE = 0.65`, `VAL_QUANTILE = 0.80` → where to cut the timeline for the 3-way split.

**Key assumption:** The `data/` directory exists and contains the 4 Kaggle CSVs.

**Output:** All global constants used throughout the notebook.

---

### Cell 3 — Utilities (4 functions)

**Inputs:** Nothing (function definitions only).

**Logic — function by function:**

**`reduce_mem_usage(df)`**
Loops over every column. If integer → shrinks to the smallest integer type that fits (e.g., int64 → int8). If float → shrinks to float16 or float32. This can cut memory by ~50 % on a 400-column dataframe.

**`normalize_identity_columns(df)`**
The test identity file uses `id-01` (hyphens); the train identity file uses `id_01` (underscores). This renames any `id-xx` columns to `id_xx` so both files are consistent before merging.

**`factorize_column_pair(train_col, test_col)`**
Tree models require numbers, not strings. This function:
1. Concatenates the train and test versions of a categorical column into one list.
2. Assigns integer codes to every unique string value (e.g., `"visa"` → 3, `"mastercard"` → 7).
3. Returns the train portion and test portion of codes separately.

**Why concatenate before factorizing?** If you factorize train alone, a category like `"discover"` might get code 5 in train but code 12 in test (or not appear at all). Concatenating first guarantees the same encoding in both sets.

**`eval_model(model, X_tr, y_tr, X_vl, y_vl, X_te, y_te, name)`**
The evaluation workhorse. Runs the model on all three partitions and returns:

| Metric | Formula | Healthy range |
|---|---|---|
| `train_auc` | AUC on training data | — (upper bound) |
| `val_auc` | AUC on validation data | — (biased by Optuna) |
| `test_auc` | AUC on held-out test | **primary unbiased metric** |
| `overfit_gap` | `train_auc − val_auc` | < 0.02 |
| `val_test_gap` | `|val_auc − test_auc|` | < 0.015 |

Also stores the raw probability predictions for val and test, which are needed later for the ensemble.

**Output:** Four reusable functions available to all subsequent cells.

---

### Cell 4 — Data Loading

**Inputs:** 4 CSV files from `DATA_DIR`.

| File | What it contains |
|---|---|
| `train_transaction.csv` | ~590k rows, core transaction features |
| `train_identity.csv` | ~144k rows, device/network identity for a subset of transactions |
| `test_transaction.csv` | ~507k rows, same structure as train (no labels) |
| `test_identity.csv` | ~141k rows, identity for test transactions |

**Logic:**
1. Load all 4 files.
2. Fix hyphen column names in identity files (`normalize_identity_columns`).
3. Left-join transaction ↔ identity on `TransactionID`. "Left join" means every transaction is kept, even if no identity record exists — those get NaN in identity columns.
4. Shrink memory with `reduce_mem_usage`.

**Key assumption:** Not every transaction has an identity record. The ~50 % that don't will have NaN for all identity columns. This is by design, not a data quality issue.

**Output:** `train_df` (~590k rows, ~430 columns) and `test_df` (~507k rows). These are the raw merged tables for everything downstream.

---

### Cell 5 — Preprocessing

**Inputs:** `train_df`, `test_df`.

**Logic — five steps:**

**Step 1: V-column pruning**
Columns `V1`–`V339` are proprietary engineered features from Vesta. Many have 95–99 % missing values. The code:
1. Computes what fraction of rows are NaN for each V column.
2. Drops any column where this fraction exceeds `V_MISSING_THR = 0.90`.

> **Why drop them?** Including near-empty columns gives tree models almost no signal to split on, but they still consume split budget and can capture noise in the ~5 % non-missing rows. Result: inflated training AUC, worse generalisation.

**Step 2: Categorical factorization**
Finds all columns with dtype `object` (text strings) and applies `factorize_column_pair` to each. After this, every column is numeric.

**Step 3: Time feature extraction**
`TransactionDT` is a raw integer — seconds elapsed since some reference point. The code converts it into interpretable features:

| New feature | Computation | What it captures |
|---|---|---|
| `amt_dollars` | `floor(TransactionAmt)` | Dollar component of amount |
| `amt_cents` | `(TransactionAmt - floor) × 100` | Cents component (fraud sometimes uses round amounts) |
| `day` | `TransactionDT / 86400` | Day number from reference |
| `hour_of_day` | `(TransactionDT % 86400) // 3600` | 0–23, captures late-night fraud patterns |
| `day_of_week` | `(TransactionDT // 86400) % 7` | 0–6, captures weekend patterns |
| `amt_log` | `log(1 + TransactionAmt)` | Log-scale amount (right-skewed distribution made symmetric) |

> **Bug fix from v1:** v1 used `float_day % 7`, producing values like `3.47`. The fix uses integer arithmetic: `(integer_day) % 7`, producing clean 0–6 integers.

**Step 4: D-column normalization**
D-columns (D1–D15) are time delta features — each records the number of days between the current transaction and some reference event (last login, last transaction, etc.). Their raw values drift with time: a transaction on day 400 has a D1 of ~400, but one on day 10 has D1 ~10, even if the underlying reference event happened at the same calendar date.

The fix: subtract the transaction's own day number from each D column.

```python
df["D1n"] = df["D1"] - (df["TransactionDT"] / 86400)
```

This normalizes D1n to the actual calendar date of the reference event, which is stable across time. `D1n` is also used to construct the UID (see Cell 8) for more precise client identification.

| New feature | Computation | What it captures |
|---|---|---|
| `D1n`–`D15n` | `D{i} − TransactionDT/86400` | Absolute calendar date of the referenced event |

**Step 5: No `fillna(-999)`**
This is an intentional omission. XGBoost, LightGBM, and CatBoost all have built-in NaN handling. When a split is evaluated at a node, each algorithm has a rule for which branch NaN values go down (learned from data). Using -999 as a sentinel value creates a misleading signal: it places "this value was missing" at the extreme negative end of the feature scale, far from where the real data lives, potentially causing the model to create spurious splits around -999.

**Output:** `train_df` and `test_df` with reduced columns, all-numeric types, and new time/amount features. Applied identically to both datasets to prevent distribution mismatch.

---

### Cell 6 — Three-Way Chronological Split

**Inputs:** `train_df` (with labels), the two quantile constants.

**Logic:**
1. Compute two timestamp thresholds:
   - `split_dt_1` = the 65th percentile of `TransactionDT` — end of the training window.
   - `split_dt_2` = the 80th percentile — end of the validation window.
2. Slice `train_df` into three non-overlapping, time-ordered partitions:
   - `train_part`: all rows ≤ `split_dt_1` (oldest 65 % of transactions)
   - `val_part`: rows between the two thresholds (next 15 %)
   - `test_part`: rows > `split_dt_2` (most recent 20 %)
3. Computes `scale_pos = count(legitimate) / count(fraud)` on the training partition only. This is passed to XGBoost as `scale_pos_weight` so the model internally up-weights fraud examples to compensate for the imbalance.

**Why chronological, not random?**
Fraud patterns evolve. If you randomly shuffle and split, a training example from day 180 can sit next to a validation example from day 5. The model learns from the "future" — which will never happen in production. A time-ordered split mirrors real deployment: the model is always predicting on data it has never seen, from a future it was not trained on.

**Why three partitions instead of two?**
In v1, validation was used for two things simultaneously:
- Optuna needed it to score each hyperparameter trial.
- Ensemble weight optimization needed it to find the best blend.

Both operations nudge the model toward performing well on the validation set specifically, inflating the reported validation AUC. The test partition is never shown to any optimization step — it gives one clean reading of whether the pipeline actually generalizes.

**Output:** `train_part`, `val_part`, `test_part` (three non-overlapping DataFrames). Also produces `scale_pos` and `DROP_COLS` used in the feature engineering cell.

---

### Cell 7 — Markdown: Feature Engineering Context

This cell explains the leakage bug in v1 before the code cell that fixes it.

**Core explanation:**
In v1, `uid_isFraud_mean` was computed as the average fraud rate for each `card1+addr1` combination across *all training rows*. When this was applied back to the training data, every row's own label contributed to the mean it received. A row with `isFraud=1` increased the mean for its own UID — so the model could trivially learn: "if `uid_isFraud_mean` is high, predict fraud." This is target leakage.

---

### Cell 8 — Feature Engineering (10 function groups + execution)

**Inputs:** `train_part`, `val_part`, `test_part`.

**Important rule:** ALL maps and encoding tables are fitted on `train_part` only, then applied to val and test. If you fit on all three, information from the future leaks into the past.

#### Step 0: Save raw feature matrices (before any FE)

Before touching the partitions, the code saves `X_train_raw`, `X_val_raw`, `X_test_raw` — the preprocessed-but-not-engineered feature matrices. These are used later in the hypothesis test (Cell 17) to measure whether feature engineering provides a statistically significant AUC improvement.

#### Step 1: UID construction

`uid = card1 + "_" + addr1 + "_" + D1n_rounded`

The UID is a proxy for "a specific card at a specific billing address at a specific reference date". Three components:
- `card1` — primary card identifier
- `addr1` — billing zip code
- `D1n` — D1 normalized (absolute reference date from preprocessing)

> **Why add D1n?** `card1 + addr1` alone can match different cardholders who share an address or card pool. D1n — the actual calendar date of the last transaction reference — disambiguates clients who happen to share the same card/address combination but are active at different times. This is the same precision used in the winning Kaggle solution.

#### Function group 1: Frequency encoding

**`fit_freq_maps(ref)`** — learns from training data:
- For each column in `FREQ_ENCODE_COLS` (card1, card2, card3, addr1, P_emaildomain, R_emaildomain), counts how many times each value appears.
- Also counts `uid` frequency.
- Returns a dictionary of `{feature_name: value_counts_series}`.

**`apply_freq_maps(df, maps)`** — applies to any partition:
- For each row, looks up how often that card/address/email appeared in training data.
- Stores this count as a new numeric feature (e.g., `card1_FE = 47` means card1's value was seen 47 times during training).

> **What this captures:** Rare values often correlate with fraud. A card that appeared only once in training might be a stolen card used for the first time. A card seen 2,000 times is probably a legitimate, frequently-used card.

#### Function group 1b: Combination frequency features

**`fit_combo_freq_maps(ref)`** — learns from training data:
- Creates cross-column concatenated keys: `card1×card5`, `card1×card6`, `addr1×addr2`, `P_emaildomain×ProductCD`.
- Counts how often each combined value appears in training.

**`apply_combo_freq_maps(df, maps)`** — applies to any partition:
- Maps each row's combined key to its training frequency.
- Produces features like `card1_x_card5_FE`.

> **Why cross-column combos?** Each column alone is a weak identity signal. `card1` identifies a card; `card5` identifies the card type/bank. Together `card1×card5` is a much more specific identity key, and its frequency (rare vs common) is a stronger fraud signal than either column alone.

#### Function group 2: Group aggregations

**`fit_agg_maps(ref)`** — learns from training data:
- Groups transactions by `card1`, `uid`, `addr1`.
- For each group, computes the **mean** and **std** of `TransactionAmt`.

**`apply_agg_maps(df, maps)`** — applies to any partition:
- Maps each row to its group's historical mean/std amount.
- Then adds a **deviation feature**: `current_amount − group_mean_amount`.

> **What this captures:** A $10,000 transaction from a card that typically spends $50 is suspicious. The deviation feature directly quantifies how unusual this transaction is for this user.

#### Function group 2b: Deep aggregations (cross-key combos + more stats)

**`fit_deep_agg_maps(ref)`** — learns from training data:
- Extends single-key aggregations with **cross-key combinations**: `card1×P_emaildomain`, `card1×ProductCD`, `uid×ProductCD`, `addr1×P_emaildomain`.
- Adds **median** and **count** stats to all groups (single-key and cross-key).

**`apply_deep_agg_maps(df, maps)`** — applies to any partition:
- Maps each row to cross-key group stats.
- Adds deviation features for cross-key groups.
- Drops the temporary string combo columns after use (they're lookup keys, not model features).

> **Why cross-key aggregations?** `card1` aggregations tell you the card's overall spending profile. `card1×P_emaildomain` tells you how this card typically spends *at this specific merchant domain* — a much tighter context. A card that normally spends $20 at grocery.com but is now making a $500 transaction there is flagged by the deviation feature even if the card's overall average is $100.

> **Why median and count?** Median is more robust than mean for skewed distributions (a few large transactions don't shift it). Count captures how frequently this group transacts — low count often means a new relationship, which is higher risk.

#### Function group 2c: C-column aggregations

**`fit_c_agg_maps(ref)`** — learns from training data:
- C-columns (C1–C14) are transaction count features — e.g., C1 = number of distinct billing addresses this card has used.
- Aggregates C1, C2, C6, C13, C14 by `uid` and `card1`: computes **mean** and **max** per group.

**`apply_c_agg_maps(df, maps)`** — applies to any partition:
- Maps each row to its group's C-column history.

> **What this captures:** A card where C1 (distinct addresses) has a mean of 1.2 per transaction is a normal card used at home. A card where C1_max suddenly spikes to 15 is being used across many addresses — a strong fraud signal. Aggregating C-columns per UID surfaces these behavioural anomalies.

#### Function group 3: UID-level statistics

**`fit_uid_maps(ref)`** — learns from training data:
- Computes per-UID: mean amount, std amount, and transaction count.
- **Critically does NOT include `isFraud` — that was the bug in v1.**

**`apply_uid_maps(df, maps)`** — applies to any partition:
- Maps each row to its UID's historical amount stats and transaction frequency.

#### Function group 4: OOF UID target encoding (the leakage fix)

**`add_uid_target_encoding(train_df, val_df, test_df)`**:

This is the most subtle part of the pipeline. Step by step:

1. Sorts `train_df` chronologically (oldest first).
2. For each UID, computes a **running cumulative fraud rate** — but using only rows *before* the current one:
   - `cumsum` = sum of all previous `isFraud` values for this UID (excluding current row).
   - `cumcnt` = count of all previous rows for this UID (0 for the very first occurrence).
   - `oof_te = cumsum / cumcnt` = fraud rate in this UID's history up to (but not including) this transaction.
3. First occurrence of a UID gets `NaN` (no history), which is filled with the global fraud rate (~3.5 %).
4. Re-aligns these out-of-fold values back to the original (unsorted) row order of `train_df`.
5. For val and test: uses the *full training set* UID mean fraud rate (no leakage — their labels were never seen during fitting).

**Concrete example:**
```
UID "card_A_addr1_142" appears 4 times in training, in time order:
  Row 1: isFraud=0  →  uid_fraud_te = global_mean (no prior history)
  Row 2: isFraud=1  →  uid_fraud_te = 0/1 = 0.00  (1 prior: 0 frauds)
  Row 3: isFraud=0  →  uid_fraud_te = 1/2 = 0.50  (2 priors: 1 fraud)
  Row 4: isFraud=1  →  uid_fraud_te = 1/3 = 0.33  (3 priors: 1 fraud)
```

Each row sees only its UID's *past*, not its own label or any future labels.

#### Execution

```python
freq_maps        = fit_freq_maps(train_part)
combo_freq_maps  = fit_combo_freq_maps(train_part)
agg_maps         = fit_agg_maps(train_part)
deep_agg_maps    = fit_deep_agg_maps(train_part)
c_agg_maps       = fit_c_agg_maps(train_part)
uid_maps         = fit_uid_maps(train_part)
```

Six fit calls on training data only. Then:

```python
train_fe = _engineer(train_part)   # applies all 6 map sets
val_fe   = _engineer(val_part)
test_fe  = _engineer(test_part)
train_fe, val_fe, test_fe = add_uid_target_encoding(train_fe, val_fe, test_fe)
```

The same lookups applied to all three partitions. OOF target encoding is last (requires labels).

```python
X_train = train_fe[feature_cols]   # no fillna — NaN stays NaN
y_train = train_fe[TARGET].astype(int)
```

The `uid` column is excluded from `feature_cols` — it's a string lookup key, not a model feature. It is retained in `train_fe`/`val_fe`/`test_fe` for use in UID postprocessing and hypothesis testing.

**Output:**
- `X_train`, `y_train` — ~380k rows, **~430+ features** (training data with all engineered features)
- `X_val`, `y_val` — ~87k rows, same features (validation data)
- `X_test`, `y_test` — ~116k rows, same features (held-out test data)
- `X_train_raw`, `X_val_raw`, `X_test_raw` — same rows, **~220 raw features only** (no FE, used in hypothesis test)
- `feature_cols` — the list of column names used in all three FE matrices
- `raw_feature_cols` — subset of `feature_cols` containing only pre-FE columns

---

### Cell 9 — Markdown: Optuna Tuning Context

Explains the comparison between v1's `RandomizedSearchCV` (random, no learning) and v2's Optuna TPE (Bayesian, learns from each trial).

---

### Cells 10, 11, 12 — Hyperparameter Tuning (XGBoost, LightGBM, CatBoost)

**Inputs:** `X_train`, `y_train`, `X_val`, `y_val`, `scale_pos`, `OPTUNA_TRIALS`, `EARLY_STOP_RNDS`.

**The same pattern repeated three times, one per model.**

#### How Optuna works here

1. An `objective` function is defined. It:
   - Receives a `trial` object from Optuna.
   - Calls `trial.suggest_int(...)` or `trial.suggest_float(...)` to pick hyperparameter values. On the first trial, values are drawn roughly randomly. On subsequent trials, Optuna uses the history of all previous trials to suggest better values (TPE = Tree-structured Parzen Estimator).
   - Trains the model on `X_train`/`y_train` with `eval_set=[(X_val, y_val)]`.
   - Uses **early stopping**: if validation AUC doesn't improve for `EARLY_STOP_RNDS=100` consecutive rounds, training stops early. This avoids wasting compute on configurations that peak quickly.
   - Returns validation AUC — Optuna tries to **maximize** this.

2. After 100 trials, Optuna's `study.best_params` holds the parameter combination that achieved the highest validation AUC.

3. The **final model** is trained once more with those best parameters and early stopping, giving the actual trained model object.

#### Parameters being tuned (all three models)

| Parameter | What it controls | Range |
|---|---|---|
| `max_depth` / `depth` / `num_leaves` | How complex each tree can be | 4–9 depth; 31–200 leaves |
| `learning_rate` | Step size when adding each new tree | 0.01–0.1 (log scale) |
| `subsample` | % of rows used to train each tree | 60–100 % |
| `colsample_bytree` | % of features considered at each split | 50–100 % |
| `min_child_weight` / `min_child_samples` | Minimum data needed for a leaf (prevents tiny over-specific splits) | varies |
| `reg_alpha` (L1) / `reg_lambda` (L2) | Regularization — penalizes large weights | log scale |

#### Class imbalance handling (model-internal)

Each model uses a different mechanism:
- **XGBoost:** `scale_pos_weight = ~28` — multiplies the loss from fraud examples by 28, making the model treat each fraud as if it were 28 legitimate transactions. Forces attention on the minority class.
- **LightGBM:** `is_unbalance=True` — internally adjusts class weights proportional to their inverse frequency.
- **CatBoost:** `auto_class_weights="Balanced"` — similar to LightGBM, automatically weights classes inversely to their frequency.

**Output of each tuning cell:**
- `study_xgb` / `study_lgbm` / `study_cat` — the Optuna study object (contains all trial history).
- `best_xgb` / `best_lgbm` / `best_cat` — the final trained model with optimal parameters and early-stopped tree count.

These three models are the core of everything that follows.

---

### Cell 13 — Markdown: Evaluation Framework

Explains the three-AUC evaluation philosophy before the code executes it. Key insight: val AUC was used by Optuna, so it's slightly biased. Test AUC is the only honest number.

---

### Cell 14 — Per-Model Full Evaluation

**Inputs:** `best_xgb`, `best_lgbm`, `best_cat`, all six data matrices (`X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`).

**Logic:**
Calls `eval_model(...)` for each of the three tuned models. The function:
1. Runs `predict_proba` on all three partitions to get fraud probability scores.
2. Computes ROC-AUC for each partition.
3. Computes PR-AUC (Precision-Recall AUC) on validation — this is more sensitive to class imbalance than ROC-AUC.
4. Returns a dictionary with all metrics and the raw probability arrays.

Everything is stored in `eval_results`, a dictionary keyed by model name.

**Output:** `eval_results` — a dictionary where each value contains:
```
{
  "train_auc", "val_auc", "test_auc",  ← the three AUCs
  "pr_auc",                             ← precision-recall AUC (val)
  "overfit_gap",                        ← train - val
  "val_test_gap",                       ← |val - test|
  "val_preds",                          ← array of probabilities for val rows
  "test_preds"                          ← array of probabilities for test rows
}
```

The `val_preds` and `test_preds` arrays are carried forward to the ensemble cell.

---

### Cell 15 — Model Comparison Table

**Inputs:** `eval_results`.

**Logic:**
Converts `eval_results` into a `pandas.DataFrame` sorted by **test AUC** (not val AUC).

```
Rank | Model           | Train AUC | Val AUC | Test AUC | PR-AUC | Overfit Gap | Val-Test Gap
  1  | LightGBM Tuned  |   0.97xx  |  0.94xx |  0.93xx  |  0.xx  |    +0.03x   |    0.01x
  2  | XGBoost Tuned   |   ...
  3  | CatBoost Tuned  |   ...
```

Sorting by test AUC instead of val AUC is deliberate: val AUC can be slightly inflated by Optuna. The test AUC is what you'd actually see on new, unseen data.

**Output:** A comparison DataFrame displayed as a formatted table. Establishes which model generalizes best and flags any overfitting concerns.

---

### Cell 16 — Markdown: Model Selection Criteria

Explains the four criteria used to decide which models enter the ensemble:
1. Test AUC ≥ 0.88 (minimum acceptable generalization)
2. Val-Test gap < 0.015 (temporal stability)
3. Overfit gap < 0.025 (not memorizing noise)
4. Complementarity (XGB/LGBM/CatBoost have different tree-building approaches → partially uncorrelated errors)

Also explains why AdaBoost and Balanced Random Forest were excluded.

---

### Cell 17 — Model Selection

**Inputs:** `eval_results`, thresholds `INCL_MIN_TEST = 0.88` and `INCL_MAX_VT_GAP = 0.015`.

**Logic:**
Loops over `eval_results`. For each model, checks two conditions:
1. `test_auc >= 0.88`
2. `val_test_gap <= 0.015`

A model passes both → added to `selected_models`. If no model passes (unlikely), falls back to the single best model by test AUC.

**Output:** `selected_models` — a list of model names (e.g., `["XGBoost Tuned", "LightGBM Tuned", "CatBoost Tuned"]`). This list drives the ensemble cell.

---

### Cell 18 — Markdown: Ensemble Strategy

Explains:
- **Why the ensemble works:** XGB, LGBM, CatBoost grow trees differently → their errors don't fully overlap → averaging reduces variance.
- **Why optimize weights on val:** Equal weights assume equal quality, but models differ. Nelder-Mead finds the best weighted combination.
- **Why the val ensemble AUC is still slightly inflated:** Because val was also used for HPO. The test ensemble AUC is the honest final metric.

---

### Cell 19 — Ensemble

**Inputs:** `selected_models`, `eval_results` (specifically `val_preds` and `test_preds` arrays), `y_val`, `y_test`.

**Logic:**

**Step 1 — Gather predictions:**
```python
vp = [eval_results[n]["val_preds"]  for n in selected_models]
tp = [eval_results[n]["test_preds"] for n in selected_models]
```
`vp[0]` is an array of ~87k probabilities from XGBoost on val. `vp[1]` from LightGBM. `vp[2]` from CatBoost.

**Step 2 — Define the optimization target:**
```python
def neg_auc(weights, preds, y_true):
    w = clip(weights, 0, 1);  w /= w.sum()   # force w to sum to 1, stay positive
    return -roc_auc_score(y_true, weighted_sum(w, preds))
```
A blend is: `w[0]*xgb_probs + w[1]*lgbm_probs + w[2]*cat_probs`. We want to find the weights that maximize AUC on val. `minimize` minimizes, so we negate AUC.

**Step 3 — Optimize:**
```python
opt = minimize(neg_auc, x0=[1/3, 1/3, 1/3], args=(vp, y_val), method="Nelder-Mead")
```
Starts from equal weights, then explores the weight space using the Nelder-Mead simplex method. Converges to the weight combination that maximizes validation AUC.

**Step 4 — Apply to val and test:**
```python
ens_val_pred  = w[0]*vp[0] + w[1]*vp[1] + w[2]*vp[2]
ens_test_pred = w[0]*tp[0] + w[1]*tp[1] + w[2]*tp[2]
```
The same weights are applied to both. The test AUC tells you if the weights generalized.

**Step 5 — Comparison:**
Computes AUC for: best single model, equal-weight blend, and optimized blend. Prints all three side-by-side on val and test.

**Output:**
- `ens_val_pred` — array of ensemble probabilities for the validation set.
- `ens_test_pred` — array of ensemble probabilities for the test set.
- `opt_weights` — the discovered weight vector (e.g., [0.32, 0.41, 0.27]).
- `eval_results["Ensemble (Optimised)"]` — ensemble metrics added to the results dict.

---

### Cell 19b — UID Postprocessing

**Inputs:** `ens_val_pred`, `ens_test_pred`, `val_fe["uid"]`, `test_fe["uid"]`, `y_val`, `y_test`.

**Logic:**

Every transaction in the ensemble has an individual fraud probability prediction. But all transactions from the same client (same UID) should share a consistent fraud probability — if a client is fraudulent, all of their transactions are suspect; if they're legitimate, all transactions are likely clean.

The postprocessing step replaces each transaction's prediction with the **mean prediction across all transactions sharing the same UID**:

```python
val_pp_df  = pd.DataFrame({"uid": uid_val,  "pred": ens_val_pred})
ens_val_pred_pp = val_pp_df.groupby("uid")["pred"].transform("mean").values
```

This is applied separately to val and test. The `ens_val_pred` and `ens_test_pred` variables are then overwritten with the postprocessed versions so all downstream cells automatically use them.

**Why this works:** Fraud is often perpetrated in bursts. A stolen card generates multiple fraudulent transactions. If the model is slightly uncertain about one of those transactions (e.g., the amount is small), the postprocessing pulls its probability up toward the average of the UID's other clearly-fraudulent transactions. Equally, if a legitimate card has one anomalous transaction, postprocessing smooths it back toward the client's clearly-legitimate baseline.

**Output:**
- `ens_val_pred` (overwritten) — postprocessed ensemble predictions for val
- `ens_test_pred` (overwritten) — postprocessed ensemble predictions for test
- Printed AUC before/after to quantify the lift

---

### Cell 20 — ROC & Precision-Recall Curves

**Inputs:** `ens_val_pred`, `y_val`.

**Logic — two plots:**

**ROC curve (left plot):**
- Sweeps through every possible probability threshold from 0 to 1.
- At each threshold, computes True Positive Rate (fraud correctly caught) and False Positive Rate (legitimate incorrectly flagged).
- Plots TPR vs FPR. A random classifier follows the diagonal; a perfect classifier goes to the top-left corner.
- Area under this curve = ROC-AUC, the primary metric.

**Precision-Recall curve (right plot):**
- At each threshold: Precision = what fraction of flagged transactions are actually fraud. Recall = what fraction of all fraud is caught.
- These two metrics trade off: catching more fraud means flagging more legitimate transactions.
- The horizontal dashed line is the "random baseline" — just the fraud rate (~3.5 %). Any area above this line represents lift from the model.
- PR-AUC is especially informative for imbalanced classes because it doesn't give credit for correctly identifying all the legitimate transactions (which is trivially easy).

**Output:** Two diagnostic plots. No new variables.

---

### Cell 21 — Threshold Analysis & Confusion Matrix

**Inputs:** `ens_val_pred`, `y_val`, `best_thresh` (computed here).

**Logic:**

**Why find a threshold?**
The model outputs a probability (e.g., 0.73). To make a binary decision (flag or not), you need a cutoff. The model doesn't provide this — it must be chosen.

**Finding the optimal threshold:**
```python
thresholds = np.arange(0.01, 0.99, 0.01)
f1_scores  = [f1_score(y_val, (ens_val_pred >= t).astype(int)) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
```
Tries every threshold from 1 % to 99 % in 1 % steps. For each, computes F1 = harmonic mean of precision and recall. The threshold that maximizes F1 is `best_thresh`.

**Confusion matrix:**
Applies `best_thresh` to get hard predictions (0 or 1) and counts:
- **True Positives (TP):** Fraud correctly flagged.
- **False Positives (FP):** Legitimate transactions incorrectly flagged (false alarms).
- **False Negatives (FN):** Fraud that slipped through (missed fraud).
- **True Negatives (TN):** Legitimate correctly passed.

Prints the fraud catch rate (`TP / (TP + FN)`) and false alarm rate (`FP / (FP + TN)`). These are the business-relevant metrics.

**Output:** `best_thresh` and `best_f1` — used in the final summary. Diagnostic plots.

---

### Cell 22 — Feature Importances

**Inputs:** `best_xgb`, `best_lgbm`, `best_cat`, `feature_cols`.

**Logic:**

**Per-model importance:**
Each trained model has `feature_importances_` — a score for each feature based on how much it contributed to improving splits. These are normalized to sum to 1 for comparability.

**Consensus ranking:**
For each feature, looks up its rank (position) in each model's importance list:
- If XGBoost ranks `TransactionAmt` as #3, LightGBM as #1, CatBoost as #4: average rank = (3+1+4)/3 = 2.67.
- Features with low average rank are consistently important across all three models.

This is more robust than trusting any single model's importance scores, because importance metrics differ between XGBoost (gain), LightGBM (split frequency), and CatBoost (their own calculation).

**Output:** Three importance bar charts + one consensus ranking chart. The `consensus_df` shows which features matter most across the whole pipeline — useful for future feature pruning or selection.

---

### Cell 23 — Final Summary

**Inputs:** `ens_val_pred`, `ens_test_pred`, `y_val`, `y_test`, `best_thresh`, `best_f1`, `pr_val`, `eval_results`.

**Logic:**
Consolidates all metrics into a single printed summary table:
- Ensemble val AUC (biased, used for optimization)
- Ensemble test AUC (unbiased, the real metric)
- PR-AUC
- Optimal threshold
- F1 at threshold
- Per-model val vs test comparison
- Changelog of all improvements vs v1

**Output:** The final report — everything you need to understand the pipeline's performance at a glance.

---

### Cell 24 — Hypothesis Test: Does Feature Engineering Significantly Improve AUC?

**Inputs:** `X_train_raw`, `X_val_raw`, `X_test_raw` (saved in Cell 8), `study_lgbm` (best hyperparams), `eval_results["LightGBM Tuned"]["test_preds"]`, `y_train`, `y_val`, `y_test`.

**Logic:**

This cell answers a precise statistical question: is the AUC improvement from feature engineering real, or could it be random variation?

**Null hypothesis (H₀):** `AUC(FE) − AUC(raw) = 0` — feature engineering provides no improvement.
**Alternative hypothesis (H₁):** `AUC(FE) − AUC(raw) > 0` — feature engineering significantly improves AUC.

**Step 1 — Train a baseline model:**
A LightGBM is trained on `X_train_raw` (preprocessed features only, no FE) using the exact same best hyperparameters found by Optuna for the FE model. This isolates the FE effect: same model, same hyperparameters, different features.

**Step 2 — Bootstrap paired test (2000 resamples):**
On each bootstrap resample of the test set, compute:
```
diff = AUC(LightGBM_FE, resample) − AUC(LightGBM_raw, resample)
```
After 2000 resamples, we have a distribution of `diff` values.

**Step 3 — Decision rule:**
- Compute 95% CI = [2.5th percentile, 97.5th percentile] of the distribution.
- Compute one-sided p-value = fraction of resamples where `diff ≤ 0`.
- **Reject H₀** if CI lower bound > 0 AND p-value < 0.05.

**Why bootstrap, not a t-test?** AUC values from two models on the same test set are correlated (they see the same rows). A standard t-test assumes independence. The bootstrap paired test accounts for this correlation by always comparing the two models on the *same* resample.

**Output:**
- Printed AUC comparison (raw vs FE), 95% CI, p-value, and conclusion
- Bootstrap distribution plot with CI markers and H₀ reference line
- Clear REJECT / FAIL TO REJECT statement

---

## Data Flow Summary

```
train_transaction.csv ─┐
train_identity.csv    ─┼─► train_df (merged, ~590k rows, ~430 cols)
                        │
test_transaction.csv  ─┤
test_identity.csv     ─┴─► test_df  (merged, ~507k rows)

           │ PREPROCESSING (Cell 5)
           │ drop V cols (>90% NaN), factorize strings,
           │ add time/amount features, D-column normalization (D1n-D15n), no fillna
           ▼

train_df (cleaned) ──► SPLIT (Cell 6) ──► train_part (65%)
                                       ──► val_part   (15%)
                                       ──► test_part  (20%)

           │ FEATURE ENGINEERING (Cell 8)
           │ Step 0: save X_train_raw, X_val_raw, X_test_raw (for hypothesis test)
           │ fit all maps on train_part ONLY, apply to all three
           │ freq + combo freq + agg + deep agg + C-col agg + uid + OOF target enc
           ▼

X_train_raw / X_val_raw / X_test_raw ──► HYPOTHESIS TEST (Cell 24)
X_train / y_train ──► OPTUNA TUNING (Cells 10-12) ──► best_xgb, best_lgbm, best_cat
X_val   / y_val   ──► (used as eval set)
X_test  / y_test  ──► (NEVER TOUCHED until Cell 14)

           │ EVALUATION (Cell 14)
           │ run each model on train+val+test
           ▼

eval_results ──► COMPARISON TABLE (Cell 15)
             ──► MODEL SELECTION  (Cell 17)  ──► selected_models
             ──► ENSEMBLE         (Cell 19)  ──► ens_val_pred, ens_test_pred
                                                         │
                                             UID POSTPROCESSING (Cell 19b)
                                             replace pred with per-UID mean
                                                         │
                                                         ▼
                                             ens_val_pred (updated)
                                             ens_test_pred (updated)

           │ FINAL ANALYSIS (Cells 20-23)
           │ ROC/PR curves, threshold, confusion matrix,
           │ feature importance, final summary
           │
           │ HYPOTHESIS TEST (Cell 24)
           │ baseline LightGBM (no FE) vs FE pipeline
           │ bootstrap paired test → reject / fail to reject H₀
```

---

## How Every Variable Connects

| Variable | Created in | Used in |
|---|---|---|
| `train_df`, `test_df` | Cell 4 | Cells 5, 6 |
| `train_part`, `val_part`, `test_part` | Cell 6 | Cell 8 |
| `X_train_raw`, `X_val_raw`, `X_test_raw` | Cell 8 (Step 0) | Cell 24 (hypothesis test) |
| `freq_maps`, `combo_freq_maps`, `agg_maps`, `deep_agg_maps`, `c_agg_maps`, `uid_maps` | Cell 8 | Cell 8 (applied to val/test) |
| `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test` | Cell 8 | Cells 10-14, 19-24 |
| `train_fe`, `val_fe`, `test_fe` | Cell 8 | Cell 8 (target enc), Cell 19b (uid postprocessing) |
| `scale_pos` | Cell 6 | Cells 10, 11 |
| `feature_cols` | Cell 8 | Cell 22 |
| `study_xgb`, `study_lgbm`, `study_cat` | Cells 10-12 | Cell 24 (study_lgbm best params reused) |
| `best_xgb`, `best_lgbm`, `best_cat` | Cells 10-12 | Cells 14, 22 |
| `eval_results` | Cell 14 | Cells 15, 17, 19, 23, 24 |
| `selected_models` | Cell 17 | Cell 19 |
| `ens_val_pred`, `ens_test_pred` | Cell 19 → overwritten Cell 19b | Cells 20, 21, 23 |
| `best_thresh`, `best_f1` | Cell 21 | Cell 23 |
| `pr_val` | Cell 20 | Cell 23 |

---

## End-to-End Summary

### What the project does

It builds a system to detect payment fraud in real-time. Given a transaction record, the pipeline engineers ~430+ features (card details, device info, amount, time, D-column normalized time deltas, cross-key aggregations, C-column behavioural profiles, combination frequency keys, and OOF target encoding) and outputs a probability that the transaction is fraudulent.

### The core idea

The pipeline addresses three fundamental challenges of fraud detection:

**1. Class imbalance (only ~3.5 % fraud)**
Tree models naturally ignore rare classes unless corrected. All three models use built-in mechanisms (`scale_pos_weight`, `is_unbalance`, `auto_class_weights`) to up-weight fraud examples during training.

**2. Temporal structure (fraud patterns change over time)**
Splitting data randomly would let future information leak into past training data. The pipeline enforces strict chronological ordering: always train on older data, evaluate on newer data. This mirrors real production conditions.

**3. Feature engineering without leakage**
Raw features alone are insufficient. The pipeline creates derived features (frequency, aggregation, target encoding) that capture user-level patterns. The critical constraint: all encoding statistics must be computed from training data only, then applied to validation and test data — never the reverse. The OOF target encoding for UIDs is the most careful example of this.

### Why three models + ensemble

XGBoost, LightGBM, and CatBoost make different structural assumptions about how to grow decision trees. Because they disagree on borderline cases in different ways, averaging their probability estimates is more reliable than trusting any single model. The ensemble's test AUC is the final, unbiased proof that this generalization holds.

### The evaluation philosophy

The pipeline uses three data partitions for a reason. Val AUC is useful for selecting hyperparameters and ensemble weights, but it's contaminated by all the optimization steps run against it. The test AUC — computed only once, at the very end — is the one number you can actually trust.
