---

## Dataset

- **Source:** Superstore Sales dataset (US retail orders 2014–2017)
- **Size:** ~10,000 rows
- **Target variable:** `Profit` (ranges from -$6,599 to +$8,399)
- **Features used:** Sales, Discount, Quantity, Category, Sub-Category

---

## Exploratory Data Analysis

Key finding that shaped the modeling approach:

- **Discount's effect on Profit depends heavily on Category** — e.g. Furniture 
  at 0% discount averages +$69 profit, but at 50% discount averages -$238 profit.
  Technology shows similar but more extreme swings.
- This category-discount interaction is the core pattern the model needs to learn,
  and the main reason Linear Regression underperformed (it cannot capture 
  interaction effects).
- Extreme profit values (losses up to -$6,599) were kept intentionally — they 
  represent real high-discount loss scenarios, not data errors, and removing them 
  would make the model blind to the most important business cases.

---

## Feature Engineering

- **Category** encoded using StringIndexer + OneHotEncoder
- **Sub-Category** encoded using StringIndexer + OneHotEncoder
- Final feature vector: `Sales`, `Discount`, `Quantity`, `CategoryVec`, 
  `SubCategoryVec`

---

## Model Comparison (tracked with MLflow)

| Model | R² | RMSE |
|---|---|---|
| Linear Regression (baseline) | 0.36 | 227.86 |
| Random Forest (tuned) | 0.51 | 198.13 |
| Gradient Boosting (untuned) | 0.61 | 177.08 |
| Gradient Boosting (tuned) | 0.65 | 168.82 |
| Gradient Boosting (final, CV-selected) | 0.65 | 168.82 |

**Why Linear Regression underperformed:** it assigns a single fixed weight per 
feature and cannot learn interaction effects (e.g. "discount hurts Furniture 
profit far more than Office Supplies"). Adding Category and Sub-Category as 
features barely improved it (0.30 → 0.36) for this reason.

**Why Gradient Boosting outperformed Random Forest:** Gradient Boosting builds 
trees sequentially, each correcting the previous tree's errors — particularly 
effective for data with strong interaction effects like this dataset. Random 
Forest averages independent trees, which smooths out extreme patterns.

**Overfitting finding:** deeper trees (maxDepth 6, 8) performed *worse* than 
shallower ones (maxDepth 4) on the test set — a demonstrated case of overfitting, 
where the model memorizes training noise instead of generalizing. Best combination 
found: maxDepth=4, maxIter=80.

---

## Hyperparameter Tuning

PySpark's built-in `CrossValidator` requires a Unity Catalog volume path 
(`SPARKML_TEMP_DFS_PATH`) for caching on serverless clusters, which wasn't 
available in this environment. A manual 3-fold cross-validation was implemented 
instead, testing all combinations of:

- `maxDepth`: [4, 6, 8]
- `maxIter`: [30, 50, 80]

Cross-validated average R² (0.566) was notably lower than single-split R² (0.646), 
demonstrating that a single train/test split can overstate model performance — 
cross-validation gives a more reliable estimate.

---

## MLflow Experiment Tracking

All model variants logged as separate MLflow runs under the experiment 
`Superstore_Profit_Prediction`, recording:
- **Parameters:** model type, features used, hyperparameters
- **Metrics:** RMSE, R²

Model artifact logging (`mlflow.spark.log_model`) requires a Unity Catalog 
volume path on serverless clusters — this was noted and skipped; parameters 
and metrics were tracked successfully.

---

## Delta Lake Features Demonstrated

- **Time Travel:** `SELECT * FROM sales_gold VERSION AS OF 0` — querying an 
  earlier version of the table via Delta's transaction log
- **ACID Transactions:** all writes guaranteed atomic — no partial/corrupted 
  table states
- **Schema Enforcement:** Delta rejects unexpected schema changes by default

---

## Tech Stack

- **Platform:** Databricks (serverless cluster, free edition)
- **Language:** Python / PySpark
- **Storage format:** Delta Lake
- **ML library:** MLlib (Spark ML)
- **Experiment tracking:** MLflow
- **Orchestration:** Databricks Workflows (Job chaining 4 notebooks)
- **Version control:** Git / GitHub via Databricks Repos

---

## Key Learnings

- Medallion Architecture (Bronze/Silver/Gold) provides reprocessing safety and 
  clear debugging traceability across pipeline stages
- Linear models cannot capture feature interaction effects — tree-based models 
  are more appropriate for datasets where "the effect of X depends on Y"
- Single train/test splits can overstate model performance — cross-validation 
  gives a more honest estimate
- Infrastructure constraints (serverless cluster limitations) are a real-world 
  consideration — understanding *why* something fails matters as much as fixing it
