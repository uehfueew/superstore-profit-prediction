# Superstore Profit Prediction - Databricks ML Pipeline

An end-to-end machine learning pipeline built in Databricks for predicting retail profit using the Superstore Sales dataset. The project follows the Medallion Architecture (Bronze/Silver/Gold) and covers data ingestion, transformation, feature engineering, model training with MLflow tracking, and hyperparameter tuning using PySpark MLlib.

---

## Dataset

- **Source:** Superstore Sales dataset (US retail orders 2014-2017)
- **Size:** ~10,000 rows
- **Target variable:** `Profit` (ranges from -$6,599 to +$8,399)
- **Features used:** Sales, Discount, Quantity, Category, Sub-Category

---

## Pipeline Architecture

The pipeline is structured across 4 notebooks following the Medallion Architecture, orchestrated using Databricks Workflows:

```
01_bronze.ipynb   # Raw data ingestion into Delta Lake
02_silver.ipynb   # Data cleaning and validation
03_gold.ipynb     # Feature engineering and final table
04_model.ipynb    # Model training, tuning, and MLflow tracking
```

### Bronze Layer
Raw data ingested as-is into Delta Lake with no transformations. Preserves the original source for reprocessing if needed.

### Silver Layer
Data cleaning — null handling, type casting, removing corrupted records. Schema enforcement via Delta Lake.

### Gold Layer
Feature engineering for modelling:
- Category and Sub-Category encoded using StringIndexer and OneHotEncoder
- Final feature vector assembled: Sales, Discount, Quantity, CategoryVec, SubCategoryVec

---

## Exploratory Data Analysis

Key finding that shaped the modelling approach:

- Discount's effect on profit depends heavily on Category — Furniture at 0% discount averages +$69 profit but at 50% discount averages -$238 profit. Technology shows similar but more extreme swings.
- This category-discount interaction is the core pattern the models need to learn and the main reason Linear Regression underperformed.
- Extreme profit values (losses up to -$6,599) were kept intentionally — they represent real high-discount loss scenarios, not data errors.

---

## Model Results

All models tracked with MLflow under the experiment `Superstore_Profit_Prediction`.

| Model | R² | RMSE |
|---|---|---|
| Linear Regression (baseline) | 0.36 | 227.86 |
| Random Forest (tuned) | 0.51 | 198.13 |
| Gradient Boosting (untuned) | 0.61 | 177.08 |
| Gradient Boosting (tuned) | 0.65 | 168.82 |
| Gradient Boosting (final, CV-selected) | 0.65 | 168.82 |

### Why Linear Regression underperformed
Linear Regression assigns a single fixed weight per feature and cannot learn interaction effects such as "discount hurts Furniture profit far more than Office Supplies." Adding Category and Sub-Category barely improved it (0.30 to 0.36) for this reason.

### Why Gradient Boosting outperformed Random Forest
Gradient Boosting builds trees sequentially, each correcting the previous tree's errors — particularly effective for data with strong interaction effects. Random Forest averages independent trees which smooths out extreme patterns.

### Overfitting finding
Deeper trees (maxDepth 6, 8) performed worse than shallower ones (maxDepth 4) on the test set — a demonstrated case of overfitting. Best combination: maxDepth=4, maxIter=80.

---

## Hyperparameter Tuning

PySpark's built-in CrossValidator requires a Unity Catalog volume path for caching on serverless clusters which was not available in this environment. A manual 3-fold cross-validation was implemented instead, testing all combinations of:

- maxDepth: [4, 6, 8]
- maxIter: [30, 50, 80]

Cross-validated average R² (0.566) was notably lower than single-split R² (0.646), demonstrating that a single train/test split can overstate model performance.

---

## MLflow Experiment Tracking

All model variants logged as separate MLflow runs recording:
- Parameters: model type, features used, hyperparameters
- Metrics: RMSE, R²

---

## Delta Lake Features Demonstrated

- **Time Travel:** `SELECT * FROM sales_gold VERSION AS OF 0` — querying an earlier version of the table via Delta's transaction log
- **ACID Transactions:** all writes guaranteed atomic — no partial or corrupted table states
- **Schema Enforcement:** Delta rejects unexpected schema changes by default

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Databricks | Cloud platform and notebook execution |
| PySpark | Distributed data processing |
| Delta Lake | Storage layer with ACID transactions |
| MLlib (Spark ML) | Model training and feature engineering |
| MLflow | Experiment tracking |
| Databricks Workflows | Job orchestration across 4 notebooks |
| Git / GitHub | Version control via Databricks Repos |

---

## Key Learnings

- Medallion Architecture provides reprocessing safety and clear debugging traceability across pipeline stages
- Linear models cannot capture feature interaction effects — tree-based models are more appropriate when the effect of one variable depends on another
- Single train/test splits can overstate model performance — cross-validation gives a more honest estimate
- Infrastructure constraints such as serverless cluster limitations are a real-world consideration — understanding why something fails matters as much as fixing it
