# Predictive Modeling for Demand Forecasting in Logistics

**Author:** Adity Kumari  
**Course / programme:** Logistics Data Science Analyst

Week 3 task. A Python project that forecasts **daily outbound shipments, 14 days ahead**, for four regional distribution centres (North, South, East, West).

> **Data notice:** the dataset is **simulated** by the script. It imitates common logistics demand patterns but is not real company data.

## 1. Contents

| File or folder | Description |
|---|---|
| `Demand_Forecasting_Report.docx` | Full report: method, analysis, charts, results and annotated code |
| `demand_forecasting.py` | Complete annotated Python program |
| `requirements.txt` | Python libraries needed |
| `README.md` | This guide |
| `PROJECT_DESCRIPTION.md` | Project description and submission summary |
| `outputs/data/` | Raw and cleaned datasets (CSV) |
| `outputs/figures/` | Ten charts (PNG) |
| `outputs/results/` | Result tables (CSV) and `summary.json` |

## 2. How to run

Tested with Python 3.13, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1 and Matplotlib 3.11.2. `requirements.txt` lists minimum versions, but older versions were not tested.

Open a terminal in the project folder.

**Optional: create a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
```

**Install and run**

```bash
pip install -r requirements.txt
python demand_forecasting.py
```

A run takes a few minutes. No internet connection or external dataset is needed once the libraries are installed. The script **overwrites** the files in `outputs/`.

A fixed random seed (42) makes results repeatable. Different library versions can change the numbers slightly. The Word report is a finished document and does not update when the script is run.

## 3. Workflow

| Step | What happens | Function or section in code |
|---|---|---|
| 1 | Simulate three years of demand and add data faults | `simulate_data()` |
| 2 | Clean labels, remove duplicates, detect anomalies, impute | `clean_data()` |
| 3 | Explore seasonality and event effects | `main()` 6.2 |
| 4 | Build features available 14 days ahead | `build_features()` |
| 5 | Tune and compare models with time-based validation | `cross_validate()`, `main()` 6.4 |
| 6 | Select features | `main()` 6.5 |
| 7 | Evaluate on the test period and draw charts | `main()` 6.6 |
| 8 | Check horizons and retraining, plan truck capacity | `main()` 6.7 and 6.8 |

## 4. Settings you can change

These are at the top of `demand_forecasting.py`.

| Setting | Default | Meaning |
|---|---|---|
| `SEED` | 42 | Random seed |
| `HORIZON` | 14 | Days ahead being forecast |
| `TEST_START` | 2025-07-01 | Start of the test period |
| `N_FOLDS`, `FOLD_DAYS` | 4, 91 | Cross-validation windows |
| `TRUCK_CAPACITY` | 80 | Shipments per truck-day (assumption) |
| `UNDER_COST`, `OVER_COST` | 3.0, 1.0 | Relative cost of a shortage and of unused capacity (assumption) |

Changing the seed, horizon or dates changes the results, and the report text will then no longer match. Some date ranges in the charts and data simulation are fixed in the code.

## 5. Data dictionary

### `demand_raw.csv` (4,409 rows)

| Column | Meaning |
|---|---|
| `date` | Calendar date, 2023-01-01 to 2025-12-31 |
| `region` | Distribution centre (some labels are deliberately untidy) |
| `shipments` | Outbound shipments that day (target; some values missing or faulty) |
| `promo` | 1 if a planned promotion is active |
| `rainfall_mm` | Rainfall in millimetres |
| `fuel_index` | Fuel price index (deliberately has no effect on demand) |

### `demand_clean.csv` (4,384 rows)

All the columns above, plus:

| Column | Meaning |
|---|---|
| `is_missing` | True if the original value was missing |
| `is_anomaly` | True if the value was flagged as a fault |
| `demand_filled` | Demand with missing and faulty values replaced |

### `test_predictions.csv` (726 rows)

| Column | Meaning |
|---|---|
| `date`, `region` | Day and centre |
| `shipments` | Actual demand |
| `naive` | Seasonal naive forecast |
| `pred` | Ridge regression forecast |
| `lo`, `hi` | Lower and upper limits of the 80% prediction interval |

## 6. Output files

| Result file | Content |
|---|---|
| `cv_results.csv` | Cross-validation scores for every model and target type |
| `test_results.csv` | Test-period scores |
| `breakdown.csv` | Scores by centre, day type and month |
| `ablation.csv` | Effect of removing each feature group |
| `feature_sets.csv` | Final feature-set comparison |
| `feature_importance.csv` | Permutation importance |
| `correlations.csv` | Feature correlations with relative demand |
| `estimated_effects.csv` | Estimated effect of promotions, holidays and festivals |
| `horizon.csv` | Error at 1, 7, 14 and 28 days ahead |
| `capacity_plan.csv` | Truck-booking comparison |
| `descriptive_stats.csv` | Demand statistics by centre |
| `summary.json` | Key figures from the run |

## 7. Main results (July to December 2025)

| Model | MAE | RMSE | WAPE | R² |
|---|---|---|---|---|
| **Ridge regression (selected)** | **96.2** | **125.8** | **7.43%** | **0.918** |
| Gradient boosting | 118.2 | 156.4 | 9.13% | 0.873 |
| Random forest | 121.6 | 164.3 | 9.39% | 0.860 |
| Decision tree | 141.5 | 205.9 | 10.93% | 0.780 |
| 4-week weekday average | 197.8 | 294.0 | 15.28% | 0.551 |
| Seasonal naive | 226.5 | 354.7 | 17.49% | 0.346 |

WAPE is the total absolute error divided by total actual demand. Lower is better for MAE, RMSE and WAPE; higher is better for R².

## 8. Limitations

- The data is simulated, and its multiplicative structure favours Ridge regression. Real-world accuracy would likely be lower.
- Only two Diwali seasons are available for training.
- Results from an earlier development run were seen before some settings were finalised, so the test score is not completely blind.
- The 80% prediction interval covered 75.1% of test values, and only 65.2% in the Diwali period.
- Promotion plans are assumed to be known and final.
- The capacity example depends on assumed truck capacity and costs.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` in the same environment used to run the script |
| `python` not found | Try `python3` (macOS / Linux) or `py` (Windows) |
| Outputs appear in an unexpected place | Run the command from inside the project folder |
