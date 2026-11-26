# Project Description

**Author:** Adity Kumari  
**Course / programme:** Logistics Data Science Analyst

## Title

Predictive Modeling for Demand Forecasting in Logistics

## Short description

A Python and scikit-learn project that forecasts daily shipments 14 days ahead for four distribution centres, compares four machine-learning models with two baselines, and turns the forecast into a truck-booking plan. It uses simulated data. Ridge regression performed best, with 7.43% WAPE on the six-month test period against 17.49% for the seasonal naive baseline.

## Problem statement

Logistics operators must book vehicles and labour before demand is known. Under-forecasting leads to delayed shipments and costly last-minute hiring; over-forecasting leaves vehicles and staff idle. This project estimates demand two weeks ahead so that capacity can be planned.

## Objectives

1. Create a historical demand dataset for a logistics scenario.
2. Clean the data and engineer features.
3. Choose and implement suitable predictive models.
4. Evaluate performance and visualise forecasts against actual demand.
5. Draw practical logistics insights.

## Dataset

- Simulated daily data from 1 January 2023 to 31 December 2025
- Four distribution centres, 4,384 rows after cleaning
- Includes growth, weekly and annual seasonality, festivals, holidays, promotions, monsoon rainfall and random noise
- Injected faults: missing values, duplicates, anomalies and untidy labels

## Method

| Stage | Approach |
|---|---|
| Cleaning | Label standardisation, de-duplication, anomaly detection, imputation from earlier same weekdays |
| Features | Region, calendar, festivals, promotions, demand history, rainfall and fuel (28 candidates, 26 kept) |
| Target | Logarithm of demand relative to its recent 28-day average |
| Models | Ridge regression, decision tree, random forest, gradient boosting |
| Baselines | Seasonal naive, 4-week weekday average |
| Validation | Four expanding time-based folds |
| Test | 1 July to 31 December 2025 |
| Metrics | MAE, RMSE, MAPE, WAPE, bias, R² |

## Key findings

- Ridge regression had the lowest error in both validation and testing.
- Its WAPE was 57.5% lower than the seasonal naive baseline.
- During the Diwali period, WAPE was 9.27% against 43.55% for the baseline.
- Using the relative-demand target lowered validation error for all four models.
- In the truck-booking example, the model booked 6.1% fewer truck-days than the baseline and left 76% fewer shipments above booked capacity.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib

## Deliverables

- Word report with approach, code, analysis, charts and conclusions
- Annotated Python program
- Datasets, charts and result tables
- README

## Where each task requirement is covered

| Requirement | Report section |
|---|---|
| Dataset selection or simulation | 2 |
| Pre-processing | 3 |
| Exploratory analysis | 4 |
| Feature engineering and selection | 5 |
| Model choice, validation and metrics | 6 |
| Evaluation and predicted-versus-actual charts | 7 |
| Logistics insights | 8 and 9 |
| Step-by-step approach, challenges and insights | 10 |
| Limitations and conclusion | 11 and 12 |
| Annotated code | Appendix B |

## Important note

All results come from simulated data. They demonstrate the method and should not be read as the accuracy achievable for a real logistics company.
