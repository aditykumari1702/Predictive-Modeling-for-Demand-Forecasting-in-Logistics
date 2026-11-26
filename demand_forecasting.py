"""
Predictive Modeling for Demand Forecasting in Logistics
=======================================================
Author: Adity Kumari

Forecasts daily outbound shipments for four regional distribution centres (DCs),
14 days ahead.

Run:       python demand_forecasting.py
Requires:  pandas, numpy, scikit-learn, matplotlib
Outputs:   outputs/data/     raw and cleaned datasets
           outputs/figures/  charts
           outputs/results/  metric tables and summary.json

NOTE: the dataset is SIMULATED (see section 1). It imitates common logistics
demand patterns but is not real company data.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# --------------------------------------------------------------------------
# 0. CONFIGURATION
# --------------------------------------------------------------------------
SEED = 42
HORIZON = 14                              # days between forecast and delivery date
TEST_START = pd.Timestamp("2025-07-01")   # final 6 months are held out
N_FOLDS, FOLD_DAYS = 4, 91                # expanding-window cross-validation
TRUCK_CAPACITY = 80                       # shipments per truck-day (assumption)
UNDER_COST, OVER_COST = 3.0, 1.0          # relative cost per shipment (assumption)

OUT = Path("outputs")
DATA, FIG, RES = OUT / "data", OUT / "figures", OUT / "results"
for folder in (DATA, FIG, RES):
    folder.mkdir(parents=True, exist_ok=True)

REGIONS = ["North", "South", "East", "West"]
DIWALI = pd.to_datetime(["2023-11-12", "2024-11-01", "2025-10-20"])
DUSSEHRA = pd.to_datetime(["2023-10-24", "2024-10-12", "2025-10-02"])
HOLI = pd.to_datetime(["2023-03-08", "2024-03-25", "2025-03-14"])
NATIONAL_DAYS = [(1, 26), (8, 15), (10, 2)]   # (month, day)


def days_to_nearest(dates, events):
    """Signed days from each date to the nearest event (negative = before it)."""
    diff = np.stack([(dates - e).days for e in events], axis=1)
    return diff[np.arange(len(dates)), np.abs(diff).argmin(axis=1)]


# --------------------------------------------------------------------------
# 1. DATA SIMULATION
# --------------------------------------------------------------------------
def simulate_data(seed=SEED):
    """Create three years of daily demand with realistic structure and defects."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    n = len(dates)
    t = np.arange(n) / 365.25                          # time in years
    doy = dates.dayofyear.to_numpy()
    weekday = np.array([1.12, 1.08, 1.03, 1.02, 1.05, 0.88, 0.62])[dates.dayofweek]

    # per region: base volume, yearly growth, monsoon rain intensity (mm/day)
    profile = {"North": (1200, .12, 7), "South": (1000, .15, 8),
               "East": (650, .08, 12), "West": (1100, .10, 14)}

    # Festival effects: gradual pre-Diwali surge, holiday slump, short hangover
    d = days_to_nearest(dates, DIWALI)
    festive = np.ones(n)
    pre = (d >= -24) & (d <= -2)
    festive[pre] += 0.50 * np.sin(np.pi * (d[pre] + 24) / 26)
    festive[(d >= -1) & (d <= 1)] = 0.55
    festive[(d >= 2) & (d <= 6)] = 0.85
    d2 = days_to_nearest(dates, DUSSEHRA)
    festive[(d2 >= -6) & (d2 <= -1)] *= 1.10
    festive[d2 == 0] *= 0.70
    festive[days_to_nearest(dates, HOLI) == 0] *= 0.65
    for month, day in NATIONAL_DAYS:
        festive[(dates.month == month) & (dates.day == day)] *= 0.68

    month_end = np.where(dates.days_in_month - dates.day < 3, 1.08, 1.0)
    fuel = 100 + np.cumsum(rng.normal(0.01, 0.35, n))  # has NO effect on demand

    frames = []
    for region, (base, growth, rain_mm) in profile.items():
        trend = base * (1 + growth * t)
        annual = 1 + 0.07 * np.sin(2 * np.pi * (doy - 80) / 365.25) \
                   + 0.04 * np.cos(4 * np.pi * doy / 365.25)
        # Promotions: planned campaigns of 3-5 days
        promo = np.zeros(n, dtype=int)
        for start in rng.choice(n - 5, size=24, replace=False):
            promo[start:start + rng.integers(3, 6)] = 1
        # Monsoon rainfall (June-September) suppresses same-day volume
        wet = np.isin(dates.month, [6, 7, 8, 9])
        rain = np.where(wet, rng.gamma(0.8, rain_mm / 0.8, n),
                        rng.gamma(0.2, 3.0, n))
        rain_effect = 1 - np.minimum(0.004 * rain, 0.22)
        # Autocorrelated latent factor (market conditions) plus random noise
        latent = np.zeros(n)
        for i in range(1, n):
            latent[i] = 0.92 * latent[i - 1] + rng.normal(0, 0.018)
        noise = rng.lognormal(0, 0.045, n)

        mean = (trend * annual * weekday * festive * month_end
                * (1 + 0.18 * promo) * rain_effect * np.exp(latent) * noise)
        frames.append(pd.DataFrame({
            "date": dates, "region": region,
            "shipments": rng.poisson(mean).astype(float),
            "promo": promo, "rainfall_mm": rain.round(1), "fuel_index": fuel.round(2)}))

    df = pd.concat(frames, ignore_index=True)

    # ---- inject the data-quality problems seen in operational systems ----
    idx = rng.permutation(len(df))
    miss, spike, drop = idx[:52], idx[52:64], idx[64:76]
    df.loc[miss, "shipments"] = np.nan                          # lost records
    df.loc[spike, "shipments"] *= rng.uniform(2.8, 4.0, 12)     # double entry
    df.loc[drop, "shipments"] *= rng.uniform(0.05, 0.2, 12)     # system outage
    df["shipments"] = df["shipments"].round()
    truth = df.loc[np.r_[spike, drop], ["date", "region"]]      # for audit only
    df.loc[idx[76:110], "region"] = "  " + df.loc[idx[76:110], "region"].str.upper()
    df = pd.concat([df, df.sample(25, random_state=seed)])      # duplicate rows
    return df.sample(frac=1, random_state=seed).reset_index(drop=True), truth


# --------------------------------------------------------------------------
# 2. PRE-PROCESSING
# --------------------------------------------------------------------------
def clean_data(raw, truth):
    """Standardise labels, de-duplicate, flag anomalies and impute causally."""
    df = raw.copy()
    df["region"] = df["region"].str.strip().str.title()
    n_dup = int(df.duplicated(["date", "region"]).sum())
    df = df.drop_duplicates(["date", "region"]).sort_values(["region", "date"])
    full = pd.MultiIndex.from_product(
        [sorted(REGIONS), pd.date_range(df.date.min(), df.date.max())],
        names=["region", "date"])
    df = df.set_index(["region", "date"]).reindex(full).reset_index()

    dates = pd.DatetimeIndex(df.date)
    d = days_to_nearest(dates, DIWALI)
    event = (((d >= -24) & (d <= 6))
             | (days_to_nearest(dates, HOLI) == 0)
             | (days_to_nearest(dates, DUSSEHRA) == 0)
             | np.array([(x.month, x.day) in NATIONAL_DAYS for x in dates]))

    df["is_missing"] = df.shipments.isna()
    df["is_anomaly"] = False
    df["demand_filled"] = df.shipments
    # Walk forward in time so each decision uses PAST data only (no leakage)
    for region, grp in df.groupby("region"):
        values = grp.demand_filled.to_numpy().copy()
        for i, row in enumerate(grp.index):
            past = values[[j for j in range(i - 7, i - 57, -7) if j >= 0]]
            if len(past) == 0:                 # first week: use recent days
                past = values[max(0, i - 7):i]
            ref = np.nanmedian(past) if len(past) else np.nanmedian(values[:7])
            v = values[i]
            # Two-tier rule: a tight band on ordinary days, plus a wider band
            # that applies to every day (festival swings are large but bounded)
            ratio = v / ref if len(past) else np.nan
            extreme = ratio > 2.5 or ratio < 0.25
            unusual = (len(past) >= 4 and not event[row]
                       and (ratio > 2.2 or ratio < 0.4))
            if extreme or unusual:
                df.loc[row, "is_anomaly"] = True
                v = np.nan
            if np.isnan(v):
                values[i] = ref                # impute with same-weekday median
        df.loc[grp.index, "demand_filled"] = values

    flagged = set(map(tuple, df.loc[df.is_anomaly, ["region", "date"]].values))
    injected = set(map(tuple, truth[["region", "date"]].values))
    audit = {"duplicates_removed": n_dup,
             "missing_values": int(df.is_missing.sum()),
             "anomalies_flagged": len(flagged),
             "anomalies_injected": len(injected),
             "anomalies_correctly_flagged": len(flagged & injected)}
    return df, audit


# --------------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------------------------------
def build_features(df, horizon=HORIZON):
    """Create features that are all knowable `horizon` days before the target date."""
    df = df.sort_values(["region", "date"]).reset_index(drop=True).copy()
    dates = pd.DatetimeIndex(df.date)

    # Calendar (known in advance)
    df["dayofweek"] = dates.dayofweek
    df["month"] = dates.month
    df["dayofmonth"] = dates.day
    df["is_month_end"] = (dates.days_in_month - dates.day < 3).astype(int)
    df["doy_sin"] = np.sin(2 * np.pi * dates.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * dates.dayofyear / 365.25)
    df["time_index"] = (dates - dates.min()).days

    # Events (festival calendar is published in advance)
    d = days_to_nearest(dates, DIWALI)
    df["days_to_diwali"] = np.clip(d, -30, 15)
    df["pre_diwali"] = ((d >= -21) & (d <= -2)).astype(int)   # 3-week surge window
    df["diwali_break"] = ((d >= -1) & (d <= 1)).astype(int)
    df["post_diwali"] = ((d >= 2) & (d <= 6)).astype(int)
    d2 = days_to_nearest(dates, DUSSEHRA)
    df["pre_dussehra"] = ((d2 >= -6) & (d2 <= -1)).astype(int)
    df["is_holiday"] = ((d2 == 0) | (days_to_nearest(dates, HOLI) == 0)
                        | np.array([(x.month, x.day) in NATIONAL_DAYS
                                    for x in dates])).astype(int)

    # Expected rainfall: monthly average learnt only from data that precedes
    # every validation fold and the test period. (Actual rainfall on the target
    # date is unknown 14 days ahead.)
    first_fold = TEST_START - pd.Timedelta(days=N_FOLDS * FOLD_DAYS)
    clim = (df[df.date < first_fold]
            .groupby(["region", "month"]).rainfall_mm.mean())
    df["expected_rain"] = clim.reindex(
        pd.MultiIndex.from_frame(df[["region", "month"]])).to_numpy()

    # Demand history, shifted by at least `horizon` days
    g = df.groupby("region").demand_filled
    for k in (0, 7, 14):
        df[f"lag_{horizon + k}"] = g.shift(horizon + k)
    # Latest four same-weekday observations available at forecast time
    first = int(np.ceil(horizon / 7)) * 7
    df["same_weekday_mean"] = sum(g.shift(first + 7 * i) for i in range(4)) / 4
    df["roll_mean_7"] = g.transform(lambda s: s.shift(horizon).rolling(7).mean())
    df["roll_mean_28"] = g.transform(lambda s: s.shift(horizon).rolling(28).mean())
    df["roll_std_28"] = g.transform(lambda s: s.shift(horizon).rolling(28).std())
    df["momentum"] = df.roll_mean_7 / df.roll_mean_28
    df["fuel_lag"] = df.groupby("region").fuel_index.shift(horizon)

    # Seasonal-naive benchmark: last observed value for the same weekday
    df["naive"] = g.shift(first)

    for r in REGIONS:
        df[f"region_{r}"] = (df.region == r).astype(int)
    return df.dropna(subset=["roll_mean_28", "roll_std_28", f"lag_{horizon + 14}",
                             "same_weekday_mean", "fuel_lag"]).reset_index(drop=True)


def feature_groups(horizon=HORIZON):
    return {
        "Region": [f"region_{r}" for r in REGIONS],
        "Calendar": ["dayofweek", "month", "dayofmonth", "is_month_end",
                     "doy_sin", "doy_cos", "time_index"],
        "Festivals & holidays": ["days_to_diwali", "pre_diwali", "diwali_break",
                                 "post_diwali", "pre_dussehra", "is_holiday"],
        "Promotions": ["promo"],
        "Demand history": [f"lag_{horizon}", f"lag_{horizon + 7}",
                           f"lag_{horizon + 14}", "same_weekday_mean",
                           "roll_mean_7", "roll_mean_28", "roll_std_28", "momentum"],
        "External (rain, fuel)": ["expected_rain", "fuel_lag"],
    }


# --------------------------------------------------------------------------
# 4. MODELS, METRICS AND VALIDATION
# --------------------------------------------------------------------------
class Forecaster:
    """Wraps a scikit-learn regressor with an optional relative-demand target.

    relative=True models log(demand / recent 28-day mean) and expresses the
    demand-history features on the same relative scale. This removes most of the
    growth trend and regional scale, which tree models cannot extrapolate.
    """
    def __init__(self, estimator, features, relative):
        self.estimator, self.features, self.relative = estimator, features, relative

    def matrix(self, data):
        """Model input matrix (history features rescaled when relative=True)."""
        X = data[self.features].copy()
        if self.relative:
            level = data.roll_mean_28
            for col in X.columns:
                if col.startswith("lag_") or col in ("same_weekday_mean", "roll_mean_7"):
                    X[col] = np.log(data[col] / level)
                elif col == "roll_std_28":
                    X[col] = data[col] / level
                elif col == "roll_mean_28":
                    X[col] = np.log(level)
        return X

    def target(self, data):
        if self.relative:
            return np.log(data.shipments / data.roll_mean_28)
        return data.shipments

    def fit(self, data):
        self.estimator.fit(self.matrix(data), self.target(data))
        return self

    def predict(self, data):
        p = self.estimator.predict(self.matrix(data))
        if self.relative:
            p = np.exp(p) * data.roll_mean_28.to_numpy()
        return np.clip(p, 0, None)


def make_estimator(name, params, features):
    if name == "Ridge regression":
        cats = [c for c in ("dayofweek", "month") if c in features]
        nums = [c for c in features if c not in cats]
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
            ("num", StandardScaler(), nums)])
        return Pipeline([("prep", prep), ("model", Ridge(**params))])
    if name == "Decision tree":
        return DecisionTreeRegressor(random_state=SEED, **params)
    if name == "Random forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=-1,
                                     n_estimators=300, **params)
    return HistGradientBoostingRegressor(random_state=SEED, **params)


PARAM_GRID = {
    "Ridge regression": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0)],
    "Decision tree": [{"max_depth": d, "min_samples_leaf": m}
                      for d in (6, 10, 14) for m in (5, 20)],
    "Random forest": [{"min_samples_leaf": m, "max_features": f}
                      for m in (2, 5) for f in (0.5, 0.8)],
    "Gradient boosting": [{"learning_rate": lr, "max_iter": it,
                           "max_leaf_nodes": leaf, "min_samples_leaf": 20}
                          for lr in (0.02, 0.05) for it in (150, 300, 600)
                          for leaf in (15, 31)],
}


def metrics(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    err = pred - actual
    return {"MAE": mean_absolute_error(actual, pred),
            "RMSE": np.sqrt(mean_squared_error(actual, pred)),
            "MAPE_%": 100 * np.mean(np.abs(err) / actual),
            "WAPE_%": 100 * np.abs(err).sum() / actual.sum(),
            "Bias_%": 100 * err.sum() / actual.sum(),
            "R2": r2_score(actual, pred)}


def valid_rows(data):
    """Score and train only on genuine observations (not missing or anomalous)."""
    return data[~data.is_missing & ~data.is_anomaly]


def time_folds(data):
    """Expanding-window folds that all end before the test period."""
    for k in range(N_FOLDS, 0, -1):
        start = TEST_START - pd.Timedelta(days=FOLD_DAYS * k)
        end = start + pd.Timedelta(days=FOLD_DAYS)
        yield (valid_rows(data[data.date < start]),
               valid_rows(data[(data.date >= start) & (data.date < end)]))


def cross_validate(data, name, params, features, relative):
    scores, oof = [], []
    for train, val in time_folds(data):
        model = Forecaster(make_estimator(name, params, features),
                           features, relative).fit(train)
        pred = model.predict(val)
        scores.append(metrics(val.shipments, pred))
        oof.append(val[["date", "region", "shipments"]].assign(pred=pred))
    return pd.DataFrame(scores), pd.concat(oof)


# --------------------------------------------------------------------------
# 5. CHART HELPERS
# --------------------------------------------------------------------------
BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def month_axis(ax, interval=1, fmt="%b %Y"):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


# --------------------------------------------------------------------------
# 6. MAIN WORKFLOW
# --------------------------------------------------------------------------
def main():
    summary = {}

    # ---- 6.1 data ----
    raw, truth = simulate_data()
    raw.to_csv(DATA / "demand_raw.csv", index=False)
    clean, audit = clean_data(raw, truth)
    clean.to_csv(DATA / "demand_clean.csv", index=False)
    summary["raw_rows"], summary["clean_rows"] = len(raw), len(clean)
    summary["audit"] = audit
    data = build_features(clean)
    summary["model_rows"] = len(data)
    train_all = valid_rows(data[data.date < TEST_START])
    test = valid_rows(data[data.date >= TEST_START]).copy()
    summary["train_rows"], summary["test_rows"] = len(train_all), len(test)

    # ---- 6.2 exploratory analysis (pre-test data only, except the overview) ----
    stats = (clean.groupby("region").demand_filled
             .agg(["mean", "std", "min", "max"]).round(0))
    stats.to_csv(RES / "descriptive_stats.csv")

    fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    for ax, r in zip(axes, REGIONS):
        s = clean[clean.region == r].set_index("date").demand_filled
        ax.plot(s, color=BLUE, lw=0.6, alpha=0.45, label="Daily")
        ax.plot(s.rolling(28).mean(), color=INK, lw=1.6, label="28-day average")
        ax.axvspan(TEST_START, s.index.max(), color="#888888", alpha=0.10)
        ax.set_title(f"{r} DC (shipments per day; shaded = test period)")
    axes[0].legend(ncol=2, loc="upper left")
    month_axis(axes[-1], 4)
    save(fig, "01_demand_overview")

    eda = clean[(clean.date < TEST_START)].copy()
    eda["index"] = eda.demand_filled / eda.groupby("region").demand_filled.transform("mean")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    wk = eda.groupby(eda.date.dt.dayofweek)["index"].mean()
    axes[0].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wk, color=BLUE, width=0.65)
    axes[0].set_title("Weekly pattern (average = 1.0)")
    mo = eda.groupby(eda.date.dt.month)["index"].mean()
    axes[1].bar(range(1, 13), mo, color=BLUE, width=0.65)
    axes[1].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    axes[1].set_title("Monthly pattern (average = 1.0)")
    save(fig, "02_seasonality")
    summary["weekday_index"] = wk.round(3).tolist()
    summary["month_index"] = mo.round(3).tolist()

    ex = train_all.copy()
    ex["rel"] = ex.shipments / ex.roll_mean_28
    effects = {
        "Normal day": ex[(ex.promo == 0) & (ex.is_holiday == 0) & (ex.pre_diwali == 0)
                         & (ex.diwali_break == 0) & (ex.post_diwali == 0)],
        "Promotion": ex[(ex.promo == 1) & (ex.pre_diwali == 0)],
        "Pre-Diwali": ex[ex.pre_diwali == 1],
        "Holiday": ex[ex.is_holiday == 1],
        "Diwali break": ex[ex.diwali_break == 1]}
    eff = pd.Series({k: v.rel.mean() for k, v in effects.items()})
    summary["event_effects"] = eff.round(3).to_dict()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.barh(eff.index[::-1], eff.values[::-1], color=BLUE, height=0.65)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.axvline(1, color=MUTED, ls="--", lw=1)
    ax.set_xlim(0, eff.max() * 1.15)
    ax.set_title("Demand relative to the recent 28-day average, by day type")
    save(fig, "03_event_effects")

    fig, ax = plt.subplots(figsize=(9, 3.2))
    s = clean[clean.region == "North"].set_index("date")
    s = s.loc["2023-01-01":"2025-12-31"]
    ax.plot(s.demand_filled, color=BLUE, lw=0.8, label="Cleaned series")
    bad = s[s.is_anomaly]
    ax.scatter(bad.index, bad.shipments, color=ORANGE, s=36, zorder=3,
               label="Flagged anomaly (raw value)")
    miss = s[s.is_missing]
    ax.scatter(miss.index, miss.demand_filled, color=VIOLET, marker="D", s=22,
               zorder=3, label="Imputed missing value")
    ax.set_title("North DC: cleaning results")
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    ax.set_ylim(0, s.shipments.max() * 1.18)
    month_axis(ax, 4)
    save(fig, "04_cleaning")

    # ---- 6.3 feature relevance: correlation with the relative target ----
    groups = feature_groups()
    all_features = sum(groups.values(), [])
    corr = (ex[[c for c in all_features if not c.startswith("region_")]]
            .corrwith(ex.rel, method="spearman").sort_values(key=abs, ascending=False))
    corr.round(3).to_csv(RES / "correlations.csv", header=["spearman_with_relative_demand"])

    # ---- 6.4 model comparison and tuning by time-series cross-validation ----
    rows, best = [], {}
    for name, grid in PARAM_GRID.items():
        for relative in (False, True):
            trials = []
            for params in grid:
                sc, oof = cross_validate(data, name, params, all_features, relative)
                trials.append((sc["WAPE_%"].mean(), params, sc, oof))
            wape, params, sc, oof = min(trials, key=lambda x: x[0])
            rows.append({"Model": name, "Target": "Relative" if relative else "Level",
                         **sc.mean().to_dict(), "WAPE_std": sc["WAPE_%"].std(),
                         "Params": json.dumps(params), "Configs": len(grid)})
            if name not in best or wape < best[name]["wape"]:
                best[name] = {"wape": wape, "params": params,
                              "relative": relative, "oof": oof}
            print(f"CV {name:18s} relative={relative!s:5s} WAPE={wape:.2f}%")
    for label, col in (("Seasonal naive", "naive"),
                       ("4-week weekday average", "same_weekday_mean")):
        sc = pd.DataFrame([metrics(v.shipments, v[col]) for _, v in time_folds(data)])
        rows.append({"Model": label, "Target": "Level", **sc.mean().to_dict(),
                     "WAPE_std": sc["WAPE_%"].std(), "Params": "-", "Configs": 0})
    cv = pd.DataFrame(rows).sort_values("WAPE_%")
    cv.to_csv(RES / "cv_results.csv", index=False)
    champion = min(best, key=lambda k: best[k]["wape"])
    cfg = best[champion]
    summary["champion"] = champion
    summary["champion_params"] = cfg["params"]
    summary["champion_relative"] = cfg["relative"]

    # ---- 6.5 feature selection: remove one group at a time (CV only) ----
    base_sc, _ = cross_validate(data, champion, cfg["params"], all_features, cfg["relative"])
    ablation = [{"Removed group": "None (all features)", "Features": len(all_features),
                 "WAPE_%": base_sc["WAPE_%"].mean(), "Change": 0.0}]
    for gname, cols in groups.items():
        feats = [f for f in all_features if f not in cols]
        sc, _ = cross_validate(data, champion, cfg["params"], feats, cfg["relative"])
        w = sc["WAPE_%"].mean()
        ablation.append({"Removed group": gname, "Features": len(feats), "WAPE_%": w,
                         "Change": w - base_sc["WAPE_%"].mean()})
    abl = pd.DataFrame(ablation)
    abl.to_csv(RES / "ablation.csv", index=False)

    # Prune weak candidates and keep the smaller set only if CV does not worsen
    candidates = {"All features": all_features,
                  "Without fuel": [f for f in all_features if f != "fuel_lag"],
                  "Without fuel and rain": [f for f in all_features
                                            if f not in ("fuel_lag", "expected_rain")]}
    sel = []
    for label, feats in candidates.items():
        sc, oof = cross_validate(data, champion, cfg["params"], feats, cfg["relative"])
        sel.append((sc["WAPE_%"].mean(), len(feats), label, feats, oof))
    pd.DataFrame([(s[2], s[1], s[0]) for s in sel],
                 columns=["Feature set", "Features", "WAPE_%"]
                 ).to_csv(RES / "feature_sets.csv", index=False)
    best_w = min(s[0] for s in sel)
    chosen = min((s for s in sel if s[0] <= best_w + 0.02), key=lambda s: s[1])
    final_features, final_oof = chosen[3], chosen[4]
    summary["feature_set"] = chosen[2]
    summary["n_features"] = len(final_features)
    summary["final_cv_wape"] = chosen[0]

    # Permutation importance on the latest validation fold
    tr, val = list(time_folds(data))[-1]
    m = Forecaster(make_estimator(champion, cfg["params"], final_features),
                   final_features, cfg["relative"]).fit(tr)
    pi = permutation_importance(m.estimator, m.matrix(val), m.target(val), n_repeats=20,
                                random_state=SEED, scoring="neg_mean_absolute_error")
    imp = pd.Series(pi.importances_mean, index=final_features).sort_values(ascending=False)
    imp = 100 * imp / imp[imp > 0].sum()
    imp.round(2).to_csv(RES / "feature_importance.csv", header=["importance_share_%"])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    top = imp.head(12)[::-1]
    bars = ax.barh(top.index, top.values, color=BLUE, height=0.65)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax.set_xlim(0, top.max() * 1.15)
    ax.set_title("Permutation importance, top 12 (share of total, validation fold)")
    save(fig, "06_importance")

    order = cv.drop_duplicates("Model")[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.barh(order.Model, order["WAPE_%"], height=0.65,
                   color=[BLUE if m_ == champion else "#a9a9a9" for m_ in order.Model])
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_xlim(0, order["WAPE_%"].max() * 1.15)
    ax.set_title("Cross-validation WAPE, best setting per model (lower is better)")
    save(fig, "05_cv_comparison")

    # ---- 6.6 final evaluation on the held-out test period ----
    test_rows, preds = [], {}
    for name, c in best.items():
        feats = final_features if name == champion else all_features
        model = Forecaster(make_estimator(name, c["params"], feats),
                           feats, c["relative"]).fit(train_all)
        preds[name] = model.predict(test)
        test_rows.append({"Model": name, **metrics(test.shipments, preds[name])})
    for label, col in (("Seasonal naive", "naive"),
                       ("4-week weekday average", "same_weekday_mean")):
        preds[label] = test[col].to_numpy()
        test_rows.append({"Model": label, **metrics(test.shipments, preds[label])})
    test_tbl = pd.DataFrame(test_rows).sort_values("WAPE_%")
    test_tbl.to_csv(RES / "test_results.csv", index=False)
    test["pred"] = preds[champion]

    # Prediction interval and capacity buffer from OUT-OF-FOLD errors
    ratio = final_oof.shipments / final_oof.pred
    q10, q90 = ratio.quantile([0.10, 0.90])
    test["lo"], test["hi"] = test.pred * q10, test.pred * q90
    summary["interval_factors"] = [q10, q90]
    summary["interval_coverage_%"] = 100 * test.shipments.between(test.lo, test.hi).mean()
    cols = ["date", "region", "shipments", "naive", "pred", "lo", "hi"]
    test[cols].round(dict.fromkeys(cols[2:], 1)).to_csv(
        RES / "test_predictions.csv", index=False)

    seg = np.select(
        [(test.pre_diwali + test.diwali_break + test.post_diwali) > 0,
         test.is_holiday == 1, test.promo == 1],
        ["Diwali period", "Holiday", "Promotion"], "Normal day")
    breakdown = []
    for dim, key in (("Region", test.region), ("Day type", seg),
                     ("Month", test.date.dt.strftime("%m %b"))):
        for k, g in test.groupby(key):
            n_m = metrics(g.shipments, g.naive)
            breakdown.append({"Dimension": dim, "Segment": k, "Rows": len(g),
                              **metrics(g.shipments, g.pred),
                              "Naive_WAPE_%": n_m["WAPE_%"],
                              "Coverage_%": 100 * g.shipments.between(g.lo, g.hi).mean()})
    pd.DataFrame(breakdown).to_csv(RES / "breakdown.csv", index=False)

    # Actual vs predicted, all regions
    fig, axes = plt.subplots(4, 1, figsize=(9, 9.5), sharex=True)
    for ax, r in zip(axes, REGIONS):
        g = test[test.region == r].set_index("date").asfreq("D")
        ax.fill_between(g.index, g.lo.astype(float), g.hi.astype(float), color=BLUE,
                        alpha=0.15, lw=0, label="80% interval")
        ax.plot(g.shipments, color=INK, lw=1.0, label="Actual")
        ax.plot(g.pred, color=BLUE, lw=1.3, label="Forecast (14 days ahead)")
        ax.set_title(f"{r} DC")
    axes[0].legend(ncol=3, loc="upper left", fontsize=8)
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.15)
    month_axis(axes[-1])
    save(fig, "07_actual_vs_pred")

    # Festive-season zoom comparing champion with the benchmark
    g = test[test.region == "North"].set_index("date").loc["2025-09-15":"2025-11-15"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(g.shipments, color=INK, lw=1.6, label="Actual")
    ax.plot(g.pred, color=BLUE, lw=1.6, label=champion)
    ax.plot(g.naive, color=ORANGE, lw=1.4, ls="--", label="Seasonal naive")
    ax.axvline(DIWALI[-1], color=MUTED, lw=1, ls=":")
    ax.text(DIWALI[-1], ax.get_ylim()[1], " Diwali", va="top", color=MUTED)
    ax.set_title("North DC: festive season, 15 Sep - 15 Nov 2025")
    ax.legend(ncol=3, loc="lower left", fontsize=8)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    save(fig, "08_festive_zoom")

    # Diagnostics
    resid = test.shipments - test.pred
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    axes[0].scatter(test.pred, test.shipments, s=9, color=BLUE, alpha=0.5)
    lim = [0, max(test.pred.max(), test.shipments.max()) * 1.05]
    axes[0].plot(lim, lim, color=MUTED, ls="--", lw=1)
    axes[0].set(xlim=lim, ylim=lim, xlabel="Forecast", ylabel="Actual",
                title="Actual vs forecast")
    pct = 100 * resid / test.pred
    axes[1].hist(pct, bins=35, color=BLUE, edgecolor="white")
    axes[1].set(xlabel="(Actual - forecast) / forecast, %", title="Error distribution")
    daily = test.assign(p=pct).groupby("date").p.mean().asfreq("D")
    acf = [daily.autocorr(k) for k in range(1, 22)]
    axes[2].bar(range(1, 22), acf, color=BLUE, width=0.65)
    axes[2].set(xlabel="Lag (days)", title="Residual autocorrelation")
    save(fig, "09_residuals")
    summary["residual_pct_mean"] = pct.mean()
    summary["residual_pct_std"] = pct.std()
    summary["residual_acf_1_7_14"] = [acf[0], acf[6], acf[13]]

    # Interpretability: percentage effect of switching an event flag on
    if champion == "Ridge regression" and cfg["relative"]:
        fitted = Forecaster(make_estimator(champion, cfg["params"], final_features),
                            final_features, True).fit(train_all)
        prep = fitted.estimator.named_steps["prep"]
        coef = pd.Series(fitted.estimator.named_steps["model"].coef_,
                         index=prep.get_feature_names_out())
        scale = pd.Series(prep.named_transformers_["num"].scale_,
                          index=prep.transformers_[1][2])
        flags = ["promo", "is_month_end", "is_holiday", "diwali_break", "post_diwali"]
        effect = pd.Series({f: 100 * (np.exp(coef["num__" + f] / scale[f]) - 1)
                            for f in flags})
        effect.round(1).to_csv(RES / "estimated_effects.csv", header=["effect_%"])

    # ---- 6.7 robustness: horizon sensitivity and monthly retraining ----
    hz = []
    for h in (1, 7, 14, 28):
        dh = build_features(clean, h)
        gh = feature_groups(h)
        feats = [f for f in sum(gh.values(), [])
                 if not (f == "fuel_lag" and "fuel_lag" not in final_features)
                 and not (f == "expected_rain" and "expected_rain" not in final_features)]
        # common start date so that every horizon is scored on identical data
        dh = dh[dh.date >= data.date.min() + pd.Timedelta(days=14)]
        sc, _ = cross_validate(dh, champion, cfg["params"], feats, cfg["relative"])
        nv = np.mean([metrics(v.shipments, v.naive)["WAPE_%"] for _, v in time_folds(dh)])
        hz.append({"Horizon_days": h, "Model_WAPE_%": sc["WAPE_%"].mean(),
                   "Naive_WAPE_%": nv})
    hz = pd.DataFrame(hz)
    hz.to_csv(RES / "horizon.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for col, colr, lab in (("Model_WAPE_%", BLUE, champion),
                           ("Naive_WAPE_%", ORANGE, "Seasonal naive")):
        ax.plot(hz.Horizon_days, hz[col], marker="o", ms=7, lw=2, color=colr, label=lab)
        for x, y in zip(hz.Horizon_days, hz[col]):
            ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(hz.Horizon_days)
    ax.set_ylim(0, hz["Naive_WAPE_%"].max() * 1.25)
    ax.set(xlabel="Forecast horizon (days)", title="Cross-validation WAPE by horizon")
    ax.legend(loc="lower right")
    save(fig, "10_horizon")

    rolling = []
    for start in pd.date_range(TEST_START, "2025-12-01", freq="MS"):
        # only data observable at the forecast date is used for each refit
        tr = valid_rows(data[data.date <= start - pd.Timedelta(days=1)])
        te = test[(test.date >= start) & (test.date < start + pd.offsets.MonthBegin(1))]
        mdl = Forecaster(make_estimator(champion, cfg["params"], final_features),
                         final_features, cfg["relative"]).fit(tr)
        rolling.append(te[["shipments"]].assign(pred=mdl.predict(te)))
    rolling = pd.concat(rolling)
    summary["monthly_retrain"] = metrics(rolling.shipments, rolling.pred)

    # ---- 6.8 logistics decision: how much capacity to book ----
    q = UNDER_COST / (UNDER_COST + OVER_COST)      # newsvendor critical ratio
    naive_oof = pd.concat([v for _, v in time_folds(data)])
    plans = []
    for label, oof_ratio, point in (
            (champion, ratio, test.pred),
            ("Seasonal naive", naive_oof.shipments / naive_oof.naive, test.naive)):
        booked = np.ceil(point * oof_ratio.quantile(q) / TRUCK_CAPACITY)
        need = test.shipments / TRUCK_CAPACITY
        short = np.maximum(test.shipments - booked * TRUCK_CAPACITY, 0)
        spare = np.maximum(booked * TRUCK_CAPACITY - test.shipments, 0)
        plans.append({"Forecast used": label,
                      "Buffer_factor": oof_ratio.quantile(q),
                      "Truck_days_booked": booked.sum(),
                      "Truck_days_needed": need.sum(),
                      "Unserved_shipments": short.sum(),
                      "Idle_capacity_shipments": spare.sum(),
                      "Days_with_shortfall_%": 100 * (short > 0).mean(),
                      "Relative_cost": UNDER_COST * short.sum() + OVER_COST * spare.sum()})
    pd.DataFrame(plans).to_csv(RES / "capacity_plan.csv", index=False)

    with open(RES / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("\nTEST RESULTS\n", test_tbl.round(3).to_string(index=False))
    print("\nChampion:", champion, cfg["params"], "| feature set:", chosen[2])


if __name__ == "__main__":
    main()
