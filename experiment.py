"""Estimate hourly, systemwide Capital Bikeshare rentals with observed weather."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

# Set limits before importing native numerical libraries (including Apple's BLAS).
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/hour.csv"
RESULTS = ROOT / "results"
SEED = 42
CATEGORIES = ["hr", "weekday", "workingday", "holiday", "season", "yr", "mnth", "weathersit"]
NUMERIC = ["temp", "atemp", "hum", "windspeed", "days_since_start"]
FEATURES = CATEGORIES + NUMERIC
QUARTERS = pd.to_datetime(["2012-01-01", "2012-04-01", "2012-07-01", "2012-10-01"])
PEAK_HOURS = [7, 8, 9, 16, 17, 18]
BASELINES = ["Linear regression", "Decision tree", "k-nearest neighbors"]
NOVEL = "XGBoost"
WEATHER = {1: "clear/partly cloudy", 2: "mist/cloudy",
           3: "light rain/snow", 4: "heavy precipitation/fog"}


# 1. Data preprocessing
def load_data(path=DATA):
    df = pd.read_csv(path, parse_dates=["dteday"])
    n_raw = len(df)
    if df.isna().any().any() or not np.isfinite(df.drop(columns="dteday")).all().all():
        raise ValueError("Missing or nonfinite source value")
    bounds = {"hr": (0, 23), "season": (1, 4), "mnth": (1, 12), "weekday": (0, 6),
              "weathersit": (1, 4), **dict.fromkeys(["holiday", "workingday", "yr"], (0, 1))}
    for col, (lo, hi) in bounds.items():
        if not (df[col].between(lo, hi) & df[col].mod(1).eq(0)).all():
            raise ValueError(f"Invalid category in {col}")
    if not df[NUMERIC[:-1]].apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError("Normalized weather outside [0, 1]")
    counts = df[["cnt", "casual", "registered"]]
    if (counts.lt(0) | counts.mod(1).ne(0)).any().any() or not df.cnt.eq(df.casual + df.registered).all():
        raise ValueError("Invalid rental count or inconsistent component sum")
    stamp = df.dteday + pd.to_timedelta(df.hr, unit="h")
    if stamp.duplicated().any() or df.instant.duplicated().any():
        raise ValueError("Duplicate timestamp or record identifier")
    df = df.set_index(stamp.rename("timestamp")).sort_index()
    df["days_since_start"] = (df.dteday - pd.Timestamp("2011-01-01")).dt.days
    calendar = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")
    if len(df.index.difference(calendar)):
        raise ValueError("Timestamp outside the study period")
    dev, test = df.loc[df.index < QUARTERS[-1]], df.loc[df.index >= QUARTERS[-1]]
    audit = dict(raw_rows=n_raw, retained_rows=len(df), missing_hours=len(calendar.difference(df.index)),
                 duplicate_hours=0, first_hour=str(df.index.min()), last_hour=str(df.index.max()),
                 development_rows=len(dev), test_rows=len(test), inputs=FEATURES,
                 source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    return dev, test, audit


def model_pipeline(name, params):
    models = {"Linear regression": LinearRegression(), "Decision tree": DecisionTreeRegressor(random_state=SEED),
              "k-nearest neighbors": KNeighborsRegressor(algorithm="brute", n_jobs=1),
              NOVEL: XGBRegressor(objective="reg:squarederror", tree_method="hist", n_jobs=1, random_state=SEED)}
    encode = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    # Keep the full one-hot block so any pair of categories is equidistant for k-NN.
    transform = ColumnTransformer([("calendar_weather", encode, CATEGORIES),
                                   ("continuous", StandardScaler(), NUMERIC)])
    return make_pipeline(transform, models[name].set_params(**params))


def errors(actual, prediction):
    residual = np.asarray(prediction, dtype=float) - np.asarray(actual, dtype=float)
    return dict(rmse=float(np.sqrt(np.mean(residual ** 2))), mae=float(np.abs(residual).mean()),
                bias=float(residual.mean()))


def peak_mask(frame):
    return frame.workingday.eq(1) & frame.hr.isin(PEAK_HOURS)


def group_errors(frame, prediction):
    peak = peak_mask(frame)
    return [dict(segment=label, n=int(mask.sum()), **errors(frame.cnt[mask], prediction[mask]))
            for label, mask in [("Working-day peaks", peak), ("Other hours", ~peak)]]


def tune(dev, name, grid):
    """Minimize the unweighted mean of three quarterly RMSEs, using only past rows."""
    start = perf_counter()
    rows, segments = [], []
    for params in ParameterGrid(grid):
        config = json.dumps(params, sort_keys=True)
        for left, right in zip(QUARTERS[:-1], QUARTERS[1:]):
            train = dev.loc[dev.index < left]
            val = dev.loc[(dev.index >= left) & (dev.index < right)]
            model = model_pipeline(name, params)
            model.fit(train[FEATURES], train.cnt)
            pred = model.predict(val[FEATURES])
            fold = left.to_period("Q").strftime("%YQ%q")
            rows.append(dict(model=name, config=config, fold=fold, train_n=len(train),
                             validation_n=len(val), **errors(val.cnt, pred)))
            segments.extend(dict(model=name, config=config, fold=fold, **g) for g in group_errors(val, pred))
    scores = pd.DataFrame(rows)
    means = scores.groupby("config").rmse.mean()
    best = means.idxmin()
    return dict(name=name, params=json.loads(best), cv_rmse=float(means[best]), tuning_seconds=perf_counter()-start,
                scores=scores, segments=pd.DataFrame([s for s in segments if s["config"] == best]))


# 2. Baseline evaluation
def tune_baselines(dev):
    grids = [{}, {"max_depth": [4, 8, 12]}, {"n_neighbors": [5, 15, 35]}]
    with threadpool_limits(limits=1):
        return [tune(dev, name, grid) for name, grid in zip(BASELINES, grids)]


# 3. Novel technique fitting
def tune_boosting(dev):
    with threadpool_limits(limits=1):
        return tune(dev, NOVEL, {"max_depth": [3, 6], "learning_rate": [0.05, 0.1], "n_estimators": [200, 500]})


def evaluate(dev, test, audit, selections, output=RESULTS):
    """Lock all selections before final fits. Score one prediction vector per model."""
    baseline = min((s for s in selections if s["name"] in BASELINES), key=lambda s: s["cv_rmse"])["name"]
    preds = test[["hr", "workingday", "weathersit", "temp", "hum", "windspeed", "cnt"]].copy()
    preds["weather"] = preds.weathersit.map(WEATHER)
    metrics = []
    train_x, test_x = dev[FEATURES], test[FEATURES]
    encoded = None
    with threadpool_limits(limits=1):
        for s in selections:
            name = s["name"]
            estimator = model_pipeline(name, s["params"])
            start = perf_counter()
            estimator.fit(train_x, dev.cnt)
            fit_seconds = perf_counter() - start
            columns = estimator.steps[0][1].get_feature_names_out().tolist()
            if encoded is not None and encoded != columns:
                raise ValueError("Inconsistent final feature columns")
            encoded = columns
            times = []
            for repeat in range(5):
                start = perf_counter()
                current = estimator.predict(test_x)
                times.append((perf_counter() - start) * 1000)
                if repeat == 0:
                    pred = current.copy()
                else:
                    np.testing.assert_array_equal(current, pred)
            preds[name] = pred
            metrics.append(dict(model=name, config=json.dumps(s["params"], sort_keys=True),
                                cv_rmse=s["cv_rmse"], tuning_seconds=s["tuning_seconds"],
                                fit_seconds=fit_seconds, batch_ms=float(np.median(times)), **errors(test.cnt, pred)))
    summary = {**audit, "encoded_features": encoded, "comparison_baseline": baseline, "seed": SEED,
               "threads": 1, "platform": platform.platform(), "python": platform.python_version(),
               "versions": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "threadpoolctl")}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "setup.json").write_text(json.dumps(summary, indent=2) + "\n")
    table = pd.DataFrame(metrics)
    table.to_csv(output / "benchmark.csv", index=False)
    preds.to_csv(output / "test_predictions.csv")
    pd.concat([s["scores"] for s in selections]).to_csv(output / "cv_scores.csv", index=False)
    pd.concat([s["segments"] for s in selections]).to_csv(output / "cv_segments.csv", index=False)
    return baseline, table, preds


# 4. Error or failure-mode inspection
def inspect_errors(preds, baseline, output=RESULTS):
    groups = pd.DataFrame([dict(model=m, **g) for m in [*BASELINES, NOVEL] for g in group_errors(preds, preds[m])])
    groups.to_csv(output / "test_segments.csv", index=False)
    cases = preds[["cnt", "weather", "workingday", baseline, NOVEL]].copy()
    cases["xgb_absolute_error"] = (cases[NOVEL] - cases.cnt).abs()
    cases["absolute_error_reduction"] = (cases[baseline] - cases.cnt).abs() - cases.xgb_absolute_error
    gains = cases.nlargest(2, "absolute_error_reduction")
    failures = cases.nlargest(3, "xgb_absolute_error")
    examples = pd.concat([gains.assign(selection="largest gain"), failures.assign(selection="largest XGB error")])
    examples.to_csv(output / "cases.csv")
    return groups, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    dev, test, audit = load_data(args.data)
    print("Data preprocessing", json.dumps(audit, indent=2))
    selections = tune_baselines(dev) + [tune_boosting(dev)]
    baseline, table, preds = evaluate(dev, test, audit, selections, args.output)
    print(table.round(3).to_string(index=False))
    groups, examples = inspect_errors(preds, baseline, args.output)
    print(groups.round(2).to_string(index=False))
    print(examples.round(1).to_string())


if __name__ == "__main__":
    main()
