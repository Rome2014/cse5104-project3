"""Verify saved benchmark results against source rows. Uses the standard library."""
import csv
import json
from collections import defaultdict
from math import isclose, sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(path):
    with (ROOT / path).open(newline="") as f:
        return list(csv.DictReader(f))


def check_errors(predictions, model, report):
    errors = [float(r[model]) - int(r["cnt"]) for r in predictions]
    values = [sqrt(mean(x*x for x in errors)), mean(map(abs, errors)), mean(errors)]
    for metric, expected in zip(("rmse", "mae", "bias"), values):
        # XGBoost predictions in the CSV use the round-trip decimal for float32.
        assert isclose(expected, float(report[metric]), abs_tol=1e-5), (model, metric)


def verify_interactions(source, windows, cv, benchmark):
    out = read("results/interaction_predictions.csv")
    reports = read("results/interaction_scores.csv")
    variants = {"XGB additive", "XGB hour x workingday", "XGB unrestricted", "OLS additive", "OLS hour x workingday"}
    expected = sorted(t for t in source if "2012-01-01" <= t < "2012-10-01")
    assert [r["timestamp"] for r in out] == expected
    assert len(reports) == len(variants) * len(windows)
    assert {(r["model"], r["fold"]) for r in reports} == {(m, f) for m in variants for f in windows}
    for r in out:
        assert all(r[k] == source[r["timestamp"]][k] for k in ("cnt", "hr", "workingday"))
    for row in reports:
        model, fold = row["model"], row["fold"]
        left, right = windows[fold]
        chunk = [r for r in out if left <= r["timestamp"] < right]
        peak = [r for r in chunk if r["workingday"] == "1" and int(r["hr"]) in (7, 8, 9, 16, 17, 18)]
        assert all(r["fold"] == fold for r in chunk)
        assert sum(t < left for t in source) == int(row["train_n"])
        assert (len(chunk), len(peak)) == (int(row["val_n"]), int(row["peak_n"]))
        check_errors(chunk, model, row)
        expected_peak_mae = mean(abs(float(r[model]) - int(r["cnt"])) for r in peak)
        assert isclose(expected_peak_mae, float(row["peak_mae"]), abs_tol=1e-8)
        original_name = {"OLS additive": "Linear regression", "XGB unrestricted": "XGBoost"}.get(model)
        if original_name:
            config = next(r["config"] for r in benchmark if r["model"] == original_name)
            original, = [r for r in cv if (r["model"], r["fold"], r["config"]) == (original_name, fold, config)]
            assert isclose(float(row["rmse"]), float(original["rmse"]), abs_tol=1e-8)
    print(f"Verified 5 diagnostic variants on {len(out):,} validation hours and all 15 fold reports.")


def main():
    raw = read("data/hour.csv")
    setup = json.loads((ROOT / "results/setup.json").read_text())
    test = read("results/test_predictions.csv")
    benchmark = read("results/benchmark.csv")
    cv = read("results/cv_scores.csv")
    groups = read("results/test_segments.csv")
    assert len(raw) == setup["raw_rows"] == setup["retained_rows"] == 17379
    source = {f"{r['dteday']} {int(r['hr']):02d}:00:00": r for r in raw}
    assert len(source) == len(raw)
    assert [r["timestamp"] for r in test] == sorted(s for s in source if s >= "2012-10-01")
    assert len(test) == setup["test_rows"] == 2168
    peak, other = [], []
    for r in test:
        original = source[r["timestamp"]]
        assert all(original[k] == r[k] for k in ("hr", "workingday", "weathersit", "cnt"))
        hour = int(original["hr"])
        is_peak = original["workingday"] == "1" and (7 <= hour <= 9 or 16 <= hour <= 18)
        (peak if is_peak else other).append(r)
    assert len(cv) == 45
    windows = {"2012Q1": ("2012-01-01", "2012-04-01"), "2012Q2": ("2012-04-01", "2012-07-01"),
               "2012Q3": ("2012-07-01", "2012-10-01")}
    for fold, (left, right) in windows.items():
        n_train = sum(t < left for t in source)
        n_val = sum(left <= t < right for t in source)
        rows = [r for r in cv if r["fold"] == fold]
        assert len(rows) == 15 and len({(r["model"], r["config"]) for r in rows}) == 15
        assert all((int(r["train_n"]), int(r["validation_n"])) == (n_train, n_val) for r in rows)
    for b in benchmark:
        name = b["model"]
        choices = defaultdict(list)
        for r in cv:
            if r["model"] == name:
                choices[r["config"]].append(float(r["rmse"]))
        assert all(len(scores) == 3 for scores in choices.values())
        best = min(choices, key=lambda c: mean(choices[c]))
        assert b["config"] == best and isclose(mean(choices[best]), float(b["cv_rmse"]))
        check_errors(test, name, b)
        for label, subset in [("Working-day peaks", peak), ("Other hours", other)]:
            row, = [r for r in groups if r["model"] == name and r["segment"] == label]
            assert int(row["n"]) == len(subset)
            check_errors(subset, name, row)
    baseline = min((r for r in benchmark if r["model"] != "XGBoost"), key=lambda r: float(r["cv_rmse"]))["model"]
    assert baseline == setup["comparison_baseline"]
    def miss(r):
        return abs(float(r["XGBoost"]) - int(r["cnt"]))
    def gain(r):
        return abs(float(r[baseline]) - int(r["cnt"])) - miss(r)
    top = sorted(test, key=gain, reverse=True)[:2] + sorted(test, key=miss, reverse=True)[:3]
    cases = read("results/cases.csv")
    assert [r["timestamp"] for r in cases] == [r["timestamp"] for r in top]
    assert len(benchmark) == 4 and len(groups) == 8
    verify_interactions(source, windows, cv, benchmark)
    print(f"Verified {len(cv)} fold scores' selection and split counts, {len(test)} test hours, "
          f"4 model summaries, 8 subgroup summaries and 5 ranked cases.")


if __name__ == "__main__":
    main()
