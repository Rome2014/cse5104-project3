"""Post-hoc interaction experiments on the three original development folds."""
import json

import experiment as exp
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

ADDITIVE = "XGB additive"
PAIR = "XGB hour x workingday"
FULL = "XGB unrestricted"
LINEAR = "OLS additive"
LINEAR_PAIR = "OLS hour x workingday"


def encoded_groups(preprocessor):
    """Map all one-hot columns of each raw field back to a single group."""
    groups = {}
    start = 0
    for field, levels in zip(exp.CATEGORIES, preprocessor.named_transformers_["calendar_weather"].categories_):
        groups[field] = list(range(start, start + len(levels)))
        start += len(levels)
    for i, field in enumerate(exp.NUMERIC, start):
        groups[field] = [i]
    assert sum(map(len, groups.values())) == len(preprocessor.get_feature_names_out())
    return groups


def check_paths(node, allowed, used=frozenset()):
    """Every split on a root-to-leaf path must belong to one permitted group."""
    if "leaf" in node:
        return
    used = used | {int(node["split"].removeprefix("f"))}
    if not any(used <= group for group in allowed):
        raise ValueError(f"Unexpected feature interaction along path: {used}")
    for child in node["children"]:
        check_paths(child, allowed, used)


def linear_inputs(matrix, frame, hour_cols):
    # Adding hour dummies times the workday flag lets workdays have their own hourly profile.
    interactions = matrix[:, hour_cols] * frame.workingday.to_numpy()[:, None]
    return np.column_stack((matrix, interactions))


def run(dev, cv):
    if dev.index.max() >= exp.QUARTERS[-1]:
        raise ValueError("Diagnostics require development rows only")
    xgb_scores = cv[cv.model == exp.NOVEL]
    selected = xgb_scores.groupby("config").rmse.mean().idxmin()
    params = json.loads(selected)
    scores, predictions = [], []
    for left, right in zip(exp.QUARTERS[:-1], exp.QUARTERS[1:]):
        train = dev.loc[dev.index < left]
        val = dev.loc[(dev.index >= left) & (dev.index < right)]
        fold = str(left.to_period("Q"))
        transform = exp.model_pipeline(exp.NOVEL, params).steps[0][1]
        x = transform.fit_transform(train[exp.FEATURES])
        xv = transform.transform(val[exp.FEATURES])
        groups = encoded_groups(transform)
        pair_group = [indices for field, indices in groups.items() if field not in ("hr", "workingday")]
        pair_group.append(groups["hr"] + groups["workingday"])
        frame = val[["cnt", "hr", "workingday"]].copy()
        frame["fold"] = fold
        for model, allowed in [(ADDITIVE, list(groups.values())), (PAIR, pair_group), (FULL, None)]:
            estimator = exp.model_pipeline(exp.NOVEL, params).steps[-1][1]
            if allowed:
                estimator.set_params(interaction_constraints=json.dumps(allowed))
            estimator.fit(x, train.cnt)
            if allowed:
                allowed_sets = [set(group) for group in allowed]
                for tree in estimator.get_booster().get_dump(dump_format="json"):
                    check_paths(json.loads(tree), allowed_sets)
            frame[model] = estimator.predict(xv).astype(float)
        frame[LINEAR] = LinearRegression().fit(x, train.cnt).predict(xv)
        ols = LinearRegression().fit(linear_inputs(x, train, groups["hr"]), train.cnt)
        frame[LINEAR_PAIR] = ols.predict(linear_inputs(xv, val, groups["hr"]))
        peaks = exp.peak_mask(val)
        for model in (ADDITIVE, PAIR, FULL, LINEAR, LINEAR_PAIR):
            metrics = exp.errors(frame.cnt, frame[model])
            peak = exp.errors(frame.cnt[peaks], frame.loc[peaks, model])
            scores.append(dict(fold=fold, model=model, train_n=len(train), val_n=len(val),
                               peak_n=int(peaks.sum()), **metrics, peak_mae=peak["mae"]))
            if model in (FULL, LINEAR):
                name, config = (exp.NOVEL, selected) if model == FULL else (exp.BASELINES[0], "{}")
                original = cv[(cv.model == name) & (cv.config == config) & (cv.fold == fold)].iloc[0]
                np.testing.assert_allclose(metrics["rmse"], original.rmse, rtol=1e-10)
        predictions.append(frame)
    return pd.DataFrame(scores), pd.concat(predictions)


def main():
    dev, _, _ = exp.load_data()
    cv = pd.read_csv(exp.RESULTS / "cv_scores.csv")
    with threadpool_limits(limits=1):
        scores, predictions = run(dev, cv)
    scores.to_csv(exp.RESULTS / "interaction_scores.csv", index=False)
    predictions.to_csv(exp.RESULTS / "interaction_predictions.csv")
    print(scores.pivot(index="model", columns="fold", values="rmse").round(2))
    print(scores.groupby("model")[["rmse", "peak_mae"]].mean().round(2))
    print("08:00 validation observations by working-day flag")
    print(predictions[predictions.hr == 8].groupby("workingday").cnt.agg(["size", "mean"]).round(1))


if __name__ == "__main__":
    main()
