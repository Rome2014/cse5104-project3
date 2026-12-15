# Hourly Capital Bikeshare demand

CSE 5104 Project 3, Parts B and C. Given the hour, calendar and observed weather in Washington, DC, how accurately can XGBoost estimate total systemwide rentals per hour?

## Reproduce the experiment

From this repository directory, use Python 3.13 (tested with 3.13.15 on Apple Silicon). The hourly CSV is included. Training and evaluation run locally.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python interpretability.py
python verify_results.py
python make_card.py
```

On macOS, XGBoost needs the OpenMP runtime. If the loader reports a missing `libomp.dylib`, install Homebrew's `libomp` or use the copy shipped with the pinned Apple Silicon scikit-learn wheel. The local run used the latter. With the virtual environment activated, set this before running Python or launching Jupyter:

```sh
export DYLD_FALLBACK_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.13/site-packages/sklearn/.dylibs${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
```

For an interactive run, open `part_b.ipynb` in Jupyter with the same environment as its kernel and run all cells in order. If needed, install the optional notebook interface with `python -m pip install jupyterlab ipykernel` and launch `python -m jupyterlab` from this directory. The notebook and CLI share `experiment.py` and write the same tables. The final notebook cell runs the interaction diagnostics. After either workflow, `python make_card.py` rebuilds `output/pdf/experiment_card.pdf`. Re-running replaces the generated tables. Timings vary with machine load.

## Data and protocol

The source is the UCI Bike Sharing Dataset by Hadi Fanaee-T. The original field guide is in `data/Readme.txt`. To restore the data, extract `hour.csv` from the archive into `data/`. SHA-256 for the supplied CSV is `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`. [UCI dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) · [Download ZIP](https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip) · [Fanaee-T and Gama (2013)](https://doi.org/10.1007/s13748-013-0040-3)

The target is `cnt`. The input list excludes `casual` and `registered`, which add up to the target, as well as the row ID and the daily aggregates. Time is reconstructed from date and hour. All 17,379 observations are retained. The calendar has 165 unrecorded hours. Each fit learns its one-hot categories and continuous-feature scaling from its own training window. Unseen categories encode as zeros in their corresponding feature block. Final fits have 62 columns from 13 inputs.

| Window | Training hours | Evaluation hours |
| --- | ---: | ---: |
| Validate Jan-Mar 2012 | 8,645 | 2,176 |
| Validate Apr-Jun 2012 | 10,821 | 2,182 |
| Validate Jul-Sep 2012 | 13,003 | 2,208 |
| Final test Oct-Dec 2012 | 15,211 | 2,168 |

Each training window starts in January 2011 and ends immediately before its evaluation quarter. The three validation quarters select the lowest unweighted mean RMSE for each model and the baseline for case comparisons. The grid includes ordinary least squares, tree depths 4/8/12, neighbor counts 5/15/35, and eight XGBoost combinations (depth 3/6, learning rate 0.05/0.1, 200/500 trees). Models produce raw continuous estimates. The final test enters reporting only after all configurations are locked.

The final fit and prediction timers include preprocessing. Fit time measures one complete fit on the development data. Batch inference is the median of five timed predictions over the whole test quarter on one CPU thread. All errors use the first of the five identical prediction vectors. Working-day peaks include 07:00-09:00 and 16:00-18:00 inclusive. Bias is prediction minus observation, in rentals per hour.

## Interpreting the hourly demand pattern

The follow-up experiment uses only Q1-Q3 development folds. It fixes XGBoost at the configuration selected in the original cross-validation and changes which raw inputs can appear together along a tree path. One-hot indicators for a raw input stay together. The three settings allow main effects only, the hour-by-working-day interaction alone, or unrestricted interactions. The script inspects every restricted tree path and checks the unrestricted fold RMSEs against the original saved scores. A second comparison adds hour indicators multiplied by working-day status to ordinary least squares. Each fold refits the encoder and scaler using only earlier observations.

Part B reports the full interaction comparison and an unweighted mean across the three quarterly RMSEs. Peak MAE uses the same quarterly weighting. The 08:00 and noon examples use observed counts pooled across validation hours. These post-hoc comparisons describe predictive contributions for these folds and fixed settings. Correlated calendar variables and the observational design limit causal interpretation.

The Part C takeaways describe post-hoc slices of the saved test predictions. Each compares XGBoost with the baseline having the lowest overall test RMSE. The working-day morning comparison at 07:00-09:00 uses holiday flags for the previous and next calendar dates, excluding dates with an unobserved neighbor. The midday comparison covers 11:00-14:00 on non-working days. All endpoints are inclusive.

## Where to find the evidence

| File | Contents |
| --- | --- |
| `results/setup.json` | Source hash, dates, row counts, model inputs, encoded columns, seed, software versions and platform |
| `results/cv_scores.csv`, `results/cv_segments.csv` | All 45 configuration-fold scores and subgroup scores for each selected configuration |
| `results/benchmark.csv` | Winning configurations, mean validation RMSE, separate tuning time, final errors and runtimes |
| `results/test_predictions.csv`, `results/test_segments.csv` | Four predictions for each held-out hour, observed counts and peak/other errors |
| `results/interaction_scores.csv`, `results/interaction_predictions.csv` | Fold scores for five diagnostic variants and their predictions on each development validation hour |
| `results/cases.csv` | Two largest improvements over the validation-selected baseline and three largest XGBoost errors |
| `output/pdf/experiment_card.pdf` | One-page Part C submission |

`verify_results.py` uses the standard library to independently match test rows to the source, check chronological fold sizes and selections, recompute test and subgroup metrics, and check the ranked cases.


## AI Disclosure

We used OpenAI Codex to assist with project file organization, code implementation, debugging, and documentation. We reviewed the generated code, ran the experiments, and verified the results ourselves.
