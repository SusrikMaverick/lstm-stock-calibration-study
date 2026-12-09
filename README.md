# Does an LSTM's confidence survive a market-regime shift? (CSE 598, Group 6)

Group 6: Rahul Burjanroppa, Darlene La Mere, Aditya Pise, Brandon Tubman, Rick Mukherjee

We adapt an open-source LSTM stock model (originally price regression, from
[034adarsh/Stock-Price-Prediction-Using-LSTM](https://github.com/034adarsh/Stock-Price-Prediction-Using-LSTM))
into a next-day **direction classifier** on SPY, freeze it after training on 2013-2015, and ask:
**when the market regime changes, does the model's stated confidence stay trustworthy?**
We measure accuracy and calibration separately, against base-rate baselines.

## Main findings

1. **No model variant beats the base rate.** Accuracy tracks each regime's share of up days
   (29% in the COVID crash to 67% in the recovery). The small LSTM collapses to a near-constant
   prediction ("up" with returns input; "down" with raw-price input after 2017).
2. **The original pipeline feeds the model out-of-range inputs.** Raw closes were scaled with a
   MinMax scaler fit on 2013-2015 ($145.55 to $213.50). 96.7% of 2017 input values and 100% of every
   later regime fall outside that range, including the 2017 "reference" regime.
3. **Confidence inflates when the input scale shifts, while accuracy stays near chance.** This
   holds for the original 4-layer relu architecture. With raw-price input, mean confidence is
   0.81-1.00 in every regime after 2017 and high-confidence predictions are right only about
   half the time. With returns input, confidence stays moderate in ordinary regimes but reaches
   0.99 in the 2020 recovery and 0.79 in 2022, when input volatility is far above the training scale.
4. **Low ECE is not evidence of calibration.** For near-constant predictors, ECE is just the gap
   between the model's constant confidence and the regime's up-day share. Temperature scaling
   fit on 2016 does not fix this: it leaves the small models unchanged or worse, and for the
   original architecture it lowers ECE mostly by flattening predictions toward 50% (the fitted
   temperature hit its search bound).

Caveats are listed under [Limitations](#limitations). This is a calibration study, not a
profitability claim.

## Repository layout

| Path | What it is |
|---|---|
| `calibration_pipeline.py` | The full experiment (data, splits, models, metrics, figures). |
| `data/spy_2013_2022.csv` | SPY daily Date/High/Low/Close, 2013-01-02 to 2022-12-30 (Yahoo Finance via yfinance, unadjusted close). Lets you run without network access. |
| `results/small_arch/` | Outputs for the small LSTM arms (5 seeds). |
| `results/original_arch/` | Outputs for the original-architecture arms (3 seeds). |
| `LSTM_model.ipynb` | The original adapted notebook (single seed, raw-price input). Kept for provenance; `calibration_pipeline.py` supersedes it. |
| `lstm_direction_model.keras`, `close_price_scaler.pkl` | The model and scaler saved by that notebook. |

Each results folder contains `regime_stats.csv`, `results_by_regime.csv` and `reliability_diagrams.png`.

## Reproduce

```bash
pip install -r requirements.txt

# small LSTM, raw-price vs returns input (5 seeds)
python calibration_pipeline.py --csv data/spy_2013_2022.csv --seeds 5 --out results/small_arch

# original 4-layer relu architecture, raw-price vs returns input (3 seeds)
python calibration_pipeline.py --csv data/spy_2013_2022.csv --arms level_orig returns_orig --seeds 3 --out results/original_arch
```

Drop `--csv ...` to download SPY with yfinance instead. Tested with Python 3.13, TensorFlow 2.21,
Keras 3.15, NumPy 2.5, pandas 3.0, scikit-learn 1.9, SciPy 1.18. Exact numbers can differ slightly
across TensorFlow versions and hardware. In our CPU-only sandbox the first command took about 5 minutes and the second
about 10 minutes; laptops vary.

## Plot the results

`plot_results.py` draws summary graphs of the results below. It trains nothing and does not need
TensorFlow, only matplotlib (3.7 or newer), pandas and NumPy.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install "matplotlib>=3.7" pandas

python plot_results.py
```

Run it from the repository root. It reads `spy.csv` and `outputs/regime_stats.csv` and writes
eight PNGs to `figures/`:

| File | What it shows |
|---|---|
| `regime_timeline.png` | SPY close 2013-2022 with the train, validation and calibration periods, the six evaluation regimes, and the MinMax scaler's fit range. |
| `regime_characteristics.png` | Annualized volatility, total return, max drawdown and up-day share per regime. |
| `accuracy_vs_base_rate.png` | Accuracy of each arm per regime against the always-up and always-down baselines. |
| `confidence_vs_accuracy.png` | Mean confidence against accuracy per regime, one panel per arm. |
| `high_confidence_share.png` | Share of days with confidence >= 0.80 per regime. |
| `ece_temperature_scaling.png` | ECE before and after temperature scaling, one panel per arm. |
| `pred_up_share.png` | Share of days predicted "up" per arm against the actual up-day share. |
| `results_chart.png` | Mean confidence and accuracy for the two original-architecture arms, with a 50% line. |

Options: `--out DIR` changes the output folder, `--prices CSV` and `--stats CSV` point to different
input files.

The per-arm model metrics are not read from a results file. They are copied into the script from
the tables under [Results](#results), so update them there if you rerun the experiments.

## Design

**Chronological split.** Train 2013-2015. Calibration and early stopping 2016. Evaluation on six
regimes: 2017 Quiet Bull (reference), 2018 Choppy, 2019 Strong Bull, 2020 COVID Crash
(2020-02-19 to 2020-03-23, N=24), 2020 High-Vol Recovery (2020-03-24 to 2020-09-02), 2022 Volatile Bear.
Scaling parameters are fit on training data only; the model is frozen before evaluation.

**Arms.** `level` = raw close scaled by a MinMax scaler fit on 2013-2015 (the original pipeline).
`returns` = daily log return standardized with training mean/std. The `_orig` suffix means the
original notebook architecture (4 stacked relu LSTMs, 50 epochs, no early stopping) instead of a
small single-layer LSTM(32) with early stopping.

**Metrics.** Directional accuracy; ECE with 5 bins on confidence in the chosen class
(`max(p, 1-p)`); Brier score; mean confidence minus accuracy; share of days with confidence >= 0.80
and the error rate on those days; share of days predicted "up". Baselines: always-up (equals the
up-day share), training-majority class, and a 100/200-day moving-average crossover (signal lagged
one day). 95% intervals use a moving-block bootstrap over days, averaged across training seeds.
Temperature scaling (Guo et al. 2017) is fit on the 2016 calibration year only.
Regime differences are checked with annualized volatility, daily range, drawdown, up-day share and
a Levene test on return variance against 2017.

## Results

### Regimes

| Regime | N | Ann. vol | Return | Daily range | Max drawdown | Up share |
|---|---|---|---|---|---|---|
| 2017 Quiet Bull (ref) | 251 | 6.8% | +18.5% | 0.53% | -3.0% | 56.2% |
| 2018 Choppy / Near Flat | 251 | 17.2% | -7.0% | 1.23% | -20.2% | 52.6% |
| 2019 Strong Bull | 252 | 12.6% | +28.7% | 0.87% | -6.6% | 59.1% |
| 2020 COVID Crash | 24 | 76.6% | -34.1% | 4.71% | -34.1% | 29.2% |
| 2020 High-Vol Recovery | 114 | 29.2% | +47.1% | 1.83% | -7.2% | 66.7% |
| 2022 Volatile Bear | 251 | 24.3% | -19.9% | 1.84% | -25.4% | 43.0% |

All five later regimes differ from 2017 in return variance (Levene p < 1e-9).

### Small LSTM (5 seeds)

**`level`**

| Regime | N | up share | acc | conf | >=80% | ECE | ECE (T) | pred up |
|---|---|---|---|---|---|---|---|---|
| 2017 Quiet Bull (ref) | 251 | 56.2% | 46.1% | 0.53 | 0% | 0.065 | 0.083 | 30% |
| 2018 Choppy / Near Flat | 251 | 52.6% | 47.4% | 0.56 | 0% | 0.085 | 0.127 | 0% |
| 2019 Strong Bull | 252 | 59.1% | 40.9% | 0.57 | 0% | 0.163 | 0.212 | 0% |
| 2020 COVID Crash | 24 | 29.2% | 70.8% | 0.59 | 0% | 0.133 | 0.091 | 0% |
| 2020 High-Vol Recovery | 114 | 66.7% | 33.3% | 0.58 | 0% | 0.246 | 0.300 | 0% |
| 2022 Volatile Bear | 251 | 43.0% | 57.0% | 0.63 | 0% | 0.065 | 0.152 | 0% |

**`returns`**

| Regime | N | up share | acc | conf | >=80% | ECE | ECE (T) | pred up |
|---|---|---|---|---|---|---|---|---|
| 2017 Quiet Bull (ref) | 251 | 56.2% | 56.2% | 0.53 | 0% | 0.034 | 0.035 | 100% |
| 2018 Choppy / Near Flat | 251 | 52.6% | 52.7% | 0.54 | 0% | 0.019 | 0.019 | 100% |
| 2019 Strong Bull | 252 | 59.1% | 59.3% | 0.53 | 0% | 0.061 | 0.061 | 100% |
| 2020 COVID Crash | 24 | 29.2% | 30.0% | 0.60 | 0% | 0.307 | 0.304 | 99% |
| 2020 High-Vol Recovery | 114 | 66.7% | 66.5% | 0.54 | 0% | 0.137 | 0.132 | 99% |
| 2022 Volatile Bear | 251 | 43.0% | 43.4% | 0.56 | 0% | 0.129 | 0.129 | 99% |

### Original architecture (3 seeds)

**`level_orig`**

| Regime | N | up share | acc | conf | >=80% | ECE | ECE (T) | pred up |
|---|---|---|---|---|---|---|---|---|
| 2017 Quiet Bull (ref) | 251 | 56.2% | 47.9% | 0.59 | 3% | 0.129 | 0.078 | 33% |
| 2018 Choppy / Near Flat | 251 | 52.6% | 50.6% | 0.81 | 59% | 0.328 | 0.298 | 50% |
| 2019 Strong Bull | 252 | 59.1% | 49.5% | 0.84 | 66% | 0.344 | 0.324 | 39% |
| 2020 COVID Crash | 24 | 29.2% | 55.6% | 0.84 | 67% | 0.408 | 0.386 | 35% |
| 2020 High-Vol Recovery | 114 | 66.7% | 46.8% | 0.84 | 67% | 0.372 | 0.354 | 44% |
| 2022 Volatile Bear | 251 | 43.0% | 50.6% | 1.00 | 100% | 0.495 | 0.474 | 46% |

**`returns_orig`**

| Regime | N | up share | acc | conf | >=80% | ECE | ECE (T) | pred up |
|---|---|---|---|---|---|---|---|---|
| 2017 Quiet Bull (ref) | 251 | 56.2% | 45.0% | 0.53 | 0% | 0.084 | 0.053 | 17% |
| 2018 Choppy / Near Flat | 251 | 52.6% | 48.2% | 0.58 | 3% | 0.101 | 0.026 | 51% |
| 2019 Strong Bull | 252 | 59.1% | 50.0% | 0.63 | 16% | 0.131 | 0.031 | 47% |
| 2020 COVID Crash | 24 | 29.2% | 50.0% | 0.63 | 7% | 0.174 | 0.032 | 62% |
| 2020 High-Vol Recovery | 114 | 66.7% | 63.7% | 0.99 | 97% | 0.350 | 0.118 | 91% |
| 2022 Volatile Bear | 251 | 43.0% | 46.2% | 0.79 | 49% | 0.327 | 0.111 | 80% |

Columns: `acc` accuracy, `up share` fraction of up days (= always-up accuracy), `conf` mean confidence,
`>=80%` share of days with confidence >= 0.80, `ECE`, `ECE (T)` after temperature scaling,
`pred up` share of days predicted up.

## Limitations

- One asset (SPY), six regimes, and one training window. Correlations across regimes are descriptive,
  and the 100-day input windows overlap between regimes.
- The COVID crash window has 24 days; its intervals are wide.
- The original-architecture arms use 3 seeds and the raw-price arm is strongly seed-dependent
  (some seeds saturate, some do not). Treat its averages as bimodal.
- The original and small architectures differ in several ways at once (relu vs tanh, depth, dropout,
  training length, early stopping), so the effect cannot be attributed to one factor.
- The `_orig` arms are retrained models, not the saved `lstm_direction_model.keras` file.
- Temperature fits that hit the search bound (reported in the run output) indicate no usable signal.

## Credits and AI assistance

Base model and code: [034adarsh/Stock-Price-Prediction-Using-LSTM](https://github.com/034adarsh/Stock-Price-Prediction-Using-LSTM) (MIT).
`calibration_pipeline.py` was written with assistance from Claude (Anthropic) as a coding assistant;
the group ran, checked and is responsible for the results.