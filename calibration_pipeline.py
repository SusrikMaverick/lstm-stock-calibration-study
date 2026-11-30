"""
LSTM confidence-under-regime-shift study (Group 6) -- improved pipeline.

What this fixes / adds relative to LSTM_model.ipynb
---------------------------------------------------
1. ROOT-CAUSE ABLATION. The original model fed raw SPY *price levels* through a
   MinMaxScaler fit on 2013-2015 ($145-$213). Every later period (even 2017)
   lands outside [0,1], which saturates the sigmoid. Here we run two arms with
   the SAME architecture, seeds and splits; only the input representation differs:
       level   : raw close -> MinMax fit on train only   (the original pipeline)
       returns : daily log return -> standardized with train mean/std (stationary)
2. Chronological train / calibration / evaluation separation (proposal feedback):
       train 2013-2015 | calibration+early-stopping 2016 | evaluation 2017+ regimes
   Temperature scaling (Guo et al. 2017) is fit on 2016 ONLY, then frozen.
3. Regime characterization: volatility, return, daily range, drawdown, up-day
   fraction, Levene test of return variance vs the 2017 reference.
4. Accuracy vs calibration separated: up-day base rate, always-up and
   train-majority baselines, mean confidence minus accuracy (overconfidence),
   Brier score, ECE before/after temperature scaling.
5. Uncertainty: moving-block bootstrap CIs (handles autocorrelation, short windows)
   averaged over several training seeds.
6. Level-scaler diagnostic: share of input values outside the train fit range.
7. Reliability diagrams + CSV export of every number the slides need.

Run
---
    pip install pandas numpy matplotlib yfinance tensorflow scikit-learn scipy
    python calibration_pipeline.py                      # downloads SPY via yfinance
    python calibration_pipeline.py --csv spy.csv        # offline: Date,High,Low,Close
Outputs go to ./outputs (results CSVs, regime stats, figures).
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.stats import levene
from sklearn.preprocessing import MinMaxScaler

# ----------------------------------------------------------------------------- config
TICKER, START, END = "SPY", "2013-01-01", "2023-01-01"
WINDOW = 100
TRAIN = ("2013-01-01", "2015-12-31")
CALIB = ("2016-01-01", "2016-12-31")          # early stopping + temperature scaling
REGIMES = {                                    # same boundaries as the proposal
    "2017 Quiet Bull (reference)": ("2017-01-01", "2017-12-31"),
    "2018 Choppy / Near Flat": ("2018-01-01", "2018-12-31"),
    "2019 Strong Bull": ("2019-01-01", "2019-12-31"),
    "2020 COVID Crash": ("2020-02-19", "2020-03-23"),
    "2020 High-Vol Recovery": ("2020-03-24", "2020-09-02"),
    "2022 Volatile Bear": ("2022-01-01", "2022-12-31"),
}
REF = "2017 Quiet Bull (reference)"
HC_THRESH = 0.80
N_BINS = 5          # kept at 5 to stay comparable with the notebook's ECE


# ----------------------------------------------------------------------------- data
def load_prices(csv=None):
    if csv:
        df = pd.read_csv(csv, parse_dates=["Date"])
    else:
        import yfinance as yf
        df = yf.download(TICKER, start=START, end=END, interval="1d",
                         auto_adjust=False, multi_level_index=False, progress=False)
        df = df.reset_index()
    df = df.sort_values("Date").reset_index(drop=True)
    df = df[(df.Date >= START) & (df.Date < END)].reset_index(drop=True)
    return df[["Date", "High", "Low", "Close"]]


def make_windows(df, arm):
    """Return X (n, WINDOW, 1), y (n,), target dates. Scaling parameters are fit
    on TRAIN targets only; everything later is transform-only."""
    close = df.Close.to_numpy(np.float64)
    dates = df.Date.to_numpy()
    logret = np.r_[np.nan, np.diff(np.log(close))]
    y_full = np.r_[np.nan, (np.diff(close) > 0).astype(float)]
    tgt = np.arange(WINDOW + 1, len(df))            # index of the day being predicted
    is_train = (dates[tgt] >= np.datetime64(TRAIN[0])) & (dates[tgt] <= np.datetime64(TRAIN[1]))

    if arm == "level":
        train_rows = np.arange(0, tgt[is_train].max() + 1)
        sc = MinMaxScaler().fit(close[train_rows].reshape(-1, 1))
        series = sc.transform(close.reshape(-1, 1)).ravel()
        info = {"fit_min": float(sc.data_min_[0]), "fit_max": float(sc.data_max_[0])}
    elif arm == "returns":
        tr = logret[1:tgt[is_train].max() + 1]
        mu, sd = tr.mean(), tr.std()
        series = (logret - mu) / sd
        info = {}
    else:
        raise ValueError(arm)

    X = np.stack([series[i - WINDOW:i] for i in tgt])[..., None].astype(np.float32)
    # for "returns" the window at day i must not include day i's own return -> i-WINDOW..i-1 (ok)
    y = y_full[tgt].astype(int)
    return X, y, dates[tgt], info


def split_mask(dates, rng):
    lo, hi = np.datetime64(rng[0]), np.datetime64(rng[1])
    return (dates >= lo) & (dates <= hi)


# ----------------------------------------------------------------------------- model
def build_model(seed):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    m = tf.keras.Sequential([
        tf.keras.layers.Input((WINDOW, 1)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=["accuracy"])
    return m


def train_one(X, y, dates, seed, epochs):
    import tensorflow as tf
    tr, ca = split_mask(dates, TRAIN), split_mask(dates, CALIB)
    m = build_model(seed)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                          restore_best_weights=True)
    m.fit(X[tr], y[tr], validation_data=(X[ca], y[ca]), epochs=epochs,
          batch_size=32, callbacks=[es], verbose=0, shuffle=False)
    return m


# ----------------------------------------------------------------------------- calibration math
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_temperature(p_cal, y_cal):
    z = _logit(p_cal)
    def nll(T):
        q = np.clip(1 / (1 + np.exp(-z / T)), 1e-6, 1 - 1e-6)
        return -np.mean(y_cal * np.log(q) + (1 - y_cal) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def apply_temperature(p, T):
    return 1 / (1 + np.exp(-_logit(p) / T))


def ece_binary(y, p, n_bins=N_BINS):
    pred = (p >= 0.5).astype(int)
    conf = np.maximum(p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    out = 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < n_bins - 1 else (conf <= edges[i + 1]))
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    conf = np.maximum(p, 1 - p)
    acc = float((pred == y).mean())
    hc = conf >= HC_THRESH
    return {
        "acc": acc,
        "ece": ece_binary(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "mean_conf": float(conf.mean()),
        "overconf_gap": float(conf.mean() - acc),
        "hc_share": float(hc.mean()),
        "hc_err": float((pred[hc] != y[hc]).mean()) if hc.any() else np.nan,
        "pred_up_share": float(pred.mean()),
    }


def block_bootstrap_ci(y, p_seeds, fn_keys=("acc", "ece"), n_boot=500, seed=0):
    """Moving-block bootstrap of days; metric averaged over training seeds."""
    rng = np.random.default_rng(seed)
    n = len(y)
    block = max(2, min(10, n // 4))
    n_blocks = int(np.ceil(n / block))
    draws = {k: [] for k in fn_keys}
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        per_seed = [metrics(y[idx], p[idx]) for p in p_seeds]
        for k in fn_keys:
            draws[k].append(float(np.mean([m[k] for m in per_seed])))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}


# ----------------------------------------------------------------------------- regime stats
def regime_stats(df):
    r = np.log(df.Close).diff()
    rows, ref_r = [], None
    for name, (a, b) in REGIMES.items():
        m = (df.Date >= a) & (df.Date <= b)
        rr = r[m].dropna()
        px = df.Close[m]
        dd = (px / px.cummax() - 1).min()
        row = {"Regime": name, "N": int(m.sum()),
               "ann_vol": float(rr.std() * np.sqrt(252)),
               "total_return": float(px.iloc[-1] / px.iloc[0] - 1),
               "mean_daily_range": float(((df.High - df.Low) / df.Close)[m].mean()),
               "max_drawdown": float(dd),
               "up_day_share": float((rr > 0).mean())}
        if name == REF:
            ref_r = rr
        rows.append(row)
    for row, (name, (a, b)) in zip(rows, REGIMES.items()):
        rr = r[(df.Date >= a) & (df.Date <= b)].dropna()
        row["levene_p_vs_ref"] = np.nan if name == REF else float(levene(rr, ref_r).pvalue)
    return pd.DataFrame(rows)


def ma_baseline(df):
    sma100, sma200 = df.Close.rolling(100).mean(), df.Close.rolling(200).mean()
    sig = (sma100 > sma200).astype(float).where(sma100.notna() & sma200.notna()).shift(1)
    return pd.Series(sig.to_numpy(), index=df.Date)


# ----------------------------------------------------------------------------- main experiment
def run_arm(df, arm, seeds, epochs, ma_sig, outdir):
    X, y, dates, info = make_windows(df, arm)
    train_up = y[split_mask(dates, TRAIN)].mean()
    models = [train_one(X, y, dates, s, epochs) for s in seeds]
    P = [m.predict(X, verbose=0).ravel() for m in models]
    ca = split_mask(dates, CALIB)
    Ts = [fit_temperature(p[ca], y[ca]) for p in P]
    P_T = [apply_temperature(p, T) for p, T in zip(P, Ts)]

    rows, rel = [], {}
    for name, (a, b) in REGIMES.items():
        m = split_mask(dates, (a, b))
        yy = y[m]
        per = [metrics(yy, p[m]) for p in P]
        per_T = [metrics(yy, p[m]) for p in P_T]
        ci = block_bootstrap_ci(yy, [p[m] for p in P])
        ma = ma_sig.reindex(pd.to_datetime(dates[m])).to_numpy()
        ok = ~np.isnan(ma)
        row = {"arm": arm, "Regime": name, "N": int(m.sum()),
               "up_day_share": float(yy.mean()),
               "always_up_acc": float(yy.mean()),
               "train_majority_acc": float(yy.mean() if train_up >= .5 else 1 - yy.mean()),
               "ma_cross_acc": float((ma[ok] == yy[ok]).mean()) if ok.any() else np.nan}
        for k in ("acc", "ece", "brier", "mean_conf", "overconf_gap", "hc_share", "hc_err", "pred_up_share"):
            vals = np.array([d[k] for d in per], dtype=float)
            vals = vals[~np.isnan(vals)]          # hc_err is NaN when a seed has no high-confidence days
            row[k] = float(vals.mean()) if len(vals) else np.nan
            row[k + "_seed_sd"] = float(vals.std()) if len(vals) else np.nan
        row["hc_days"] = float(np.mean([d["hc_share"] for d in per]) * len(yy))
        row["ece_tempscaled"] = float(np.mean([d["ece"] for d in per_T]))
        row["acc_ci_lo"], row["acc_ci_hi"] = ci["acc"]
        row["ece_ci_lo"], row["ece_ci_hi"] = ci["ece"]
        if arm == "level":
            vals = X[m][..., 0]
            row["input_outside_fit_range"] = float(((vals < 0) | (vals > 1)).mean())
        rows.append(row)
        rel[name] = (yy, np.mean([p[m] for p in P], axis=0))   # seed-averaged probs for plotting
    note = ("  <-- hit search bound: calibration set shows no usable signal, "
            "temperature scaling just flattens to ~0.5") if max(Ts) > 19.9 else ""
    return pd.DataFrame(rows), rel, {"mean_T": float(np.mean(Ts)), "note": note, **info}


def reliability_figure(rel_by_arm, outpath):
    arms = list(rel_by_arm)
    names = list(REGIMES)
    fig, axes = plt.subplots(len(arms), len(names), figsize=(3.1 * len(names), 3.2 * len(arms)),
                             squeeze=False, sharex=True, sharey=True)
    edges = np.linspace(0.5, 1.0, N_BINS + 1)
    for r, arm in enumerate(arms):
        for c, name in enumerate(names):
            ax = axes[r][c]
            y, p = rel_by_arm[arm][name]
            conf, pred = np.maximum(p, 1 - p), (p >= .5).astype(int)
            corr = (pred == y).astype(float)
            xs, ys, ws = [], [], []
            for i in range(N_BINS):
                m = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < N_BINS - 1 else (conf <= edges[i + 1]))
                if m.any():
                    xs.append(conf[m].mean()); ys.append(corr[m].mean()); ws.append(m.sum())
            ax.plot([.5, 1], [.5, 1], "k--", lw=1)
            if xs:
                ax.scatter(xs, ys, s=[20 + 300 * w / len(y) for w in ws], alpha=.8)
            ax.set_title(f"{name}\n[{arm}]", fontsize=8)
            ax.set_xlim(.45, 1.02); ax.set_ylim(0, 1.02)
            if c == 0: ax.set_ylabel("accuracy")
            if r == len(arms) - 1: ax.set_xlabel("confidence")
    fig.suptitle("Reliability diagrams (dot size = # days in bin; dashed = perfect calibration)")
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="offline CSV with Date,High,Low,Close")
    ap.add_argument("--arms", nargs="+", default=["level", "returns"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(0); np.random.seed(0)

    df = load_prices(a.csv)
    print(f"Loaded {len(df)} rows {df.Date.min().date()} -> {df.Date.max().date()}")

    stats = regime_stats(df)
    stats.to_csv(f"{a.out}/regime_stats.csv", index=False)
    print("\n=== Regime characterization (are the regimes actually different?) ===")
    print(stats.round(3).to_string(index=False))

    ma_sig = ma_baseline(df)
    frames, rel_by_arm = [], {}
    for arm in a.arms:
        print(f"\n--- training arm: {arm} ({a.seeds} seeds) ---")
        res, rel, info = run_arm(df, arm, list(range(a.seeds)), a.epochs, ma_sig, a.out)
        print("info:", {k: v for k, v in info.items() if k != "note"}, info.get("note", ""))
        frames.append(res); rel_by_arm[arm] = rel
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(f"{a.out}/results_by_regime.csv", index=False)

    cols = ["arm", "Regime", "N", "up_day_share", "acc", "acc_ci_lo", "acc_ci_hi", "train_majority_acc",
            "ma_cross_acc", "ece", "ece_ci_lo", "ece_ci_hi", "ece_tempscaled", "mean_conf",
            "overconf_gap", "hc_share", "hc_days", "hc_err", "pred_up_share"]
    print("\n=== Results ===")
    print(out[[c for c in cols if c in out]].round(3).to_string(index=False))
    if "input_outside_fit_range" in out:
        print("\n=== Level arm: share of input values outside the train-fit [0,1] range ===")
        print(out[out.arm == "level"][["Regime", "input_outside_fit_range"]].round(3).to_string(index=False))

    reliability_figure(rel_by_arm, f"{a.out}/reliability_diagrams.png")
    print(f"\nSaved CSVs + reliability_diagrams.png to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
