"""Figures summarizing the study's results.

Model results are the per-regime averages reported in README.md (small LSTM: 5 seeds,
original architecture: 3 seeds). Regime statistics come from outputs/regime_stats.csv
and prices from spy.csv. No model is trained here.

    python plot_results.py [--out figures]
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

REGIMES = {
    "2017 Quiet Bull (reference)": ("2017-01-01", "2017-12-31"),
    "2018 Choppy / Near Flat": ("2018-01-01", "2018-12-31"),
    "2019 Strong Bull": ("2019-01-01", "2019-12-31"),
    "2020 COVID Crash": ("2020-02-19", "2020-03-23"),
    "2020 High-Vol Recovery": ("2020-03-24", "2020-09-02"),
    "2022 Volatile Bear": ("2022-01-01", "2022-12-31"),
}
TICKS = ["2017\nQuiet Bull\n(ref)", "2018\nChoppy", "2019\nStrong Bull",
         "2020\nCOVID Crash", "2020\nRecovery", "2022\nVolatile Bear"]
TRAIN = ("2013-01-01", "2015-12-31")
VALID = ("2016-01-01", "2016-06-30")
CALIB = ("2016-07-01", "2016-12-31")

# Per-regime values from the README results tables, in REGIMES order.
RESULTS = {
    "level": {
        "acc": [0.461, 0.474, 0.409, 0.708, 0.333, 0.570],
        "conf": [0.53, 0.56, 0.57, 0.59, 0.58, 0.63],
        "hc_share": [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        "ece": [0.065, 0.085, 0.163, 0.133, 0.246, 0.065],
        "ece_T": [0.083, 0.127, 0.212, 0.091, 0.300, 0.152],
        "pred_up": [0.30, 0.00, 0.00, 0.00, 0.00, 0.00],
    },
    "returns": {
        "acc": [0.562, 0.527, 0.593, 0.300, 0.665, 0.434],
        "conf": [0.53, 0.54, 0.53, 0.60, 0.54, 0.56],
        "hc_share": [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        "ece": [0.034, 0.019, 0.061, 0.307, 0.137, 0.129],
        "ece_T": [0.035, 0.019, 0.061, 0.304, 0.132, 0.129],
        "pred_up": [1.00, 1.00, 1.00, 0.99, 0.99, 0.99],
    },
    "level_orig": {
        "acc": [0.479, 0.506, 0.495, 0.556, 0.468, 0.506],
        "conf": [0.59, 0.81, 0.84, 0.84, 0.84, 1.00],
        "hc_share": [0.03, 0.59, 0.66, 0.67, 0.67, 1.00],
        "ece": [0.129, 0.328, 0.344, 0.408, 0.372, 0.495],
        "ece_T": [0.078, 0.298, 0.324, 0.386, 0.354, 0.474],
        "pred_up": [0.33, 0.50, 0.39, 0.35, 0.44, 0.46],
    },
    "returns_orig": {
        "acc": [0.450, 0.482, 0.500, 0.500, 0.637, 0.462],
        "conf": [0.53, 0.58, 0.63, 0.63, 0.99, 0.79],
        "hc_share": [0.00, 0.03, 0.16, 0.07, 0.97, 0.49],
        "ece": [0.084, 0.101, 0.131, 0.174, 0.350, 0.327],
        "ece_T": [0.053, 0.026, 0.031, 0.032, 0.118, 0.111],
        "pred_up": [0.17, 0.51, 0.47, 0.62, 0.91, 0.80],
    },
}

# Hue = input type (blue: raw price, orange: returns); shade = architecture
# (light: small LSTM, dark: original). Small-LSTM lines are also dashed with open markers.
ARM_COLOR = {"level": "#6baed6", "level_orig": "#08519c",
             "returns": "#fd8d3c", "returns_orig": "#a63603"}
ARM_LABEL = {"level": "raw price, small LSTM", "level_orig": "raw price, original arch",
             "returns": "returns, small LSTM", "returns_orig": "returns, original arch"}
PANEL_TITLE = {"level": "Small LSTM, raw-price input", "returns": "Small LSTM, returns input",
               "level_orig": "Original architecture, raw-price input",
               "returns_orig": "Original architecture, returns input"}
ARM_ORDER = ["level", "level_orig", "returns", "returns_orig"]   # grouped by input type
PANEL_ORDER = ["level", "returns", "level_orig", "returns_orig"]  # rows: arch, cols: input
EVAL_COLOR, REF_COLOR, INK = "#2a9d8f", "#9aa5a8", "#333333"
X = np.arange(len(TICKS))

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": "0.9", "grid.linewidth": 0.8,
    "axes.titlesize": 11, "axes.labelsize": 10, "figure.titlesize": 13,
    "xtick.labelsize": 8.5, "ytick.labelsize": 9,
    "legend.fontsize": 9, "legend.frameon": False,
})


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=160)
    plt.close(fig)


def _arm_line(ax, arm, values, **kw):
    # The two small-LSTM lines can coincide, so their dashes interleave and the
    # raw-price markers are larger rings that stay visible around the returns markers.
    ls = {"level": (0, (3, 3)), "returns": (3, (3, 3))}.get(arm, "-")
    small = not arm.endswith("_orig")
    ax.plot(X, np.asarray(values) * 100, color=ARM_COLOR[arm], label=ARM_LABEL[arm],
            ls=ls, lw=2, marker="o", ms=11 if arm == "level" else 7,
            mfc="white" if small else ARM_COLOR[arm], mew=1.8, **kw)


def regime_timeline(prices, out):
    fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
    ax.grid(False)
    top = blended_transform_factory(ax.transData, ax.transAxes)

    def band(span, color, alpha, label):
        a, b = pd.Timestamp(span[0]), pd.Timestamp(span[1])
        ax.axvspan(a, b, color=color, alpha=alpha, lw=0)
        if label:
            ax.text(a + (b - a) / 2, 0.975, label, transform=top, ha="center", va="top",
                    fontsize=8, color=INK)

    band(TRAIN, "0.5", 0.16, "Train")
    band(VALID, "0.5", 0.30, "Valid.")
    band(CALIB, "0.5", 0.44, "Calib.")
    labels = ["Quiet Bull\n(reference)", "Choppy /\nNear Flat", "Strong Bull", None,
              "High-Vol\nRecovery", "Volatile\nBear"]
    alphas = [0.16, 0.30, 0.16, 0.50, 0.24, 0.24]
    for span, label, alpha in zip(REGIMES.values(), labels, alphas):
        band(span, EVAL_COLOR, alpha, label)
    crash = REGIMES["2020 COVID Crash"]
    ax.annotate("COVID Crash\n(24 trading days)", xy=(pd.Timestamp(crash[1]), 225),
                xytext=(pd.Timestamp("2020-09-15"), 172), fontsize=8, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))

    ax.plot(prices.Date, prices.Close, color="black", lw=0.9)

    fit = prices[prices.Date <= TRAIN[1]].Close       # what the MinMax scaler was fit on
    lo, hi = fit.min(), fit.max()
    for v in (lo, hi):
        ax.axhline(v, color="#b2182b", ls="--", lw=1)
    ax.text(pd.Timestamp("2017-02-01"), hi - 6,
            rf"MinMax scaler fit range: \${lo:.2f} to \${hi:.2f} (2013-2015 closes)."
            "\nEvery close from 2017 on is above it.",
            color="#b2182b", fontsize=8.5, va="top")

    ax.set_xlim(pd.Timestamp("2012-11-01"), pd.Timestamp("2023-03-01"))
    ax.set_ylim(125, 560)
    ax.set_ylabel(r"SPY close (\$)")
    ax.set_title("SPY 2013-2022: training periods (gray) and evaluation regimes (green)")
    _save(fig, out, "regime_timeline.png")


def regime_characteristics(stats, out):
    panels = [("ann_vol", "Annualized volatility (%)", "%.1f"),
              ("total_return", "Total return (%)", "%+.1f"),
              ("max_drawdown", "Max drawdown (%)", "%.1f"),
              ("up_day_share", "Up-day share (%)", "%.1f")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    colors = [REF_COLOR] + [EVAL_COLOR] * (len(stats) - 1)
    for ax, (col, title, fmt) in zip(axes.ravel(), panels):
        bars = ax.bar(X, stats[col].to_numpy() * 100, 0.62, color=colors)
        ax.bar_label(bars, fmt=fmt, padding=2, fontsize=8.5, color=INK)
        ax.axhline(0, color=INK, lw=0.8)
        if col == "up_day_share":
            ax.axhline(50, color=INK, ls=":", lw=1)
        ax.margins(y=0.14)
        ax.set_title(title)
        ax.set_xticks(X, TICKS)
    fig.legend(handles=[Patch(color=REF_COLOR, label="2017 reference regime"),
                        Patch(color=EVAL_COLOR, label="later regimes")],
               loc="outside lower center", ncol=2)
    fig.suptitle("How different are the regimes? Every later regime differs from 2017 in "
                 "return variance (Levene p < 1e-9)")
    _save(fig, out, "regime_characteristics.png")


def accuracy_vs_base_rate(up, out):
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    w = 0.19
    for i, arm in enumerate(ARM_ORDER):
        ax.bar(X + (i - 1.5) * w, np.array(RESULTS[arm]["acc"]) * 100, w,
               color=ARM_COLOR[arm], label=ARM_LABEL[arm])
    ax.hlines(up * 100, X - 2.15 * w, X + 2.15 * w, color="black", lw=2,
              label="always-up baseline (up-day share)")
    ax.hlines((1 - up) * 100, X - 2.15 * w, X + 2.15 * w, color="black", lw=2, ls=(0, (2, 1.5)),
              label="always-down baseline")
    ax.set_xticks(X, TICKS)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("directional accuracy (%)")
    ax.set_ylim(0, 80)
    fig.legend(loc="outside right center")
    fig.suptitle("Accuracy vs constant-guess baselines: no variant clearly beats "
                 "always-up / always-down")
    _save(fig, out, "accuracy_vs_base_rate.png")


def confidence_vs_accuracy(out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, arm in zip(axes.ravel(), PANEL_ORDER):
        acc = np.array(RESULTS[arm]["acc"]) * 100
        conf = np.array(RESULTS[arm]["conf"]) * 100
        c = ARM_COLOR[arm]
        ax.axhline(50, color=INK, ls=":", lw=1)
        ax.vlines(X, acc, conf, color=c, lw=5, alpha=0.35)
        ax.plot(X, conf, "o", color=c, ms=9)
        ax.plot(X, acc, "o", mfc="white", mec=INK, mew=1.6, ms=8)
        ax.set_title(PANEL_TITLE[arm])
        ax.set_ylim(25, 105)
        ax.set_xlim(-0.5, len(X) - 0.5)
        ax.set_xticks(X, TICKS)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy / mean confidence (%)")
    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=9, color="0.4", label="mean confidence"),
        Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=INK, mew=1.6, label="accuracy"),
        Line2D([], [], color="0.4", lw=5, alpha=0.35, label="gap between them"),
        Line2D([], [], color=INK, ls=":", lw=1, label="50%"),
    ], loc="outside lower center", ncol=4)
    fig.suptitle("Mean confidence vs accuracy per regime: the original architecture grows "
                 "confident while accuracy stays near 50%")
    _save(fig, out, "confidence_vs_accuracy.png")


def high_confidence_share(out):
    fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
    for arm in ARM_ORDER:
        _arm_line(ax, arm, RESULTS[arm]["hc_share"])
    ax.text(X[-1], -5, "both small LSTMs: 0% in every regime", ha="right", va="top",
            fontsize=8.5, color=INK)
    ax.set_xticks(X, TICKS)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylim(-14, 106)
    ax.set_ylabel("days with confidence >= 0.80 (%)")
    ax.set_title("High-confidence predictions come almost entirely from the original architecture")
    fig.legend(loc="outside right center", handlelength=4.5)
    _save(fig, out, "high_confidence_share.png")


def ece_temperature_scaling(out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey=True,
                             layout="constrained")
    w = 0.38
    for ax, arm in zip(axes.ravel(), PANEL_ORDER):
        c = ARM_COLOR[arm]
        ax.bar(X - w / 2, RESULTS[arm]["ece"], w, color=c)
        ax.bar(X + w / 2, RESULTS[arm]["ece_T"], w, facecolor="white", edgecolor=c,
               hatch="////", lw=1.2)
        ax.set_title(PANEL_TITLE[arm])
        ax.set_xticks(X, TICKS)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("ECE (5 bins)")
    fig.legend(handles=[
        Patch(facecolor="0.4", label="ECE"),
        Patch(facecolor="white", edgecolor="0.4", hatch="////", label="ECE after temperature scaling"),
    ], loc="outside lower center", ncol=2)
    fig.suptitle("Expected calibration error before and after temperature scaling "
                 "(fit on the 2016 calibration period)")
    _save(fig, out, "ece_temperature_scaling.png")


def pred_up_share(up, out):
    fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
    for arm in ARM_ORDER:
        _arm_line(ax, arm, RESULTS[arm]["pred_up"])
    ax.plot(X, up * 100, color="black", ls=":", lw=1.6, marker="x", ms=6,
            label="actual up-day share")
    ax.set_xticks(X, TICKS)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylim(-5, 106)
    ax.set_ylabel("days predicted 'up' (%)")
    ax.set_title("Small LSTMs collapse to a near-constant prediction")
    fig.legend(loc="outside right center", handlelength=4.5)
    _save(fig, out, "pred_up_share.png")


def results_chart(out):
    regimes = ["2017", "2018", "2019", "Crash", "Recovery", "2022"]
    up_share = [0.562, 0.526, 0.591, 0.292, 0.667, 0.430]

    data = {
        "Original + Raw Price": ([0.59, 0.81, 0.84, 0.84, 0.84, 1.00],
                                 [0.479, 0.506, 0.495, 0.556, 0.468, 0.506]),
        "Original + Returns":   ([0.53, 0.58, 0.63, 0.63, 0.99, 0.79],
                                 [0.450, 0.482, 0.500, 0.500, 0.637, 0.462]),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (title, (conf, acc)) in zip(axes, data.items()):
        ax.plot(regimes, conf, color="#8C1D40", lw=3, marker="o", label="Confidence")
        ax.plot(regimes, acc, color="gray", lw=2, marker="o", label="Accuracy")
        ax.axhline(0.5, color="k", ls="--", lw=1)
        ax.set_title(title, fontsize=16, weight="bold")
        ax.set_ylim(0.2, 1.05)
        ax.tick_params(labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Mean confidence / accuracy", fontsize=12)
    axes[0].legend(fontsize=11, frameon=False, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(out, "results_chart.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    ap.add_argument("--prices", default="spy.csv")
    ap.add_argument("--stats", default="outputs/regime_stats.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    prices = pd.read_csv(a.prices, parse_dates=["Date"]).sort_values("Date")
    prices = prices[(prices.Date >= "2013-01-01") & (prices.Date < "2023-01-01")]
    stats = pd.read_csv(a.stats).set_index("Regime").loc[list(REGIMES)].reset_index()
    up = stats.up_day_share.to_numpy()

    regime_timeline(prices, a.out)
    regime_characteristics(stats, a.out)
    accuracy_vs_base_rate(up, a.out)
    confidence_vs_accuracy(a.out)
    high_confidence_share(a.out)
    ece_temperature_scaling(a.out)
    pred_up_share(up, a.out)
    results_chart(a.out)
    print(f"Saved figures to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
