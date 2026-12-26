from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["axes.unicode_minus"] = False


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_all_charts(
    events_df: pd.DataFrame,
    pce_stats: Dict[str, float],
    stress_df: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: 실제 연말 캘린더 이벤트(양도세·배당락·폐장·신년) & 산타랠리 승률
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    labels = ["Tax-Sell Day\n(T-3)", "Ex-Div Day\n(T-2)", "Closing Day\n(T-1)", "Jan 1st Day\n(T+1)"]
    kp_means = [
        events_df["tax_selling_kospi_pct"].mean(),
        events_df["ex_div_kospi_pct"].mean(),
        events_df["closing_day_kospi_pct"].mean(),
        events_df["jan_first_kospi_pct"].mean(),
    ]
    kq_means = [
        events_df["tax_selling_kosdaq_pct"].mean(),
        events_df["ex_div_kosdaq_pct"].mean(),
        events_df["closing_day_kosdaq_pct"].mean(),
        events_df["jan_first_kosdaq_pct"].mean(),
    ]
    x = np.arange(len(labels))
    w = 0.36
    bars1 = ax1.bar(x - w / 2, kp_means, w, label="KOSPI (Empirical)", color="#1f5a8c", edgecolor="black")
    bars2 = ax1.bar(x + w / 2, kq_means, w, label="KOSDAQ (Empirical)", color="#d96b27", edgecolor="black")
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean Daily Return (%)")
    ax1.set_title("Chart 1A: Empirical Year-End Event Returns (2006-2026)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right")

    all_vals_1a = [v for v in kp_means + kq_means if pd.notna(v)]
    ax1.set_ylim(min(all_vals_1a) - 0.22, max(all_vals_1a) + 0.18)
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        if pd.notna(h):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + (0.03 if h >= 0 else -0.075),
                f"{h:+.2f}%",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

    santa_kp = events_df["santa_rally_kospi_pct"].dropna()
    win_rate = (santa_kp > 0).mean() * 100.0
    colors = ["#009966" if v > 0 else "#c0392b" for v in santa_kp]
    ax2.bar(events_df.loc[santa_kp.index, "year"], santa_kp, color=colors, edgecolor="black")
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_title(
        f"Chart 1B: Empirical KOSPI Santa Rally (Win Rate: {win_rate:.1f}%, n={len(santa_kp)})",
        fontweight="bold",
    )
    ax2.set_ylabel("Santa Rally Return (%)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    _save(fig, out_dir / "chart_1_empirical_yearend_seasonality.png")

    # Chart 2: 실제 근원 PCE 국면별 성과 & 연말 코스피-코스닥 디커플링
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    reg_labels = ["Normal Core PCE\n(< 2.8% YoY)", "Sticky Core PCE\n(>= 2.8% YoY)"]
    kp_reg = [pce_stats["normal_kospi_ann_pct"], pce_stats["sticky_kospi_ann_pct"]]
    kq_reg = [pce_stats["normal_kosdaq_ann_pct"], pce_stats["sticky_kosdaq_ann_pct"]]
    xr = np.arange(2)
    b1 = ax1.bar(xr - 0.18, kp_reg, 0.35, label="KOSPI Ann. Return", color="#2c3e50", edgecolor="black")
    b2 = ax1.bar(xr + 0.18, kq_reg, 0.35, label="KOSDAQ Ann. Return", color="#e67e22", edgecolor="black")
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylabel("Annualized Mean Return (%)")
    p_txt = f"KOSPI p={pce_stats['kospi_p_value']:.3f}" if pd.notna(pce_stats["kospi_p_value"]) else "p=N/A"
    ax1.set_title(f"Chart 2A: Empirical Returns by Core PCE Regime ({p_txt})", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(loc="lower left")

    all_vals_2a = [v for v in kp_reg + kq_reg if pd.notna(v)]
    ax1.set_ylim(min(all_vals_2a) - 2.4, max(all_vals_2a) + 2.4)
    for b in list(b1) + list(b2):
        h = b.get_height()
        if pd.notna(h):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + (0.45 if h >= 0 else -1.15),
                f"{h:+.1f}%",
                ha="center",
                fontweight="bold",
            )

    decoup = events_df["decoupling_dec_pct"].dropna()
    ax2.bar(events_df.loc[decoup.index, "year"], decoup, color="#5d6d7e", edgecolor="black")
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_title("Chart 2B: Empirical Dec KOSPI minus KOSDAQ Spread (%p)", fontweight="bold")
    ax2.set_ylabel("December Return Spread (%p)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    _save(fig, out_dir / "chart_2_macro_pce_regime_and_decoupling.png")

    # Chart 3: [Stress Test] FOMC 의사록 & 휴장일 유동성 공백 3대 시나리오 (2,000경로)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    scen_grp = stress_df.groupby("scenario_label")[["unhedged_equity_pct", "hyean_defense_pct"]].mean()
    xs = np.arange(len(scen_grp))
    ax1.bar(xs - 0.18, scen_grp["unhedged_equity_pct"], 0.35, label="100% Equity", color="#c0392b", edgecolor="black")
    ax1.bar(xs + 0.18, scen_grp["hyean_defense_pct"], 0.35, label="Hyean Defense (50/20/30)", color="#009966", edgecolor="black")
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([s.split(":")[0] for s in scen_grp.index])
    ax1.set_ylabel("5-Day Stress Return (%)")
    ax1.set_title("Chart 3A: [Stress Test] 3-Scenario Holiday Gap Impact", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend()

    outperf = stress_df["hyean_outperf_pctp"]
    ax2.hist(outperf, bins=35, color="#2980b9", edgecolor="black", alpha=0.8)
    ax2.axvline(outperf.mean(), color="#c0392b", linestyle="--", linewidth=2, label=f"Mean: {outperf.mean():+.2f}%p")
    ax2.set_title("Chart 3B: [Stress Test] Hyean Defense Outperformance (2,000 Paths)", fontweight="bold")
    ax2.set_xlabel("Outperformance vs 100% Equity (%p)")
    ax2.set_ylabel("Frequency")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend()
    _save(fig, out_dir / "chart_3_holiday_gap_stress_scenarios.png")

    # Chart 4: [Empirical Backtest] 5대 전략 장기 성과 비교
    fig, ax = plt.subplots(figsize=(12, 5.2))
    df_s = backtest_summary.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_s))
    palette = ["#009966", "#2980b9", "#5d6d7e", "#e67e22", "#c0392b"]
    ax.barh(y_pos, df_s["sharpe_ratio"], height=0.55, color=palette[: len(df_s)], edgecolor="black")
    ax.axvline(0, color="black", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_s["strategy"], fontweight="bold")
    ax.set_xlabel("Annualized Sharpe Ratio (Empirical Real Data, 2006-2026)", fontweight="bold")
    ax.set_title("Chart 4: Empirical Strategy Backtest Comparison (No Look-Ahead Bias)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    x_min = min(df_s["sharpe_ratio"].min(), 0) - 0.15
    x_max = max(df_s["sharpe_ratio"].max(), 0) + 0.85
    ax.set_xlim(x_min, x_max)
    for idx, row in df_s.iterrows():
        text_x = max(row["sharpe_ratio"], 0) + 0.03
        ax.text(
            text_x,
            idx,
            f"Sharpe {row['sharpe_ratio']:+.3f} | CAGR {row['cagr_pct']:+.2f}% | MDD {row['max_drawdown_pct']:.2f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    _save(fig, out_dir / "chart_4_empirical_strategy_backtest.png")
