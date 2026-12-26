from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

logger = logging.getLogger(__name__)


def fetch_fred_series(series_id: str, start_date: str) -> pd.Series:
    """FRED 공개 CSV 엔드포인트에서 실제 거시경제 시계열을 다운로드합니다."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        df = pd.read_csv(url)
        date_col, val_col = df.columns[0], df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col])
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        s = df.set_index(date_col)[val_col].dropna()
        return s.loc[s.index >= pd.to_datetime(start_date)]
    except Exception as exc:
        logger.warning("FRED %s 로드 실패 (%s). 빈 시리즈를 반환합니다.", series_id, exc)
        return pd.Series(dtype=float, name=series_id)


def load_real_market_panel(cfg: Dict) -> pd.DataFrame:
    """yfinance와 FRED에서 실제 일별 시장·거시 패널 데이터를 구축합니다."""
    start = cfg["project"]["start_date"]
    end = cfg["project"]["end_date"]
    tickers = cfg["real_data"]["tickers"]

    raw = yf.download(
        list(tickers.values()),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    inv_map = {v: k for k, v in tickers.items()}
    panel = close.rename(columns=inv_map).sort_index()
    panel = panel.ffill().dropna(subset=["kospi", "kosdaq"])

    for col in ["kospi", "kosdaq", "usdkrw", "sp500", "vix"]:
        if col in panel.columns:
            panel[f"{col}_ret"] = panel[col].pct_change()

    if "us10y" in panel.columns:
        panel["us10y_chg"] = panel["us10y"].diff()

    # 실제 FRED 근원 PCE YoY(%) 병합 (발표 지연 반영을 위해 21영업일 shift)
    pce = fetch_fred_series(cfg["real_data"]["fred_series"]["core_pce"], start)
    if not pce.empty:
        pce_yoy = pce.pct_change(12) * 100.0
        panel["core_pce_yoy"] = pce_yoy.reindex(panel.index, method="ffill").shift(21)
    else:
        panel["core_pce_yoy"] = np.nan

    panel["kospi_kosdaq_spread"] = panel["kospi_ret"] - panel["kosdaq_ret"]
    panel = panel.dropna(subset=["kospi_ret", "kosdaq_ret"]).copy()
    return panel


def analyze_yearend_calendar_events(panel: pd.DataFrame) -> pd.DataFrame:
    """실제 2006~2026년 한국 증시 연말 이벤트 및 배당락 회복 소요일 추출."""
    records = []
    years = sorted(panel.index.year.unique())

    for yr in years:
        dec = panel[(panel.index.year == yr) & (panel.index.month == 12)]
        jan_next = panel[(panel.index.year == yr + 1) & (panel.index.month == 1)]
        if len(dec) < 5:
            continue

        # 한국 증시 관행: 폐장일(-1), 배당락일(-2), 양도세 회피 마감일(-3)
        tax_day = dec.iloc[-3]
        ex_div_day = dec.iloc[-2]
        close_day = dec.iloc[-1]

        # 배당락 이후 코스피 낙폭 회복 소요일 계산 (최대 20영업일 추적)
        ex_div_date = dec.index[-2]
        pre_ex_div_level = float(tax_day["kospi"])
        if float(ex_div_day["kospi_ret"]) >= 0:
            recovery_days = 0.0
        else:
            after_ex = panel.loc[panel.index > ex_div_date].iloc[:20]
            recovered = after_ex[after_ex["kospi"] >= pre_ex_div_level]
            if not recovered.empty:
                recovery_days = float(after_ex.index.get_loc(recovered.index[0]) + 1)
            else:
                recovery_days = np.nan

        santa_window = dec.iloc[-5:]
        if len(jan_next) >= 2:
            santa_window = pd.concat([santa_window, jan_next.iloc[:2]])
            jan_first_ret = float(jan_next.iloc[0]["kospi_ret"] * 100.0)
            jan_first_kq_ret = float(jan_next.iloc[0]["kosdaq_ret"] * 100.0)
        else:
            jan_first_ret = np.nan
            jan_first_kq_ret = np.nan

        santa_kospi_ret = float(((1.0 + santa_window["kospi_ret"]).prod() - 1.0) * 100.0)
        santa_kosdaq_ret = float(((1.0 + santa_window["kosdaq_ret"]).prod() - 1.0) * 100.0)

        records.append(
            {
                "year": int(yr),
                "tax_selling_kospi_pct": float(tax_day["kospi_ret"] * 100.0),
                "tax_selling_kosdaq_pct": float(tax_day["kosdaq_ret"] * 100.0),
                "ex_div_kospi_pct": float(ex_div_day["kospi_ret"] * 100.0),
                "ex_div_kosdaq_pct": float(ex_div_day["kosdaq_ret"] * 100.0),
                "ex_div_recovery_days": recovery_days,
                "closing_day_kospi_pct": float(close_day["kospi_ret"] * 100.0),
                "closing_day_kosdaq_pct": float(close_day["kosdaq_ret"] * 100.0),
                "jan_first_kospi_pct": jan_first_ret,
                "jan_first_kosdaq_pct": jan_first_kq_ret,
                "santa_rally_kospi_pct": santa_kospi_ret,
                "santa_rally_kosdaq_pct": santa_kosdaq_ret,
                "decoupling_dec_pct": float(
                    ((1.0 + dec["kospi_ret"]).prod() - (1.0 + dec["kosdaq_ret"]).prod()) * 100.0
                ),
                "core_pce_yoy_dec": float(close_day["core_pce_yoy"])
                if pd.notna(close_day["core_pce_yoy"])
                else np.nan,
            }
        )

    return pd.DataFrame(records)


def analyze_pce_regimes(panel: pd.DataFrame, threshold: float) -> Dict[str, float]:
    """실제 근원 PCE 국면별(Sticky >= threshold vs Normal < threshold) 코스피/코스닥 일별 수익률 검정."""
    valid = panel.dropna(subset=["core_pce_yoy", "kospi_ret", "kosdaq_ret"])
    sticky = valid[valid["core_pce_yoy"] >= threshold]
    normal = valid[valid["core_pce_yoy"] < threshold]

    if len(sticky) < 10 or len(normal) < 10:
        return {
            "sticky_n": len(sticky),
            "normal_n": len(normal),
            "sticky_kospi_ann_pct": np.nan,
            "normal_kospi_ann_pct": np.nan,
            "sticky_kosdaq_ann_pct": np.nan,
            "normal_kosdaq_ann_pct": np.nan,
            "kospi_t_stat": np.nan,
            "kospi_p_value": np.nan,
            "kosdaq_t_stat": np.nan,
            "kosdaq_p_value": np.nan,
        }

    kp_t, kp_p = stats.ttest_ind(sticky["kospi_ret"], normal["kospi_ret"], equal_var=False)
    kq_t, kq_p = stats.ttest_ind(sticky["kosdaq_ret"], normal["kosdaq_ret"], equal_var=False)
    return {
        "sticky_n": int(len(sticky)),
        "normal_n": int(len(normal)),
        "sticky_kospi_ann_pct": float(sticky["kospi_ret"].mean() * 252 * 100.0),
        "normal_kospi_ann_pct": float(normal["kospi_ret"].mean() * 252 * 100.0),
        "sticky_kosdaq_ann_pct": float(sticky["kosdaq_ret"].mean() * 252 * 100.0),
        "normal_kosdaq_ann_pct": float(normal["kosdaq_ret"].mean() * 252 * 100.0),
        "kospi_t_stat": float(kp_t),
        "kospi_p_value": float(kp_p),
        "kosdaq_t_stat": float(kq_t),
        "kosdaq_p_value": float(kq_p),
    }


def analyze_macro_correlations(panel: pd.DataFrame) -> Dict[str, float]:
    """원/달러 환율, 미 10년물 국채금리, VIX와 한국 증시 간 실제 일별 상관계수 검정."""
    res: Dict[str, float] = {}

    def _corr(col_x: str, col_y: str, prefix: str) -> None:
        if col_x in panel.columns and col_y in panel.columns:
            sub = panel[[col_x, col_y]].dropna()
            if len(sub) >= 30:
                r, p = stats.pearsonr(sub[col_x], sub[col_y])
                res[f"{prefix}_r"] = float(r)
                res[f"{prefix}_p"] = float(p)
                return
        res[f"{prefix}_r"] = np.nan
        res[f"{prefix}_p"] = np.nan

    _corr("usdkrw_ret", "kospi_ret", "fx_kospi")
    _corr("usdkrw_ret", "kosdaq_ret", "fx_kosdaq")
    _corr("us10y_chg", "kospi_ret", "us10y_kospi")
    _corr("vix_ret", "kospi_ret", "vix_kospi")
    return res


def run_empirical_strategy_backtest(
    panel: pd.DataFrame, rf_annual: float = 0.025, sticky_pce_th: float = 2.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """실제 시장 데이터 기반 5대 포트폴리오 전략 백테스트 (.shift(1) 엄격 적용)."""
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    df = panel.copy()

    pce_sticky = (df["core_pce_yoy"] >= sticky_pce_th).shift(1).fillna(False)
    fx_vol_high = (df["usdkrw_ret"].rolling(20).std() > df["usdkrw_ret"].rolling(252).std()).shift(1).fillna(False)
    is_yearend_week = ((df.index.month == 12) & (df.index.day >= 26)).astype(bool)

    strat_rets = pd.DataFrame(index=df.index)
    strat_rets["1. 100% KOSPI Buy & Hold"] = df["kospi_ret"]
    strat_rets["2. 100% KOSDAQ Buy & Hold"] = df["kosdaq_ret"]
    strat_rets["3. Static 50% KOSPI + 50% KOSDAQ"] = 0.5 * df["kospi_ret"] + 0.5 * df["kosdaq_ret"]

    w_yearend_eq = np.where(is_yearend_week, 0.50, 1.00)
    strat_rets["4. Year-End Cash Buffer (KOSPI)"] = (
        w_yearend_eq * df["kospi_ret"] + (1.0 - w_yearend_eq) * rf_daily
    )

    defensive_mode = pce_sticky & fx_vol_high
    w_eq = np.where(defensive_mode, 0.40, 0.80)
    w_fx = np.where(defensive_mode, 0.20, 0.00)
    w_cash = 1.0 - w_eq - w_fx
    usdkrw_ret = df["usdkrw_ret"].fillna(0.0)
    strat_rets["5. Hyean Macro-Defense (KOSPI+FX+Cash)"] = (
        w_eq * df["kospi_ret"] + w_fx * usdkrw_ret + w_cash * rf_daily
    )

    summary_rows = []
    for name in strat_rets.columns:
        r = strat_rets[name].dropna()
        cum = (1.0 + r).cumprod()
        n_years = len(r) / 252.0
        cagr = (cum.iloc[-1] ** (1.0 / n_years) - 1.0) * 100.0
        ann_vol = r.std() * np.sqrt(252.0) * 100.0
        sharpe = ((r.mean() - rf_daily) / r.std()) * np.sqrt(252.0) if r.std() > 0 else 0.0
        drawdown = cum / cum.cummax() - 1.0
        mdd = drawdown.min() * 100.0
        calmar = cagr / abs(mdd) if mdd < 0 else np.nan
        summary_rows.append(
            {
                "strategy": name,
                "cagr_pct": round(float(cagr), 2),
                "annual_vol_pct": round(float(ann_vol), 2),
                "sharpe_ratio": round(float(sharpe), 3),
                "max_drawdown_pct": round(float(mdd), 2),
                "calmar_ratio": round(float(calmar), 3),
            }
        )

    return strat_rets, pd.DataFrame(summary_rows)
