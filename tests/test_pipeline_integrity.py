from pathlib import Path
import pandas as pd


OUT_DIR = Path("outputs")


def test_required_outputs_exist():
    expected = [
        "empirical_market_panel.csv",
        "empirical_yearend_events.csv",
        "all_yearend_claims_audit.csv",
        "backtest_summary.csv",
        "mc_yearend_stress_paths.csv",
        "verification_report.md",
        "chart_1_empirical_yearend_seasonality.png",
        "chart_2_macro_pce_regime_and_decoupling.png",
        "chart_3_holiday_gap_stress_scenarios.png",
        "chart_4_empirical_strategy_backtest.png",
    ]
    for fname in expected:
        p = OUT_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {fname}"


def test_claims_audit_and_backtest_schemas():
    claims = pd.read_csv(OUT_DIR / "all_yearend_claims_audit.csv")
    assert {"claim_id", "section", "claim", "key_metric", "evidence_type", "status"}.issubset(claims.columns)
    assert len(claims) == 13
    assert claims["key_metric"].isna().sum() == 0

    bt = pd.read_csv(OUT_DIR / "backtest_summary.csv")
    assert {"strategy", "cagr_pct", "annual_vol_pct", "sharpe_ratio", "max_drawdown_pct", "calmar_ratio"}.issubset(bt.columns)
    assert len(bt) == 5
    assert bt[["cagr_pct", "annual_vol_pct", "sharpe_ratio", "max_drawdown_pct"]].isna().sum().sum() == 0


def test_empirical_panel_and_stress_integrity():
    panel = pd.read_csv(OUT_DIR / "empirical_market_panel.csv")
    assert len(panel) > 1000
    assert panel[["kospi", "kosdaq", "kospi_ret", "kosdaq_ret"]].isna().sum().sum() == 0

    stress = pd.read_csv(OUT_DIR / "mc_yearend_stress_paths.csv")
    assert len(stress) == 2000
    assert stress["hyean_outperf_pctp"].isna().sum() == 0
