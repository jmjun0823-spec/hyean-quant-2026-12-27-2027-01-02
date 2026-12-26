from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd
import yaml
from scipy import stats

from src.real_data_loader import (
    analyze_macro_correlations,
    analyze_pce_regimes,
    analyze_yearend_calendar_events,
    load_real_market_panel,
    run_empirical_strategy_backtest,
)
from src.stress_simulator import run_yearend_holiday_stress_test
from src.visualizer import plot_all_charts


def _sig_status(p_val: float) -> str:
    if pd.isna(p_val):
        return "DATA_UNAVAILABLE"
    return "SIGNIFICANT (p<0.05)" if p_val < 0.05 else "NOT_SIGNIFICANT (p>=0.05)"


def build_claims_audit_table(
    events_df: pd.DataFrame,
    pce_stats: Dict[str, float],
    macro_corrs: Dict[str, float],
    bt_summary: pd.DataFrame,
    stress_df: pd.DataFrame,
) -> pd.DataFrame:
    """원문 13대 핵심 명제별 실증(80%) 및 스트레스 테스트(20%) 감사표 생성."""
    santa_kp = events_df["santa_rally_kospi_pct"].dropna()
    santa_t, santa_p = stats.ttest_1samp(santa_kp, 0.0) if len(santa_kp) >= 5 else (float("nan"), float("nan"))
    santa_wins = int((santa_kp > 0).sum())

    ex_div_kp = events_df["ex_div_kospi_pct"].dropna()
    ex_div_kq = events_df["ex_div_kosdaq_pct"].dropna()
    rec_days = events_df["ex_div_recovery_days"].dropna()
    tax_kq = events_df["tax_selling_kosdaq_pct"].dropna()
    jan1_kp = events_df["jan_first_kospi_pct"].dropna()
    decoup = events_df["decoupling_dec_pct"].dropna()

    hyean_row = bt_summary[bt_summary["strategy"].str.contains("Hyean")].iloc[0]
    kospi_row = bt_summary[bt_summary["strategy"].str.contains("100% KOSPI")].iloc[0]

    s1_mean = stress_df[stress_df["scenario"] == "S1_dovish_recovery"]["unhedged_equity_pct"].mean()
    s2_mean = stress_df[stress_df["scenario"] == "S2_hawkish_caution"]["unhedged_equity_pct"].mean()
    s3_mean = stress_df[stress_df["scenario"] == "S3_holiday_gap_shock"]["unhedged_equity_pct"].mean()
    outperf_mean = stress_df["hyean_outperf_pctp"].mean()
    outperf_win = (stress_df["hyean_outperf_pctp"] > 0).mean() * 100.0

    rows = [
        {
            "claim_id": "C01",
            "section": "1. 출발선 진단 · 근원 PCE 국면(코스피)",
            "claim": "끈적한 근원 PCE(>=2.8%) 국면에서 평시(<2.8%) 대비 코스피 기대수익률 변화 실증",
            "key_metric": f"Sticky {pce_stats['sticky_kospi_ann_pct']:+.2f}% vs Normal {pce_stats['normal_kospi_ann_pct']:+.2f}% (t={pce_stats['kospi_t_stat']:.2f}, p={pce_stats['kospi_p_value']:.4f})",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": _sig_status(pce_stats["kospi_p_value"]),
        },
        {
            "claim_id": "C02",
            "section": "1. 출발선 진단 · 근원 PCE 국면(코스닥)",
            "claim": "고물가·금리 경계 국면(근원 PCE >=2.8%)에서 성장주 비중이 높은 코스닥 취약성 실증",
            "key_metric": f"Sticky {pce_stats['sticky_kosdaq_ann_pct']:+.2f}% vs Normal {pce_stats['normal_kosdaq_ann_pct']:+.2f}% (t={pce_stats['kosdaq_t_stat']:.2f}, p={pce_stats['kosdaq_p_value']:.4f})",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": _sig_status(pce_stats["kosdaq_p_value"]),
        },
        {
            "claim_id": "C03",
            "section": "1. 출발선 진단 · 원/달러 환율 연동성",
            "claim": "원/달러 환율 변동과 코스피·코스닥 일별 수익률 간 음(-)의 상관관계 실증",
            "key_metric": f"코스피 r={macro_corrs['fx_kospi_r']:+.3f} (p={macro_corrs['fx_kospi_p']:.2e}), 코스닥 r={macro_corrs['fx_kosdaq_r']:+.3f}",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": _sig_status(macro_corrs["fx_kospi_p"]),
        },
        {
            "claim_id": "C04",
            "section": "1. 출발선 진단 · 미10년물·VIX 연동성",
            "claim": "미국 10년물 국채금리 변화 및 VIX 변동성과 코스피 수익률 연동성 실증",
            "key_metric": f"US10Y r={macro_corrs['us10y_kospi_r']:+.3f} (p={macro_corrs['us10y_kospi_p']:.2e}), VIX r={macro_corrs['vix_kospi_r']:+.3f} (p={macro_corrs['vix_kospi_p']:.2e})",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": _sig_status(macro_corrs["vix_kospi_p"]),
        },
        {
            "claim_id": "C05",
            "section": "1. 출발선 진단 · 코스피-코스닥 디커플링",
            "claim": "12월 대형주(코스피)와 중소형주(코스닥) 간 연말 수익률 차별화 실증",
            "key_metric": f"12월 코스피-코스닥 평균 스프레드 {decoup.mean():+.2f}%p (n={len(decoup)}년)",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": "EMPIRICAL_REPORTED",
        },
        {
            "claim_id": "C06",
            "section": "3. 수급 변수 · 양도세 회피 마감일(T-3)",
            "claim": "대주주 양도세 회피 매도 마감일(12월 T-3일) 코스닥 수급 변동성 및 평균 수익률 점검",
            "key_metric": f"코스닥 T-3일 평균 {tax_kq.mean():+.2f}% (표준편차 {tax_kq.std():.2f}%)",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": "EMPIRICAL_REPORTED",
        },
        {
            "claim_id": "C07",
            "section": "3. 수급 변수 · 배당락일(T-2) 수급 공방",
            "claim": "배당락일(12월 T-2일) 코스피 배당락 하방 압력 및 코스닥 상대 강세 여부 실증",
            "key_metric": f"코스피 {ex_div_kp.mean():+.2f}% vs 코스닥 {ex_div_kq.mean():+.2f}%",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": "EMPIRICAL_REPORTED",
        },
        {
            "claim_id": "C08",
            "section": "4. 포트폴리오 · 배당락 낙폭 회복 소요일",
            "claim": "배당락일 이후 코스피가 배당락 전 종가를 회복하는 데 걸리는 영업일 실증(최대 20일 추적)",
            "key_metric": f"평균 {rec_days.mean():.1f}영업일 / 중앙값 {rec_days.median():.1f}영업일 (회복 관측 n={len(rec_days)}년)",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": "EMPIRICAL_REPORTED",
        },
        {
            "claim_id": "C09",
            "section": "3. 수급 변수 · 산타 랠리 계절성",
            "claim": "2006~2026년 코스피 연말 산타 랠리(12월 마지막 5일 + 1월 첫 2일) 상승 빈도 및 유의성",
            "key_metric": f"{len(santa_kp)}년 중 {santa_wins}회 상승 ({santa_wins/len(santa_kp)*100:.1f}%), 평균 {santa_kp.mean():+.2f}% (t={santa_t:.2f}, p={santa_p:.4f})",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": _sig_status(santa_p),
        },
        {
            "claim_id": "C10",
            "section": "3. 수급 변수 · 신년 첫 거래일(T+1)",
            "claim": "연말 휴장 이후 신년 첫 거래일(1월 T+1일) 코스피 변동성 점검",
            "key_metric": f"신년 첫 거래일 코스피 평균 {jan1_kp.mean():+.2f}% (표준편차 {jan1_kp.std():.2f}%)",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": "EMPIRICAL_REPORTED",
        },
        {
            "claim_id": "C11",
            "section": "4. 장기 포트폴리오 방어 · 실제 백테스트",
            "claim": "혜안 매크로 방어 전략(코스피+달러+현금)의 코스피 100% 대비 MDD 및 위험조정성과 비교",
            "key_metric": f"혜안 MDD {hyean_row['max_drawdown_pct']:.2f}% / Sharpe {hyean_row['sharpe_ratio']:+.3f} vs 코스피 MDD {kospi_row['max_drawdown_pct']:.2f}%",
            "evidence_type": "EMPIRICAL_REAL_DATA",
            "status": "EMPIRICAL_REPORTED",
        },
        {
            "claim_id": "C12",
            "section": "2. 시나리오 · FOMC 의사록·휴장 갭 (S1~S3)",
            "claim": "12/31 FOMC 의사록 및 1/1 수출입 발표 휴장 공백 3대 시나리오별 5일 충격 추정",
            "key_metric": f"S1 {s1_mean:+.2f}% / S2 {s2_mean:+.2f}% / S3 {s3_mean:+.2f}% (가상 시나리오)",
            "evidence_type": "SCENARIO_STRESS_TEST",
            "status": "STRESS_MODELED",
        },
        {
            "claim_id": "C13",
            "section": "5. 리스크 관리 · 2,000경로 스트레스 방어",
            "claim": "휴장일 유동성 공백 스트레스 국면에서 방어 포트폴리오(주식50/달러20/현금30) 초과성과",
            "key_metric": f"평균 초과성과 {outperf_mean:+.2f}%p (방어 우위 {outperf_win:.1f}%, 2,000경로)",
            "evidence_type": "SCENARIO_STRESS_TEST",
            "status": "STRESS_MODELED",
        },
    ]
    return pd.DataFrame(rows)


def build_markdown_report(
    panel_len: int,
    start_str: str,
    end_str: str,
    claims_df: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    r_summary_text: str | None,
) -> str:
    lines = [
        "# 12월 5주차 시황 정량 검증 리포트 (80% 실제 데이터 / 20% 스트레스 테스트)",
        f"- **실증 데이터 기간**: `{start_str}` ~ `{end_str}` (`{panel_len:,}` 영업일, `yfinance` + FRED 실측치)",
        "- **검증 원칙**: 순환 검증 배제, `.shift(1)` 미래참조 차단, 통계적 유의성(p-value) 투명 보고",
        "",
        "## 0. 원문 13대 핵심 명제 실증·스트레스 감사표 (`all_yearend_claims_audit.csv`)",
        claims_df.to_markdown(index=False),
        "",
        "## 1. 5대 전략 실제 데이터 백테스트 요약 (`backtest_summary.csv`)",
        backtest_summary.to_markdown(index=False),
        "",
    ]

    if r_summary_text:
        lines.extend(["## 2. R 독립 교차검증 요약 (`yearend_r_summary.txt`)", "```text", r_summary_text.strip(), "```", ""])

    lines.extend(
        [
            "## 한계와 가정 (Limitations & Assumptions)",
            "1. `EMPIRICAL_REAL_DATA` 항목은 실제 공개 시장 데이터(`yfinance`, FRED)에 기반하나, 거래비용·세금·체결 슬리피지는 반영하지 않았습니다.",
            "2. `SCENARIO_STRESS_TEST` 항목(12/31 FOMC 의사록 및 1/1 수출입 발표 휴장 공백 갭 충격)은 공개 원천 데이터가 없는 미래 이벤트이므로 가상 시나리오 가정으로 분리하여 모델링했습니다.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/study_config.yaml")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--r-summary", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 80% 실제 데이터 파이프라인
    panel = load_real_market_panel(cfg)
    events_df = analyze_yearend_calendar_events(panel)
    pce_stats = analyze_pce_regimes(panel, cfg["real_data"]["sticky_pce_threshold_yoy"])
    macro_corrs = analyze_macro_correlations(panel)
    _, bt_summary = run_empirical_strategy_backtest(
        panel,
        rf_annual=cfg["real_data"]["risk_free_rate_annual"],
        sticky_pce_th=cfg["real_data"]["sticky_pce_threshold_yoy"],
    )

    # 2. 20% 가상 스트레스 테스트 파이프라인
    stress_df = run_yearend_holiday_stress_test(panel, cfg)

    # 3. 감사표 생성 및 전체 산출물 저장
    claims_df = build_claims_audit_table(events_df, pce_stats, macro_corrs, bt_summary, stress_df)

    panel.to_csv(out_dir / "empirical_market_panel.csv")
    events_df.to_csv(out_dir / "empirical_yearend_events.csv", index=False)
    claims_df.to_csv(out_dir / "all_yearend_claims_audit.csv", index=False)
    bt_summary.to_csv(out_dir / "backtest_summary.csv", index=False)
    stress_df.to_csv(out_dir / "mc_yearend_stress_paths.csv", index=False)

    plot_all_charts(events_df, pce_stats, stress_df, bt_summary, out_dir)

    r_text = None
    if args.r_summary and Path(args.r_summary).exists():
        r_text = Path(args.r_summary).read_text(encoding="utf-8")

    report = build_markdown_report(
        panel_len=len(panel),
        start_str=panel.index.min().strftime("%Y-%m-%d"),
        end_str=panel.index.max().strftime("%Y-%m-%d"),
        claims_df=claims_df,
        backtest_summary=bt_summary,
        r_summary_text=r_text,
    )
    (out_dir / "verification_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
