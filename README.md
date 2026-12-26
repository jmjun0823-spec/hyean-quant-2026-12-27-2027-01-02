# hyean-yearend-pce-dividend-quant-2026

2026년 12월 5주차(12/27~1/2) 시황 분석의 핵심 변수를 **80% 실제 시장 데이터(`yfinance` + FRED)**와 **20% 가상 시나리오 스트레스 테스트**로 분리해 검증하는 Python·R 교차검증 저장소입니다.

## 주요 산출물 (`outputs/`)
- `all_yearend_claims_audit.csv`: 원문 9대 핵심 명제별 실증·스트레스 테스트 감사표
- `backtest_summary.csv`: 5대 전략 실제 데이터 장기 백테스트 요약표 (CAGR, Vol, Sharpe, MDD, Calmar)
- `empirical_market_panel.csv` / `empirical_yearend_events.csv`: 2006~2026년 실제 시장 패널 및 연말 캘린더 이벤트 데이터
- `mc_yearend_stress_paths.csv`: 휴장일 유동성 공백 2,000경로 스트레스 테스트 결과
- `chart_1` ~ `chart_4`: 실증 및 스트레스 테스트 시각화 차트 4종
- `verification_report.md` / `yearend_r_summary.txt`: 종합 리포트 및 R 교차검증 요약

## 실행 방법
```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/yearend_cross_validation.R outputs/empirical_yearend_events.csv outputs/mc_yearend_stress_paths.csv outputs/yearend_r_summary.txt
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/yearend_r_summary.txt
pytest -v
