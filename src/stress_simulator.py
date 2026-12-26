from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def run_yearend_holiday_stress_test(panel: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """
    [가상 시나리오 스트레스 테스트 - 20% 모듈]
    연말 배당락(12/29) 및 휴장 중 FOMC 의사록(12/31) + 1/1 수출입 발표에 따른
    유동성 공백 갭 리스크를 실제 코스피 일별 변동성에 보정하여 2,000경로 시뮬레이션합니다.
    """
    seed = cfg["project"]["random_seed"]
    rng = np.random.default_rng(seed)

    stress_cfg = cfg["stress_scenarios"]
    n_paths = int(stress_cfg["n_paths"])
    horizon = int(stress_cfg["horizon_days"])

    real_daily_vol_pct = float(panel["kospi_ret"].std() * 100.0)
    scenarios = stress_cfg["scenarios"]

    rows = []
    for path_id in range(1, n_paths + 1):
        scen_key = rng.choice(list(scenarios.keys()), p=[0.30, 0.45, 0.25])
        sc = scenarios[scen_key]
        gap_shock = rng.normal(sc["mean_gap_pct"], real_daily_vol_pct * sc["vol_mult"])
        fx_shock = rng.normal(sc["fx_shock_pct"], 0.45)
        liquidity_drag = abs(rng.normal(0.15 * sc["vol_mult"], 0.12))

        daily_noise = rng.normal(0.0, real_daily_vol_pct, size=horizon).sum()
        unhedged_ret = gap_shock + daily_noise - liquidity_drag
        hedged_ret = 0.50 * (gap_shock + daily_noise) + 0.20 * fx_shock + 0.30 * (0.025 / 252 * horizon * 100)
        outperf = hedged_ret - unhedged_ret

        rows.append(
            {
                "path_id": path_id,
                "scenario": scen_key,
                "scenario_label": sc["label"],
                "gap_shock_pct": round(float(gap_shock), 4),
                "fx_shock_pct": round(float(fx_shock), 4),
                "liquidity_drag_pct": round(float(liquidity_drag), 4),
                "unhedged_equity_pct": round(float(unhedged_ret), 4),
                "hyean_defense_pct": round(float(hedged_ret), 4),
                "hyean_outperf_pctp": round(float(outperf), 4),
            }
        )

    return pd.DataFrame(rows)
