from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.hidden_risks_10x_shield_study import (  # noqa: E402
    build_fortress_core_weights,
    compute_rolling_dd_multiplier,
    map_to_1x_spot_replica,
    run_adversarial_counterexamples,
    run_study,
    simulate_rolling_dd_shield,
)
from research.basket_legs.mdd30_optimizer import load_fred_t1  # noqa: E402
from research.basket_legs.qqq_shy_param_search import load_dgs2_t1  # noqa: E402
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR, load_tr_daily  # noqa: E402
from scripts.ops.us_etf_signal import compute_fortress_shield_signals  # noqa: E402


def test_prefix_truncation_causality_invariance() -> None:
    """严格无前视检查：任意截断未来行情，截至截断日的权重与闭环护盾净值必须比特级一致 (atol=1e-12)。"""
    d = DEFAULT_DATA_DIR
    dfs = {s: load_tr_daily(d / f"{s}-1d-tr.feather") for s in ["SOXX", "QQQ", "XLK", "GLD", "TLT", "BIL", "SHY"]}
    vix = load_tr_daily(d / "VIX-1d-tr.feather")
    vix3m = load_tr_daily(d / "VIX3M-1d-tr.feather")
    cal = dfs["QQQ"].index
    for s in ["SOXX", "XLK", "GLD", "TLT", "SHY"]:
        cal = cal.intersection(dfs[s].index)
    cal = cal.sort_values()

    s_tr = dfs["SOXX"]["tr_close"].reindex(cal)
    q_tr = dfs["QQQ"]["tr_close"].reindex(cal)
    k_tr = dfs["XLK"]["tr_close"].reindex(cal)
    g_tr = dfs["GLD"]["tr_close"].reindex(cal)
    t_tr = dfs["TLT"]["tr_close"].reindex(cal)
    dgs2 = load_dgs2_t1(d / "DGS2.csv", cal)
    dgs10 = load_fred_t1(d / "DGS10.csv", cal)
    vts = (vix["close"] / vix3m["close"]).reindex(cal).ffill()

    cash_s = dfs["BIL"].reindex(cal).ffill()
    na_b = cash_s["tr_close"].isna()
    for col in cash_s.columns:
        cash_s.loc[na_b, col] = dfs["SHY"].reindex(cal).loc[na_b, col]
    ad1x = {s: dfs[s].reindex(cal) for s in ["SOXX", "QQQ", "XLK", "GLD", "TLT"]}

    w_full = build_fortress_core_weights(cal, s_tr, q_tr, k_tr, g_tr, t_tr, dgs2, dgs10, vts, fortress=True)
    w_1x_full = map_to_1x_spot_replica(w_full, 0.088)
    sim_full = simulate_rolling_dd_shield(
        ad1x, cash_s, w_1x_full, soft_dd=0.015, hard_dd=0.032, m_floor=0.25, win_dd=180
    )

    for cut in (1600, 3200, 4600):
        sub_cal = cal[:cut]
        w_cut = build_fortress_core_weights(
            sub_cal,
            s_tr.iloc[:cut],
            q_tr.iloc[:cut],
            k_tr.iloc[:cut],
            g_tr.iloc[:cut],
            t_tr.iloc[:cut],
            dgs2.iloc[:cut],
            dgs10.iloc[:cut],
            vts.iloc[:cut],
            fortress=True,
        )
        np.testing.assert_allclose(
            w_cut.to_numpy(dtype=float),
            w_full.iloc[:cut].to_numpy(dtype=float),
            atol=1e-12,
            rtol=0.0,
        )

        w_1x_cut = map_to_1x_spot_replica(w_cut, 0.088)
        ad1x_cut = {s: df.iloc[:cut] for s, df in ad1x.items()}
        sim_cut = simulate_rolling_dd_shield(
            ad1x_cut, cash_s.iloc[:cut], w_1x_cut, soft_dd=0.015, hard_dd=0.032, m_floor=0.25, win_dd=180
        )
        np.testing.assert_allclose(
            sim_cut["equity"].to_numpy(dtype=float),
            sim_full["equity"].iloc[:cut].to_numpy(dtype=float),
            atol=1e-12,
            rtol=0.0,
        )


def test_adversarial_counterexamples_break_fam5_and_pass_shield() -> None:
    """形式化定理反例 C1..C4：原策略触发毁灭性回撤，10x 护盾将每个反例回撤压制 >=10 倍。"""
    ce = run_adversarial_counterexamples()
    assert ce["C1_1987_BlackMonday_Gap"]["fam5_ultra"]["mdd_pct"] > 60.0
    assert ce["C2_ZeroDrift_Sawtooth_3Y"]["fam5_ultra"]["mdd_pct"] > 75.0
    assert ce["C4_2000_2002_RateCut_Bear"]["fam5_ultra"]["mdd_pct"] > 55.0

    for k, row in ce.items():
        assert row["mdd_reduction_vs_ultra"] >= 10.0, f"{k} reduction {row['mdd_reduction_vs_ultra']} < 10x"
        assert row["fortress_1xspot_10xshield"]["mdd_pct"] <= 6.2
    assert ce["C2_ZeroDrift_Sawtooth_3Y"]["fortress_1xspot_10xshield"]["ret_pct"] > 5.0
    assert ce["C4_2000_2002_RateCut_Bear"]["fortress_1xspot_10xshield"]["ret_pct"] > 2.0


def test_full_study_10x_risk_reduction_c6_and_theorem6() -> None:
    """实证验证 2010–2026 / 2007–2026(含GFC) / T+1 全维度风险下降 >=10x，以及 C6 现金锁死与定理 6。"""
    res = run_study(DEFAULT_DATA_DIR, save_json=False)
    factors = res["risk_reduction_factors_10x_shield_vs_fam5_ultra"]
    for key, val in factors.items():
        assert val >= 10.0, f"risk reduction factor {key}={val} failed >=10.0x"

    shield = res["models"]["Fortress_1xSpot_10xShield"]
    assert shield["is_1x_spot_only"] is True
    assert shield["real_2010_2026"]["mdd_pct"] <= 3.5
    assert shield["full_2007_2026_incl_gfc"]["mdd_pct"] <= 3.5
    assert shield["t1_open_10bp"]["mdd_pct"] <= 4.2
    assert shield["real_2010_2026"]["cvar99_pct"] <= 0.95
    assert shield["modern_2022_2026"]["cagr_pct"] >= 7.5

    # Theorem 6 ceteris paribus at alpha=0.088: 1x Spot+BIL beats 3x ETF+BIL on MDD, Sharpe, Calmar, UI, CVaR99
    t6 = res["theorem6_spot1x_vs_naive10pct_3x"]
    m3 = t6["ceteris_paribus_fortress_3x_alpha088"]
    m1 = t6["ceteris_paribus_fortress_1x_spot_alpha088"]
    assert m1["mdd_pct"] < m3["mdd_pct"]
    assert m1["sharpe"] > m3["sharpe"]
    assert m1["calmar"] > m3["calmar"]
    assert m1["ulcer_index"] < m3["ulcer_index"]
    assert m1["cvar99_pct"] < m3["cvar99_pct"]

    # C6 textbook hard-zero CPPI gets permanently cash-locked in ZIRP (>400 days locked, >2000 days UW)
    c6 = res["counterexample_c6_zirp_cashlock"]
    assert c6["cash_locked_trading_days"] >= 400
    assert c6["textbook_hard_cppi"]["max_underwater_cal_days"] >= 2000
    assert c6["rolling_non_locked_shield"]["cagr_pct"] > c6["textbook_hard_cppi"]["cagr_pct"] + 1.5


def test_fortress_shield_cli_and_dd_multiplier_parity() -> None:
    """验证 CLI --profile fortress_shield 与闭环回撤乘数、信号矩阵对齐。"""
    assert compute_rolling_dd_multiplier(0.010, soft_dd=0.015, hard_dd=0.032, m_floor=0.25) == 1.0
    assert compute_rolling_dd_multiplier(0.050, soft_dd=0.015, hard_dd=0.032, m_floor=0.25) == 0.25
    mid = compute_rolling_dd_multiplier(0.0235, soft_dd=0.015, hard_dd=0.032, m_floor=0.25)
    assert abs(mid - 0.625) < 1e-12

    sig0, _ = compute_fortress_shield_signals(DEFAULT_DATA_DIR, risk_tier="10x_cut", rolling_dd=0.0)
    assert sig0["meta"]["shield_multiplier"] == 1.0

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ops" / "us_etf_signal.py"),
            "--profile",
            "fortress_shield",
            "--risk-tier",
            "10x_cut",
            "--capital",
            "1000000",
            "--rolling-dd",
            "0.0235",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["risk_tier"] == "10x_cut"
    assert payload["is_1x_spot"] is True
    assert abs(payload["signals"]["meta"]["shield_multiplier"] - 0.625) < 1e-6
    assert abs(payload["total_invested_usd"] + payload["residual_cash_usd"] - 1_000_000.0) < 0.05
    assert payload["margin_required_usd"] == 0.0
