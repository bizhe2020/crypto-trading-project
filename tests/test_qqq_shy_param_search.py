from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.basket_legs.qqq_shy_param_search import build_qqq_shy_weights, simulate_qqq_shy


def _make_df(
    dates: pd.DatetimeIndex,
    opens: list[float],
    lows: list[float],
    closes: list[float],
) -> pd.DataFrame:
    o = pd.Series(opens, index=dates, dtype=float)
    l = pd.Series(lows, index=dates, dtype=float)
    c = pd.Series(closes, index=dates, dtype=float)
    return pd.DataFrame(
        {
            "open": o,
            "high": c,
            "low": l,
            "close": c,
            "adjclose": c,
            "tr_open": o,
            "tr_low": l,
            "tr_close": c,
        },
        index=dates,
    )


def test_no_lookahead_qqq_and_dgs2() -> None:
    dates = pd.bdate_range("2025-01-01", periods=220)
    closes_a = [100.0 + i * 0.25 for i in range(220)]
    closes_b = list(closes_a)
    closes_b[-1] = 10.0  # 突变最后一日 QQQ 收盘

    dgs_a = pd.Series([4.0 + i * 0.01 for i in range(220)], index=dates).shift(1)
    dgs_b = dgs_a.copy()
    dgs_b.iloc[-1] = 10.0  # 突变最后一日 DGS2_T-1

    qqq_a = _make_df(dates, closes_a, [x * 0.99 for x in closes_a], closes_a)
    qqq_b = _make_df(dates, closes_a, [x * 0.99 for x in closes_a], closes_b)
    shy = _make_df(dates, [80.0] * 220, [80.0] * 220, [80.0] * 220)

    w_a = build_qqq_shy_weights(
        qqq_a["tr_close"], dgs_a, max_lev=2.0, sma_buf=0.03, off_mult=0.5, rv_win=12, target_vol=0.4, dgs_win=105, dgs_bp=55, dgs_mode="and"
    )
    w_b = build_qqq_shy_weights(
        qqq_b["tr_close"], dgs_b, max_lev=2.0, sma_buf=0.03, off_mult=0.5, rv_win=12, target_vol=0.4, dgs_win=105, dgs_bp=55, dgs_mode="and"
    )
    assert w_a.equals(w_b)

    sim_a = simulate_qqq_shy(qqq_a, shy, w_a, band_pp=0.1, fee_bps=5.0, margin_rate=0.04)
    sim_b = simulate_qqq_shy(qqq_b, shy, w_b, band_pp=0.1, fee_bps=5.0, margin_rate=0.04)
    assert sim_a["equity"].iloc[:-1].equals(sim_b["equity"].iloc[:-1])


def test_dgs2_filter_and_vs_or_modes() -> None:
    dates = pd.bdate_range("2025-01-01", periods=220)
    # 持续上涨，始终处于 SMA200 上方（risk_off == False）
    closes = [100.0 + i * 0.5 for i in range(220)]
    qqq = _make_df(dates, closes, closes, closes)

    dgs_t1 = pd.Series(4.0, index=dates)
    dgs_t1.iloc[-5:] = 5.0  # 105 日升幅 +100 bp > 55 bp

    w_and = build_qqq_shy_weights(qqq["tr_close"], dgs_t1, max_lev=2.0, sma_buf=0.0, off_mult=0.0, dgs_win=105, dgs_bp=55, dgs_mode="and")
    w_or = build_qqq_shy_weights(qqq["tr_close"], dgs_t1, max_lev=2.0, sma_buf=0.0, off_mult=0.0, dgs_win=105, dgs_bp=55, dgs_mode="or")

    assert w_and.iloc[-1] == 2.0
    assert w_or.iloc[-1] == 0.0

    # 当跌破 SMA200 且 off_mult=0.5 时，and 模式也会将仓位打到 0.0
    closes_drop = list(closes)
    closes_drop[-3:] = [50.0, 50.0, 50.0]
    qqq_drop = _make_df(dates, closes_drop, closes_drop, closes_drop)
    w_and_off = build_qqq_shy_weights(
        qqq_drop["tr_close"], dgs_t1, max_lev=2.0, sma_buf=0.0, off_mult=0.5, dgs_win=105, dgs_bp=55, dgs_mode="and"
    )
    w_no_dgs = build_qqq_shy_weights(
        qqq_drop["tr_close"], dgs_t1, max_lev=2.0, sma_buf=0.0, off_mult=0.5, dgs_win=105, dgs_bp=None, dgs_mode="and"
    )
    assert w_no_dgs.iloc[-1] == 1.0
    assert w_and_off.iloc[-1] == 0.0


def test_wide_deadband_suppresses_small_changes() -> None:
    dates = pd.bdate_range("2026-01-02", periods=5)
    qqq = _make_df(dates, [100.0] * 5, [100.0] * 5, [100.0] * 5)
    shy = _make_df(dates, [80.0] * 5, [80.0] * 5, [80.0] * 5)

    # 第 1 天建仓 1.0；第 2-3 天微调到 1.2 / 0.8（差 <= 0.325）应不调仓；第 4 天变 1.5（差 0.5 > 0.325）调仓；第 5 天归 0 全平
    w = pd.Series([1.0, 1.2, 0.8, 1.5, 0.0], index=dates)
    sim = simulate_qqq_shy(qqq, shy, w, band_pp=0.325, fee_bps=5.0, margin_rate=0.04)
    assert sim["rebal_days"] == 3


def test_max_lev_cap_and_margin_interest_charge() -> None:
    dates = pd.bdate_range("2025-01-01", periods=215)
    # 极低波动稳步上涨：target_vol / rv 很大，必须被 max_lev=2.0 封顶
    closes = [100.0 * (1.001 ** i) for i in range(215)]
    qqq = _make_df(dates, closes, [x * 0.999 for x in closes], closes)
    shy = _make_df(dates, [80.0] * 215, [80.0] * 215, [80.0] * 215)

    w = build_qqq_shy_weights(qqq["tr_close"], None, max_lev=2.0, sma_buf=0.0, off_mult=0.0, rv_win=12, target_vol=0.40)
    assert w.max() == pytest.approx(2.0)
    assert (w <= 2.0 + 1e-12).all()

    sim_4pct = simulate_qqq_shy(qqq, shy, w, band_pp=0.10, fee_bps=5.0, margin_rate=0.04)
    sim_0pct = simulate_qqq_shy(qqq, shy, w, band_pp=0.10, fee_bps=5.0, margin_rate=0.0)
    assert sim_4pct["cum_interest"] > 0.0
    assert sim_4pct["equity"].iloc[-1] < sim_0pct["equity"].iloc[-1]
    assert sim_4pct["avg_gross_expo"] <= 2.05
