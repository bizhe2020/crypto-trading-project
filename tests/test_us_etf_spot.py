from __future__ import annotations

import pandas as pd
import pytest

from research.basket_legs.us_etf_spot_study import simulate_us_etf_basket
from scripts.ops.us_etf_signal import build_spot_plan
from strategy.trend_vote import signal_target


def _make_df(dates: pd.DatetimeIndex, opens: list[float], lows: list[float], closes: list[float], adjcloses: list[float] | None = None) -> pd.DataFrame:
    adj = closes if adjcloses is None else adjcloses
    c = pd.Series(closes, index=dates, dtype=float)
    a = pd.Series(adj, index=dates, dtype=float)
    factor = a / c
    return pd.DataFrame(
        {
            "open": pd.Series(opens, index=dates, dtype=float),
            "high": pd.Series(closes, index=dates, dtype=float),
            "low": pd.Series(lows, index=dates, dtype=float),
            "close": c,
            "adjclose": a,
            "tr_open": pd.Series(opens, index=dates, dtype=float) * factor,
            "tr_low": pd.Series(lows, index=dates, dtype=float) * factor,
            "tr_close": a,
        },
        index=dates,
    )


def test_no_lookahead_future_close_mutation() -> None:
    dates = pd.bdate_range("2025-01-01", periods=210)
    closes_a = [100.0 + i * 0.2 for i in range(210)]
    closes_b = list(closes_a)
    closes_b[-1] = 10.0  # 突变最后一日收盘，不应影响 t-1 信号和 t 日开盘决策

    df_a = _make_df(dates, closes_a, [x * 0.99 for x in closes_a], closes_a)
    df_b = _make_df(dates, closes_a, [x * 0.99 for x in closes_a], closes_b)
    cash_df = _make_df(dates, [80.0] * 210, [80.0] * 210, [80.0] * 210)

    v_a = signal_target(df_a["tr_close"], "sma200").shift(1).fillna(0.0)
    v_b = signal_target(df_b["tr_close"], "sma200").shift(1).fillna(0.0)

    assert v_a.iloc[-1] == v_b.iloc[-1]
    assert v_a.iloc[:-1].equals(v_b.iloc[:-1])

    res_a = simulate_us_etf_basket({"QQQ": df_a}, {"QQQ": v_a}, cash_df, {"QQQ": 1.0}, multiplier=1.0)
    res_b = simulate_us_etf_basket({"QQQ": df_b}, {"QQQ": v_b}, cash_df, {"QQQ": 1.0}, multiplier=1.0)
    assert res_a["equity"].iloc[:-1].equals(res_b["equity"].iloc[:-1])


def test_idle_cash_sweep_and_zero_borrowing_when_unlevered() -> None:
    dates = pd.bdate_range("2026-01-02", periods=6)
    qqq = _make_df(dates, [500.0] * 6, [495.0] * 6, [500.0] * 6)
    gld = _make_df(dates, [300.0] * 6, [298.0] * 6, [300.0] * 6)
    # SHY 含分红每天稳定涨 1%（仅用于清晰检验）
    shy_adj = [80.0 * (1.01 ** i) for i in range(6)]
    shy = _make_df(dates, [80.0] * 6, [80.0] * 6, [80.0] * 6, adjcloses=shy_adj)

    votes_zero = {"QQQ": pd.Series(0.0, index=dates), "GLD": pd.Series(0.0, index=dates)}
    res = simulate_us_etf_basket(
        {"QQQ": qqq, "GLD": gld},
        votes_zero,
        shy,
        {"QQQ": 0.7, "GLD": 0.3},
        multiplier=1.0,
        fee_bps=2.0,
    )
    assert (res["borrowed"] == 0.0).all()
    assert res["cum_interest"] == 0.0
    assert res["rebal_days"] == 0
    # 扣一次 2bp 买入手续费后，随 SHY adjclose 复利增长
    expected_final = (1.0 / 1.0002) * (shy_adj[-1] / shy_adj[0])
    assert res["equity"].iloc[-1] == pytest.approx(expected_final, rel=1e-6)

    # 再测部分持仓小幅加仓（<2% 现金带）时，仍应先卖 SHY 而不借融资
    votes_small = {
        "QQQ": pd.Series(0.0, index=dates),
        "GLD": pd.Series([0.0, 0.2, 0.2, 0.4, 0.4, 0.4], index=dates),
    }
    res2 = simulate_us_etf_basket(
        {"QQQ": qqq, "GLD": gld},
        votes_small,
        shy,
        {"QQQ": 0.9, "GLD": 0.1},  # GLD 权重 10%，vote 0.2->0.4 仅增仓 2% 权益，<= 2% 现金带
        multiplier=1.0,
        fee_bps=2.0,
    )
    assert (res2["borrowed"] == 0.0).all()


def test_margin_interest_and_intraday_margin_call_detection() -> None:
    dates = pd.bdate_range("2026-02-02", periods=5)
    opens = [100.0, 100.0, 100.0, 100.0, 100.0]
    lows = [99.0, 99.0, 58.0, 99.0, 99.0]  # 第 3 天盘中急跌 -42%：权益 1.0 - 0.84 = 0.16, 市值 1.16, ratio = 13.8% < 25%
    closes = [100.0] * 5
    qqq = _make_df(dates, opens, lows, closes)
    cash_df = _make_df(dates, [80.0] * 5, [80.0] * 5, [80.0] * 5)
    votes = {"QQQ": pd.Series(1.0, index=dates)}

    res_rate = simulate_us_etf_basket(
        {"QQQ": qqq},
        votes,
        cash_df,
        {"QQQ": 1.0},
        multiplier=2.0,
        fee_bps=2.0,
        margin_rate_series=0.10,
    )
    res_free = simulate_us_etf_basket(
        {"QQQ": qqq},
        votes,
        cash_df,
        {"QQQ": 1.0},
        multiplier=2.0,
        fee_bps=2.0,
        margin_rate_series=0.0,
    )
    assert res_rate["borrowed"].iloc[0] > 0.99
    assert res_rate["cum_interest"] > 0.0
    assert res_rate["equity"].iloc[-1] < res_free["equity"].iloc[-1]
    assert len(res_rate["margin_calls_25"]) == 1
    assert res_rate["margin_calls_25"][0] == str(dates[2].date())
    assert len(res_rate["margin_calls_30"]) >= 1


def test_build_spot_plan_orders_exit_band_and_margin() -> None:
    signals = {
        "QQQ": {"signal_date": "2026-12-04", "close": 650.0, "sma200": 680.0, "vote": 0.0, "rule": "sma200"},
        "GLD": {"signal_date": "2026-12-04", "close": 350.0, "vote": 1.0, "rule": "v5"},
    }
    prices = {"QQQ": 650.0, "GLD": 350.0, "SHY": 80.0}
    weights = {"QQQ": 0.7, "GLD": 0.3}

    # 1) QQQ vote=0 清仓、GLD 从 0 建仓 30%，剩余全部进 SHY；且 SELL 必须在 BUY 之前
    plan = build_spot_plan(
        capital=10000.0,
        signals=signals,
        prices=prices,
        weights=weights,
        current_shares={"QQQ": 10, "GLD": 0, "SHY": 0},
        cash_etf="SHY",
        multiplier=1.0,
        band=0.10,
    )
    assert plan["legs"]["QQQ"]["target_shares"] == 0
    assert plan["legs"]["GLD"]["target_shares"] == 8  # floor(3000 / 350) = 8 ($2800)
    assert plan["cash_leg"]["target_shares"] == 90  # floor((10000 - 2800) / 80) = 90 ($7200)
    assert plan["margin_required_usd"] == 0.0
    assert [a["side"] for a in plan["actions"]] == ["SELL", "BUY", "BUY"]
    assert plan["actions"][0]["symbol"] == "QQQ"

    # 2) GLD 现有 9 股 ($3150)，目标 $3000，偏离 $150 <= 10% * $3000 ($300) → within_band 不调仓
    signals["QQQ"]["vote"] = 1.0
    plan_band = build_spot_plan(
        capital=10000.0,
        signals=signals,
        prices=prices,
        weights=weights,
        current_shares={"QQQ": 10, "GLD": 9, "SHY": 0},
        cash_etf="SHY",
        multiplier=1.0,
        band=0.10,
    )
    assert plan_band["legs"]["QQQ"]["reason"] == "within_band"
    assert plan_band["legs"]["GLD"]["reason"] == "within_band"
    assert plan_band["legs"]["QQQ"]["delta_shares"] == 0
    assert plan_band["legs"]["GLD"]["delta_shares"] == 0

    # 3) 1.5x 融资开仓：总目标 $15,000，现金 ETF 归零且需融资 > 0
    plan_margin = build_spot_plan(
        capital=10000.0,
        signals=signals,
        prices=prices,
        weights=weights,
        current_shares={"QQQ": 0, "GLD": 0, "SHY": 100},
        cash_etf="SHY",
        multiplier=1.5,
        band=0.10,
    )
    assert plan_margin["cash_leg"]["target_shares"] == 0
    assert plan_margin["margin_required_usd"] > 0.0
    assert plan_margin["actions"][0]["side"] == "SELL"
    assert plan_margin["actions"][0]["symbol"] == "SHY"
