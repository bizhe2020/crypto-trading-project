from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.basket_legs.mdd30_optimizer import (
    SPLIT_KEYS,
    _build_macro_brakes,
    build_family_weights,
    compute_vol,
    dual_speed_trend,
    eval_splits,
    fast_eval_splits,
    precompute_sim_prices,
    precompute_window_bounds,
    simulate_multi_asset_etf,
)
from research.basket_legs.qqq_shy_param_search import _sma200_hysteresis_off, load_dgs2_t1
from scripts.ops.us_etf_signal import build_mdd30_plan, compute_mdd30_signals
from strategy.trend_vote import signal_target, vote_target


def _make_ohlcv_df(dates: pd.DatetimeIndex, closes: np.ndarray, *, open_shift: float = 0.999, low_mult: float = 0.985) -> pd.DataFrame:
    c = pd.Series(closes, index=dates, dtype=float)
    o = pd.Series(closes * open_shift, index=dates, dtype=float)
    low = pd.Series(closes * low_mult, index=dates, dtype=float)
    return pd.DataFrame(
        {
            "open": o,
            "high": c * 1.005,
            "low": low,
            "close": c,
            "adjclose": c,
            "tr_open": o,
            "tr_low": low,
            "tr_close": c,
        },
        index=dates,
    )


def _build_pre_dict(
    cal: pd.DatetimeIndex,
    dfs: dict[str, pd.DataFrame],
    dgs2: pd.Series,
    dgs10: pd.Series,
    vix: pd.DataFrame,
    vix3m: pd.DataFrame,
) -> dict[str, object]:
    vts = (vix["close"] / vix3m["close"]).reindex(cal).ffill()
    rq = dfs["QQQ"]["tr_close"].pct_change().fillna(0.0)
    rg = dfs["GLD"]["tr_close"].pct_change().fillna(0.0)
    return {
        "index": cal,
        "qqq_sma_na": dfs["QQQ"]["tr_close"].rolling(200).mean().isna().to_numpy(dtype=bool),
        "qqq_off": {buf: _sma200_hysteresis_off(dfs["QQQ"]["tr_close"], buf) for buf in (0.0, 0.03)},
        "vols": {
            "QQQ": {vk: compute_vol(dfs["QQQ"]["tr_close"], vk).to_numpy(dtype=float) for vk in ("rv12", "rv20", "dv20")},
            "GLD": {"rv20": compute_vol(dfs["GLD"]["tr_close"], "rv20").to_numpy(dtype=float)},
            "TLT": {"rv20": compute_vol(dfs["TLT"]["tr_close"], "rv20").to_numpy(dtype=float)},
            "XLE": {"rv20": compute_vol(dfs["XLE"]["tr_close"], "rv20").to_numpy(dtype=float)},
        },
        "cov_qg": {
            "qq": np.nan_to_num((rq.rolling(20).var(ddof=1) * 252.0).to_numpy(dtype=float)),
            "gg": np.nan_to_num((rg.rolling(20).var(ddof=1) * 252.0).to_numpy(dtype=float)),
            "qg": np.nan_to_num((rq.rolling(20).cov(rg, ddof=1) * 252.0).to_numpy(dtype=float)),
        },
        "gld_sig": {"v5": vote_target(dfs["GLD"]["tr_close"])},
        "trends": {
            "TLT": {"sma200": signal_target(dfs["TLT"]["tr_close"], "sma200"), "dual": dual_speed_trend(dfs["TLT"]["tr_close"])},
            "XLE": {"sma200": signal_target(dfs["XLE"]["tr_close"], "sma200"), "dual": dual_speed_trend(dfs["XLE"]["tr_close"])},
        },
        "brakes": _build_macro_brakes(cal, dgs2, dgs10, vts),
    }


def test_simulate_pre_prices_exact_parity() -> None:
    dates = pd.bdate_range("2025-01-01", periods=260)
    t = np.arange(len(dates), dtype=float)
    qqq = _make_ohlcv_df(dates, 500.0 + 0.5 * t + 12.0 * np.sin(t / 7.0))
    gld = _make_ohlcv_df(dates, 250.0 + 0.25 * t + 6.0 * np.cos(t / 9.0))
    shy = _make_ohlcv_df(dates, 80.0 * (1.00015 ** t), open_shift=1.0, low_mult=0.999)

    w_df = pd.DataFrame(
        {
            "QQQ": np.clip(0.9 + 0.7 * np.sin(t / 11.0), 0.0, 1.5),
            "GLD": np.clip(0.4 + 0.2 * np.cos(t / 13.0), 0.0, 0.7),
        },
        index=dates,
    )
    dfs = {"QQQ": qqq, "GLD": gld}
    px_cache = precompute_sim_prices(dfs, shy, cal=dates)

    for mode in ("open", "close"):
        sim_direct = simulate_multi_asset_etf(
            dfs, shy, w_df, max_gross_lev=2.0, band_pp=0.15, fee_bps=5.0, margin_rate=0.04, exec_mode=mode, pre_prices=None
        )
        sim_cached = simulate_multi_asset_etf(
            dfs, shy, w_df, max_gross_lev=2.0, band_pp=0.15, fee_bps=5.0, margin_rate=0.04, exec_mode=mode, pre_prices=px_cache
        )
        assert sim_direct["rebal_days"] == sim_cached["rebal_days"]
        assert sim_direct["cum_fees"] == pytest.approx(sim_cached["cum_fees"], abs=1e-12)
        assert sim_direct["cum_interest"] == pytest.approx(sim_cached["cum_interest"], abs=1e-12)
        assert np.allclose(sim_direct["equity_arr"], sim_cached["equity_arr"], rtol=0.0, atol=1e-12)


def test_fast_eval_splits_parity() -> None:
    dates = pd.bdate_range("2006-06-01", "2026-12-04")
    rng = np.random.default_rng(42)
    rets = 0.0005 + 0.012 * rng.standard_normal(len(dates))
    eq_arr = np.cumprod(1.0 + rets)
    eq_s = pd.Series(eq_arr, index=dates)

    mc25_idx = [150, 4200]
    mc30_idx = [150, 3100, 4200]
    mc25 = [str(dates[i].date()) for i in mc25_idx]
    mc30 = [str(dates[i].date()) for i in mc30_idx]

    bounds = precompute_window_bounds(dates)
    fast = fast_eval_splits(eq_arr, mc25_idx, mc30_idx, bounds)
    slow = eval_splits(eq_s, mc25, mc30)

    assert fast["mc25_total"] == slow["mc25_total"]
    assert fast["mc30_total"] == slow["mc30_total"]
    assert fast["mc25_pre25"] == slow["mc25_pre25"]
    for key in SPLIT_KEYS:
        assert fast[key] == slow[key], f"Mismatch on window {key}: {fast[key]} vs {slow[key]}"


def test_zero_lookahead_weights_all_families() -> None:
    dates = pd.bdate_range("2025-01-01", periods=300)
    t = np.arange(len(dates), dtype=float)
    base_q = 400.0 + 0.6 * t + 5.0 * np.sin(t / 8.0)
    base_g = 220.0 + 0.3 * t + 3.0 * np.cos(t / 10.0)
    base_t = 95.0 + 0.05 * t
    base_x = 80.0 + 0.1 * t

    cutoff = 270
    mut_q = base_q.copy()
    mut_q[cutoff:] *= 0.6  # 突发暴跌（仅发生在 cutoff 当日及之后）

    dfs_a = {
        "QQQ": _make_ohlcv_df(dates, base_q),
        "GLD": _make_ohlcv_df(dates, base_g),
        "TLT": _make_ohlcv_df(dates, base_t),
        "XLE": _make_ohlcv_df(dates, base_x),
    }
    dfs_b = dict(dfs_a, QQQ=_make_ohlcv_df(dates, mut_q))

    vix_a = pd.DataFrame({"close": pd.Series(18.0, index=dates)}, index=dates)
    vix3m_a = pd.DataFrame({"close": pd.Series(20.0, index=dates)}, index=dates)
    vix_b = vix_a.copy()
    vix_b.iloc[cutoff:] = 35.0  # cutoff 当日收盘 VIX 倒挂

    dgs2_a = pd.Series(4.0, index=dates).shift(1)
    dgs2_b = pd.Series(np.where(t >= cutoff - 1, 5.2, 4.0), index=dates).shift(1)  # shift(1) 后影响 >= cutoff 日
    dgs10 = pd.Series(4.5, index=dates).shift(1)

    pre_a = _build_pre_dict(dates, dfs_a, dgs2_a, dgs10, vix_a, vix3m_a)
    pre_b = _build_pre_dict(dates, dfs_b, dgs2_b, dgs10, vix_b, vix3m_a)

    family_configs = [
        ("F1_QQQ_Enhanced", {"target_vol": 0.25, "vol_kind": "rv20", "sma_buf": 0.03, "off_mult": 0.5, "macro": "dgs105>55_or+vixTS>1.00", "band_pp": 0.15}),
        ("F2_QQQ_GLD_Upgraded", {"vol_kind": "rv12", "qqq_tv": 0.30, "gld_spec": ("rv20", 0.10), "gld_rule": "v5", "sma_buf": 0.03, "off_mult": 0.5, "qqq_macro": "dgs105>55_or+vixTS>1.00", "band_pp": 0.25, "rotate_gld": False}),
        ("F2C_QQQ_GLD_Cov", {"cov_mode": "static", "vol_kind": "rv20", "q_share": 0.75, "port_tv": 0.34, "sma_buf": 0.03, "off_mult": 0.5, "qqq_macro": "dgs105>55_or+vixTS>1.00", "band_pp": 0.25, "gld_cap": 1.0}),
        ("F3A_MultiAsset_RiskBudget", {"alt": "XLE", "port_tv": 0.24, "qqq_tilt": 2.0, "sma_buf": 0.0, "qqq_macro": "dgs105>55_or+vixTS>1.00", "band_pp": 0.20}),
    ]
    for fam, params in family_configs:
        w_a = build_family_weights(fam, params, pre_a, shift_one=True, max_gross_lev=2.0)
        w_b = build_family_weights(fam, params, pre_b, shift_one=True, max_gross_lev=2.0)
        # cutoff 当日（shift(1) 后使用 cutoff-1 收盘数据）绝不能受 cutoff 当日暴跌或 VIX 倒挂影响
        assert w_a.iloc[: cutoff + 1].equals(w_b.iloc[: cutoff + 1]), f"Lookahead leaked in {fam}"


def test_gross_leverage_cap_and_no_simultaneous_cash_margin() -> None:
    dates = pd.bdate_range("2025-01-01", periods=260)
    t = np.arange(len(dates), dtype=float)
    qqq = _make_ohlcv_df(dates, 400.0 * (1.0012 ** t))
    gld = _make_ohlcv_df(dates, 250.0 * (1.0008 ** t))
    # 前 30 个交易日设为 NaN（模拟 BIL 2007-05-30 上市前缺失）
    bil_prices = np.array([np.nan if i < 30 else 90.0 * (1.0001 ** (i - 30)) for i in range(len(dates))], dtype=float)
    bil = pd.DataFrame(
        {
            "open": bil_prices,
            "high": bil_prices,
            "low": bil_prices,
            "close": bil_prices,
            "adjclose": bil_prices,
            "tr_open": bil_prices,
            "tr_low": bil_prices,
            "tr_close": bil_prices,
        },
        index=dates,
    )
    w_df = pd.DataFrame(
        {
            "QQQ": [1.8] * 120 + [0.0] * 140,
            "GLD": [1.2] * 120 + [0.0] * 140,  # 原始总重 3.0 > 2.0，必须被等比例压到 2.0
        },
        index=dates,
    )
    sim = simulate_multi_asset_etf(
        {"QQQ": qqq, "GLD": gld}, bil, w_df, max_gross_lev=2.0, band_pp=0.10, fee_bps=2.0, margin_rate=0.04
    )
    assert np.all(np.isfinite(sim["equity_arr"])), "Pre-IPO NaN cash rows leaked NaN into equity"
    assert sim["equity_arr"][-1] > 1.0
    # 满仓/加杠杆段借贷不超过 (max_gross_lev - 1)，空仓段现金不融资且稳健增长
    assert sim["max_borrowed_ratio"] <= 1.05


def test_mdd30_signal_and_plan_cli(tmp_path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=280)
    t = np.arange(len(dates), dtype=float)
    # 构造强上升趋势且末段低波，使 QQQ 和 GLD 均保持非零正权重
    rng = np.random.default_rng(7)
    q_px = 450.0 * np.exp(0.0014 * t + 0.004 * np.sin(t / 3.0) + 0.0015 * rng.standard_normal(len(dates)))
    g_px = 240.0 * np.exp(0.0010 * t + 0.003 * np.cos(t / 4.0) + 0.0010 * rng.standard_normal(len(dates)))
    s_px = np.full(len(dates), 81.0)
    b_px = np.full(len(dates), 91.5)
    vix_px = np.full(len(dates), 15.0)
    vix3m_px = np.full(len(dates), 18.0)

    def _save_feather(name: str, px: np.ndarray) -> pd.DataFrame:
        df = _make_ohlcv_df(dates, px)
        out = df.reset_index().rename(columns={"index": "date"})[["date", "open", "high", "low", "close", "adjclose"]]
        out["volume"] = 1000.0
        out.to_feather(tmp_path / f"{name}-1d-tr.feather")
        return df

    dfs = {
        "QQQ": _save_feather("QQQ", q_px),
        "GLD": _save_feather("GLD", g_px),
        "TLT": _make_ohlcv_df(dates, np.full(len(dates), 95.0)),
        "XLE": _make_ohlcv_df(dates, np.full(len(dates), 85.0)),
    }
    _save_feather("SHY", s_px)
    _save_feather("BIL", b_px)
    vix_df = _save_feather("VIX", vix_px)
    vix3m_df = _save_feather("VIX3M", vix3m_px)

    dgs_df = pd.DataFrame({"observation_date": [str(d.date()) for d in dates], "DGS2": np.full(len(dates), 4.0)})
    dgs_df.to_csv(tmp_path / "DGS2.csv", index=False)

    dgs2_t1 = load_dgs2_t1(tmp_path / "DGS2.csv", dates)
    pre = _build_pre_dict(dates, dfs, dgs2_t1, dgs2_t1, vix_df, vix3m_df)
    w_opt = build_family_weights(
        "F2_QQQ_GLD_Upgraded",
        {
            "vol_kind": "rv12",
            "qqq_tv": 0.30,
            "gld_spec": ("rv20", 0.10),
            "gld_rule": "v5",
            "sma_buf": 0.03,
            "off_mult": 0.50,
            "qqq_macro": "dgs105>55_or+vixTS>1.00",
            "band_pp": 0.25,
            "rotate_gld": False,
        },
        pre,
        shift_one=False,
        max_gross_lev=2.0,
    ).iloc[-1]

    sig, px = compute_mdd30_signals(tmp_path)
    assert sig["QQQ"]["target_weight"] > 0.5
    assert sig["GLD"]["target_weight"] > 0.2
    assert sig["QQQ"]["target_weight"] == pytest.approx(float(w_opt["QQQ"]), abs=1e-6)
    assert sig["GLD"]["target_weight"] == pytest.approx(float(w_opt["GLD"]), abs=1e-6)

    # 1) 加杠杆开仓场景：清空 BIL，SELL 排 BUY 之前，margin_required_usd > 0
    plan_lev = build_mdd30_plan(
        capital=100000.0,
        signals=sig,
        prices=px,
        current_shares={"QQQ": 0, "GLD": 0, "BIL": 500},
        cash_etf="BIL",
        band_pp=0.25,
        max_gross_lev=2.0,
    )
    assert plan_lev["actions"][0]["side"] == "SELL"
    assert plan_lev["actions"][0]["symbol"] == "BIL"
    assert plan_lev["cash_leg"]["target_shares"] == 0
    if plan_lev["total_invested_usd"] > 100000.0:
        assert plan_lev["margin_required_usd"] > 0.0

    # 2) 25pp 死区内不调仓
    cur_q = int(round(0.95 * 100000.0 / px["QQQ"]))
    cur_g = int(round(0.45 * 100000.0 / px["GLD"]))
    sig_band = {
        "QQQ": dict(sig["QQQ"], target_weight=1.05),
        "GLD": dict(sig["GLD"], target_weight=0.50),
    }
    plan_band = build_mdd30_plan(
        capital=100000.0,
        signals=sig_band,
        prices=px,
        current_shares={"QQQ": cur_q, "GLD": cur_g, "BIL": 0},
        cash_etf="BIL",
        band_pp=0.25,
    )
    assert plan_band["legs"]["QQQ"]["reason"] == "within_band"
    assert plan_band["legs"]["GLD"]["reason"] == "within_band"
    assert plan_band["legs"]["QQQ"]["delta_shares"] == 0

    # 3) 宏观刹车清零：目标 0% 立即全清并买入 BIL
    sig_clear = {
        "QQQ": dict(sig["QQQ"], brake_active=True, target_weight=0.0),
        "GLD": dict(sig["GLD"], target_weight=0.0),
    }
    plan_clear = build_mdd30_plan(
        capital=100000.0,
        signals=sig_clear,
        prices=px,
        current_shares={"QQQ": cur_q, "GLD": cur_g, "BIL": 0},
        cash_etf="BIL",
        band_pp=0.25,
    )
    assert plan_clear["legs"]["QQQ"]["target_shares"] == 0
    assert plan_clear["legs"]["GLD"]["target_shares"] == 0
    assert plan_clear["cash_leg"]["target_shares"] == int(100000.0 // px["BIL"])
    assert plan_clear["actions"][-1]["side"] == "BUY"
    assert plan_clear["actions"][-1]["symbol"] == "BIL"
