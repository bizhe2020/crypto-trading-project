from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.mdd30_optimizer import (  # noqa: E402
    _build_macro_brakes,
    compute_vol,
    precompute_sim_prices,
    simulate_multi_asset_etf,
)
from research.basket_legs.qqq_shy_param_search import _sma200_hysteresis_off  # noqa: E402
from research.basket_legs.soxl_mechanism_study import (  # noqa: E402
    build_soxl_strategy_weights,
    simulate_asymmetric_band_etf,
)
from scripts.ops.us_etf_signal import (  # noqa: E402
    build_broker_soxl_plan,
    compute_broker_soxl_signals,
    main as signal_main,
)
from strategy.trend_vote import vote_target  # noqa: E402


def _make_ohlc_df(dates: pd.DatetimeIndex, closes: np.ndarray) -> pd.DataFrame:
    c = np.asarray(closes, dtype=float)
    o = c * 0.999
    return pd.DataFrame(
        {
            "open": o,
            "high": c * 1.004,
            "low": c * 0.995,
            "close": c,
            "adjclose": c,
            "tr_open": o,
            "tr_low": c * 0.995,
            "tr_close": c,
        },
        index=dates,
    )


def _write_feather_ohlc(path: Path, dates_utc: pd.DatetimeIndex, closes: np.ndarray) -> None:
    c = np.asarray(closes, dtype=float)
    df = pd.DataFrame(
        {
            "date": dates_utc,
            "open": c * 0.999,
            "high": c * 1.004,
            "low": c * 0.995,
            "close": c,
            "adjclose": c,
            "volume": np.full(len(c), 1_000_000.0),
        }
    )
    df.to_feather(path)


def _build_pre_soxl(
    dates: pd.DatetimeIndex,
    qqq_c: pd.Series,
    soxx_c: pd.Series,
    gld_c: pd.Series,
    dgs2: pd.Series,
    dgs10: pd.Series,
    vts: pd.Series,
) -> dict:
    brakes = _build_macro_brakes(dates, dgs2, dgs10, vts)
    brakes["dgs105>55_or+vixTS>1.05"] = brakes["dgs105>55_or"] | (vts > 1.05).fillna(False)
    soxx_dd20 = (soxx_c / soxx_c.rolling(21).max() - 1.0).fillna(0.0)
    brakes["dgs105+vts100+dd15"] = brakes["dgs105>55_or+vixTS>1.00"] | (soxx_dd20 < -0.15)
    soxx_rv10 = soxx_c.pct_change().rolling(10).std(ddof=1) * np.sqrt(252.0)
    soxx_rv20 = compute_vol(soxx_c, "rv20")
    soxx_rv_asym = np.maximum(soxx_rv10.fillna(0.0), soxx_rv20.fillna(0.0))
    rs_ratio = soxx_c / qqq_c
    return {
        "index": dates,
        "qqq_sma_na": qqq_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "qqq_off": {0.03: np.asarray(_sma200_hysteresis_off(qqq_c, 0.03), dtype=bool)},
        "soxx_sma_na": soxx_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "soxx_off": np.asarray(_sma200_hysteresis_off(soxx_c, 0.03), dtype=bool),
        "soxx_below50": (soxx_c < soxx_c.rolling(50).mean()).fillna(False).to_numpy(dtype=bool),
        "soxx_v5": vote_target(soxx_c).to_numpy(dtype=float),
        "rs_above_sma60": (rs_ratio > rs_ratio.rolling(60).mean()).fillna(False).to_numpy(dtype=bool),
        "vols": {
            "QQQ": {
                "rv12": compute_vol(qqq_c, "rv12").to_numpy(dtype=float),
                "rv20": compute_vol(qqq_c, "rv20").to_numpy(dtype=float),
            },
            "SOXX": {
                "rv12": compute_vol(soxx_c, "rv12").to_numpy(dtype=float),
                "rv20": soxx_rv20.to_numpy(dtype=float),
                "rv_asym": soxx_rv_asym.to_numpy(dtype=float),
            },
            "GLD": {"rv20": compute_vol(gld_c, "rv20").to_numpy(dtype=float)},
        },
        "gld_sig": {"v5": vote_target(gld_c).to_numpy(dtype=float)},
        "brakes": {k: v.reindex(dates).fillna(False) for k, v in brakes.items()},
    }


def test_asymmetric_band_simulator_parity_and_faster_derisk() -> None:
    dates = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(19)
    soxl_df = _make_ohlc_df(dates, 30.0 * np.cumprod(1.0 + 0.002 + 0.03 * rng.standard_normal(60)))
    gld_df = _make_ohlc_df(dates, 200.0 * np.cumprod(1.0 + 0.0005 + 0.008 * rng.standard_normal(60)))
    bil_df = _make_ohlc_df(dates, 90.0 * np.cumprod(np.full(60, 1.00015)))
    w_df = pd.DataFrame(
        {"SOXL": np.linspace(0.2, 0.8, 60), "GLD": np.full(60, 0.2)},
        index=dates,
    )
    dfs = {"SOXL": soxl_df, "GLD": gld_df}
    px = precompute_sim_prices(dfs, bil_df, cal=dates)

    sim_ref = simulate_multi_asset_etf(
        dfs, bil_df, w_df, max_gross_lev=1.0, band_pp=0.12, fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px
    )
    sim_eq = simulate_asymmetric_band_etf(
        dfs, bil_df, w_df, max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.12, fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px
    )
    assert np.allclose(sim_ref["equity_arr"], sim_eq["equity_arr"], atol=1e-10)
    assert abs(sim_ref["cum_fees"] - sim_eq["cum_fees"]) < 1e-10

    # Flat-price 4-bar directional test for asymmetric (down=6pp, up=20pp)
    d4 = pd.bdate_range("2025-01-02", periods=4)
    flat_asset = _make_ohlc_df(d4, np.full(4, 100.0))
    flat_bil = _make_ohlc_df(d4, np.full(4, 100.0))
    px4 = precompute_sim_prices({"SOXL": flat_asset}, flat_bil, cal=d4)
    # Bar 0: 0.50 (initial BUY); Bar 1: +10pp to 0.60 (within up=0.20 -> SKIP); Bar 2: -10pp to 0.40 (> down=0.06 from ~0.50 -> SELL)
    w4 = pd.DataFrame({"SOXL": [0.50, 0.60, 0.40, 0.40]}, index=d4)
    sim_asym = simulate_asymmetric_band_etf(
        {"SOXL": flat_asset}, flat_bil, w4, max_gross_lev=1.0, band_down_pp=0.06, band_up_pp=0.20, fee_bps=5.0, margin_rate=0.0, exec_mode="close", record_trades=True, pre_prices=px4
    )
    trades = sim_asym["trades"]
    assert [(t["date"], t["side"]) for t in trades] == [("2025-01-02", "BUY"), ("2025-01-06", "SELL")]


def test_soxl_mechanisms_zero_lookahead_and_zero_borrowing() -> None:
    dates = pd.bdate_range("2021-01-04", periods=320)
    rng = np.random.default_rng(23)
    q_ret = np.where(np.arange(320) < 230, 0.0010, -0.0015) + 0.011 * rng.standard_normal(320)
    s_ret = np.where(np.arange(320) < 225, 0.0014, -0.0028) + 0.017 * rng.standard_normal(320)
    g_ret = 0.0006 + 0.007 * rng.standard_normal(320)

    q_s = pd.Series(100.0 * np.cumprod(1.0 + q_ret), index=dates)
    s_s = pd.Series(100.0 * np.cumprod(1.0 + s_ret), index=dates)
    g_s = pd.Series(100.0 * np.cumprod(1.0 + g_ret), index=dates)
    d2 = pd.Series(np.linspace(2.0, 2.8, 320), index=dates)
    d10 = pd.Series(np.linspace(2.5, 3.3, 320), index=dates)
    vts = pd.Series(np.full(320, 0.91), index=dates)

    cut = 305
    q_sh = q_s.copy()
    s_sh = s_s.copy()
    vts_sh = vts.copy()
    q_sh.iloc[cut:] *= 0.65
    s_sh.iloc[cut:] *= 0.45
    vts_sh.iloc[cut:] = 1.40

    pre_pre = _build_pre_soxl(dates[:cut], q_s.iloc[:cut], s_s.iloc[:cut], g_s.iloc[:cut], d2.iloc[:cut], d10.iloc[:cut], vts.iloc[:cut])
    pre_full = _build_pre_soxl(dates, q_sh, s_sh, g_s, d2, d10, vts_sh)

    dfs = {
        "SOXL": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(3.0 * s_ret, -0.5, 0.5))),
        "TQQQ": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(3.0 * q_ret, -0.5, 0.5))),
        "UGL": _make_ohlc_df(dates, 30.0 * np.cumprod(1.0 + 2.0 * g_ret)),
        "GLD": _make_ohlc_df(dates, g_s.to_numpy()),
    }
    bil_df = _make_ohlc_df(dates, 90.0 * np.cumprod(np.full(320, 1.00015)))
    px = precompute_sim_prices(dfs, bil_df, cal=dates)

    cases = [
        ("M1_SOXX_VolCtrl", {"vk": "rv_asym", "tv": 0.60, "lev_cap": 2.5, "trend_gate": "dual50_0.25_0.65", "mac": "dgs105>55_or+vixTS>1.05", "gold_mode": "UGL_0.14", "band_down_pp": 0.08, "band_up_pp": 0.16}),
        ("M2_SOXL_RS_Throttle", {"vk": "rv20", "tv": 0.75, "lev_cap": 2.5, "trend_gate": "sma200_0.5", "rs_mult": 0.50, "mac": "dgs105>55_or+vixTS>1.05", "gold_mode": "GLD_0.14", "band_down_pp": 0.15, "band_up_pp": 0.15}),
        ("M3_Rotator", {"rot_mode": "static_30_70", "vk": "rv20", "tv": 0.55, "mac": "dgs105>55_or+vixTS>1.05", "gold_mode": "UGL_0.14", "band_down_pp": 0.08, "band_up_pp": 0.16}),
    ]
    for mech, params in cases:
        for shift_one in (False, True):
            w_p = build_soxl_strategy_weights(mech, params, pre_pre, shift_one=shift_one)
            w_f = build_soxl_strategy_weights(mech, params, pre_full, shift_one=shift_one).iloc[:cut]
            pd.testing.assert_frame_equal(w_p, w_f, atol=1e-12)

        w_full = build_soxl_strategy_weights(mech, params, pre_full, shift_one=False)
        assert (w_full.to_numpy() >= -1e-12).all()
        assert (w_full.sum(axis=1) <= 1.0 + 1e-12).all()
        sim = simulate_asymmetric_band_etf(
            {c: dfs[c] for c in w_full.columns},
            bil_df,
            w_full,
            max_gross_lev=1.0,
            band_down_pp=params["band_down_pp"],
            band_up_pp=params["band_up_pp"],
            fee_bps=5.0,
            margin_rate=0.0,
            exec_mode="close",
            pre_prices=px,
        )
        assert sim["avg_gross_expo"] <= 1.0
        assert sim["cum_interest"] == 0.0
        assert sim["mc25_idx"] == []


def test_broker_soxl_cli_modes_parity_and_plan(tmp_path: Path, monkeypatch, capsys) -> None:
    n = 260
    dates = pd.bdate_range("2025-01-02", periods=n)
    dates_utc = (dates + pd.Timedelta(hours=14, minutes=30)).tz_localize("UTC")
    rng = np.random.default_rng(77)

    # Strong semiconductor uptrend beating QQQ cleanly -> SOXX > SMA200, RS > SMA60, ~27% vol -> SOXL & UGL both clear 15pp band
    q_ret = 0.0005 + 0.011 * rng.standard_normal(n)
    s_ret = 0.0026 + 0.017 * rng.standard_normal(n)
    g_ret = 0.0012 + 0.006 * rng.standard_normal(n)

    q_c = 450.0 * np.cumprod(1.0 + q_ret)
    s_c = 150.0 * np.cumprod(1.0 + s_ret)
    soxl_c = 40.0 * np.cumprod(1.0 + np.clip(3.0 * s_ret, -0.5, 0.5))
    g_c = 250.0 * np.cumprod(1.0 + g_ret)
    u_c = 35.0 * np.cumprod(1.0 + 2.0 * g_ret)
    bil_c = 91.0 * np.cumprod(np.full(n, 1.00015))

    _write_feather_ohlc(tmp_path / "QQQ-1d-tr.feather", dates_utc, q_c)
    _write_feather_ohlc(tmp_path / "SOXX-1d-tr.feather", dates_utc, s_c)
    _write_feather_ohlc(tmp_path / "SOXL-1d-tr.feather", dates_utc, soxl_c)
    _write_feather_ohlc(tmp_path / "GLD-1d-tr.feather", dates_utc, g_c)
    _write_feather_ohlc(tmp_path / "UGL-1d-tr.feather", dates_utc, u_c)
    _write_feather_ohlc(tmp_path / "BIL-1d-tr.feather", dates_utc, bil_c)
    _write_feather_ohlc(tmp_path / "VIX-1d-tr.feather", dates_utc, np.full(n, 16.0))
    _write_feather_ohlc(tmp_path / "VIX3M-1d-tr.feather", dates_utc, np.full(n, 19.0))
    (tmp_path / "DGS2.csv").write_text(
        "\n".join(["observation_date,DGS2"] + [f"{d.strftime('%Y-%m-%d')},3.50" for d in dates]) + "\n",
        encoding="utf-8",
    )

    sig_bal, px_bal = compute_broker_soxl_signals(tmp_path, mode="balanced", gold_etf="UGL")
    sig_str, _ = compute_broker_soxl_signals(tmp_path, mode="strict", gold_etf="GLD")

    idx = pd.to_datetime(dates.date)
    pre = _build_pre_soxl(
        idx, pd.Series(q_c, index=idx), pd.Series(s_c, index=idx), pd.Series(g_c, index=idx),
        pd.Series(3.50, index=idx), pd.Series(4.00, index=idx), pd.Series(16.0 / 19.0, index=idx),
    )
    w_bal_study = build_soxl_strategy_weights(
        "M2_SOXL_RS_Throttle",
        {"vk": "rv20", "tv": 0.75, "lev_cap": 2.5, "trend_gate": "sma200_0.5", "rs_mult": 0.50, "mac": "dgs105>55_or+vixTS>1.05", "gold_mode": "UGL_0.14", "band_down_pp": 0.15, "band_up_pp": 0.15},
        pre,
    )

    assert sig_bal["SOXL"]["target_weight"] > 0.25
    assert sig_bal["UGL"]["target_weight"] > 0.15
    assert abs(sig_bal["SOXL"]["target_weight"] - float(w_bal_study["SOXL"].iloc[-1])) < 1e-6
    assert abs(sig_bal["UGL"]["target_weight"] - float(w_bal_study["UGL"].iloc[-1])) < 1e-6
    assert sig_str["SOXL"]["target_weight"] > 0.16
    assert sig_str["GLD"]["target_weight"] > 0.16

    plan = build_broker_soxl_plan(capital=100_000.0, signals=sig_bal, prices=px_bal, gold_etf="UGL", soxl_mode="balanced")
    assert plan["profile"] == "broker_soxl"
    assert plan["max_gross_lev"] == 1.0
    assert plan["margin_required_usd"] == 0.0
    assert plan["legs"]["SOXL"]["target_shares"] > 0
    assert plan["legs"]["UGL"]["target_shares"] > 0

    # Within 15pp skips trades; overweight SOXL sells before BUY
    plan_hold = build_broker_soxl_plan(
        capital=100_000.0,
        signals=sig_bal,
        prices=px_bal,
        gold_etf="UGL",
        soxl_mode="balanced",
        current_shares={"SOXL": plan["legs"]["SOXL"]["target_shares"], "UGL": plan["legs"]["UGL"]["target_shares"], "BIL": plan["cash_leg"]["target_shares"]},
    )
    assert plan_hold["actions"] == []

    plan_rebal = build_broker_soxl_plan(
        capital=100_000.0,
        signals=sig_bal,
        prices=px_bal,
        gold_etf="UGL",
        soxl_mode="balanced",
        current_shares={"SOXL": plan["legs"]["SOXL"]["target_shares"] + 600, "UGL": 0, "BIL": 0},
    )
    sides = [a["side"] for a in plan_rebal["actions"]]
    assert "SELL" in sides and "BUY" in sides and sides.index("SELL") < sides.index("BUY")

    # CLI test
    monkeypatch.setattr(
        sys,
        "argv",
        ["us_etf_signal.py", "--profile", "broker_soxl", "--capital", "100000", "--soxl-mode", "strict", "--gold-etf", "GLD", "--data-dir", str(tmp_path), "--json"],
    )
    rc = signal_main()
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["profile"] == "broker_soxl"
    assert out["soxl_mode"] == "strict"
    assert out["gold_etf"] == "GLD"
    assert out["margin_required_usd"] == 0.0

    # Double-bear zero gate test: force SOXX below SMA200 & RS weak while macro brakes stay OFF
    s_bear = np.concatenate([np.full(210, 200.0), np.linspace(200.0, 110.0, n - 210)])
    q_bull = np.full(n, 450.0)
    bear_dir = tmp_path / "bear"
    bear_dir.mkdir()
    _write_feather_ohlc(bear_dir / "QQQ-1d-tr.feather", dates_utc, q_bull)
    _write_feather_ohlc(bear_dir / "SOXX-1d-tr.feather", dates_utc, s_bear)
    _write_feather_ohlc(bear_dir / "SOXL-1d-tr.feather", dates_utc, soxl_c)
    _write_feather_ohlc(bear_dir / "GLD-1d-tr.feather", dates_utc, g_c)
    _write_feather_ohlc(bear_dir / "UGL-1d-tr.feather", dates_utc, u_c)
    _write_feather_ohlc(bear_dir / "BIL-1d-tr.feather", dates_utc, bil_c)
    _write_feather_ohlc(bear_dir / "VIX-1d-tr.feather", dates_utc, np.full(n, 16.0))
    _write_feather_ohlc(bear_dir / "VIX3M-1d-tr.feather", dates_utc, np.full(n, 19.0))
    (bear_dir / "DGS2.csv").write_text((tmp_path / "DGS2.csv").read_text(encoding="utf-8"), encoding="utf-8")

    sig_bal_bear, _ = compute_broker_soxl_signals(bear_dir, mode="balanced", gold_etf="UGL")
    sig_str_bear, _ = compute_broker_soxl_signals(bear_dir, mode="strict", gold_etf="UGL")
    assert sig_bal_bear["SOXX"]["sma_off"] is True
    assert sig_bal_bear["SOXX"]["rs_weak"] is True
    assert sig_bal_bear["SOXX"]["brake_active"] is False
    assert sig_bal_bear["SOXL"]["target_weight"] > 0.0
    assert sig_str_bear["SOXL"]["target_weight"] == 0.0
