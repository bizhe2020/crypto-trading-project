from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.broker_beat_email_study import (  # noqa: E402
    build_broker_weights,
    splice_leveraged_etf,
)
from research.basket_legs.mdd30_optimizer import (  # noqa: E402
    _build_macro_brakes,
    compute_vol,
    precompute_sim_prices,
    simulate_multi_asset_etf,
)
from research.basket_legs.qqq_shy_param_search import _sma200_hysteresis_off  # noqa: E402
from scripts.ops.us_etf_signal import (  # noqa: E402
    build_broker_tqqq_plan,
    compute_broker_tqqq_signals,
    main as signal_main,
)
from strategy.trend_vote import vote_target  # noqa: E402


def _make_ohlc_df(dates: pd.DatetimeIndex, closes: np.ndarray) -> pd.DataFrame:
    c = np.asarray(closes, dtype=float)
    o = c * 0.998
    h = c * 1.005
    l = c * 0.994
    return pd.DataFrame(
        {
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "adjclose": c,
            "tr_open": o,
            "tr_low": l,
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


def _build_pre_from_series(
    dates: pd.DatetimeIndex,
    qqq_c: pd.Series,
    gld_c: pd.Series,
    dgs2_t1: pd.Series,
    dgs10_t1: pd.Series,
    vts: pd.Series,
) -> dict:
    brakes = _build_macro_brakes(dates, dgs2_t1, dgs10_t1, vts)
    brakes["dgs105>55_or+vixTS>1.05"] = brakes["dgs105>55_or"] | (vts > 1.05).fillna(False)
    return {
        "index": dates,
        "qqq_sma_na": qqq_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "qqq_off": {0.03: np.asarray(_sma200_hysteresis_off(qqq_c, 0.03), dtype=bool)},
        "vols": {
            "QQQ": {
                "rv12": compute_vol(qqq_c, "rv12").to_numpy(dtype=float),
                "rv20": compute_vol(qqq_c, "rv20").to_numpy(dtype=float),
            },
            "GLD": {
                "rv20": compute_vol(gld_c, "rv20").to_numpy(dtype=float),
            },
        },
        "gld_sig": {"v5": vote_target(gld_c).to_numpy(dtype=float)},
        "brakes": {k: v.reindex(dates).fillna(False) for k, v in brakes.items()},
        "vix_ts_arr": vts.reindex(dates).fillna(0.0).to_numpy(dtype=float),
    }


def test_splice_leveraged_etf_preserves_real_bars_and_zero_nans() -> None:
    cal = pd.bdate_range("2009-10-01", periods=150)
    rng = np.random.default_rng(7)
    r_base = 0.0006 + 0.012 * rng.standard_normal(len(cal))
    base_c = 100.0 * np.cumprod(1.0 + r_base)
    base_df = _make_ohlc_df(cal, base_c)
    irx_daily = pd.Series(np.full(len(cal), 1.5), index=cal)

    split_pos = 60
    r_real = 3.0 * r_base - 2.0 * (0.015 / 252.0) - (0.0095 / 252.0)
    real_c = 50.0 * np.cumprod(1.0 + r_real)
    real_full = _make_ohlc_df(cal, real_c)
    real_df = real_full.iloc[split_pos:].copy()

    spliced_df, info = splice_leveraged_etf(
        real_df, base_df, irx_daily, leverage=3.0, cal=cal, default_er=0.0088
    )

    assert len(spliced_df) == len(cal)
    assert not spliced_df.isna().any().any()
    assert (spliced_df[["open", "high", "low", "close", "tr_open", "tr_low", "tr_close"]] > 0).all().all()
    assert np.allclose(spliced_df["tr_close"].iloc[split_pos:].to_numpy(), real_df["tr_close"].to_numpy(), atol=1e-12)
    assert np.allclose(spliced_df["tr_open"].iloc[split_pos:].to_numpy(), real_df["tr_open"].to_numpy(), atol=1e-12)
    assert np.allclose(spliced_df["tr_low"].iloc[split_pos:].to_numpy(), real_df["tr_low"].to_numpy(), atol=1e-12)
    assert info["real_start"] == str(cal[split_pos].date())
    assert info["spliced_pre_bars"] == split_pos
    assert info["real_bars"] == len(cal) - split_pos


def test_zero_lookahead_broker_architectures() -> None:
    dates = pd.bdate_range("2020-01-02", periods=320)
    rng = np.random.default_rng(11)
    q_ret = np.where(np.arange(320) < 220, 0.0012, -0.0020) + 0.010 * rng.standard_normal(320)
    g_ret = 0.0005 + 0.008 * rng.standard_normal(320)
    q_full = pd.Series(100.0 * np.cumprod(1.0 + q_ret), index=dates)
    g_full = pd.Series(100.0 * np.cumprod(1.0 + g_ret), index=dates)
    dgs2_full = pd.Series(np.linspace(2.0, 3.0, 320), index=dates)
    dgs10_full = pd.Series(np.linspace(2.5, 3.5, 320), index=dates)
    vts_full = pd.Series(np.full(320, 0.92), index=dates)

    # Inject extreme shocks exclusively in final 10 bars on the un-truncated series
    cut = 305
    q_shocked = q_full.copy()
    g_shocked = g_full.copy()
    dgs2_shocked = dgs2_full.copy()
    vts_shocked = vts_full.copy()
    q_shocked.iloc[cut:] *= 0.40
    g_shocked.iloc[cut:] *= 1.80
    dgs2_shocked.iloc[cut:] += 3.0
    vts_shocked.iloc[cut:] = 1.45

    pre_prefix = _build_pre_from_series(
        dates[:cut], q_full.iloc[:cut], g_full.iloc[:cut], dgs2_full.iloc[:cut], dgs10_full.iloc[:cut], vts_full.iloc[:cut]
    )
    pre_full_shocked = _build_pre_from_series(
        dates, q_shocked, g_shocked, dgs2_shocked, dgs10_full, vts_shocked
    )

    cases = [
        ("Arch2A_TQQQ_Cash", {"lev_cap": 3.0, "tv": 0.45, "vk": "rv20", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "gld_mode": "UGL_0.14", "band_pp": 0.15}),
        ("Arch2B_QLD_Cash", {"lev_cap": 2.0, "tv": 0.35, "vk": "rv12", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.05", "gld_mode": "GLD_0.14", "band_pp": 0.15}),
        ("Arch3_TQQQ_PSQ_Cash", {"lev_cap": 2.5, "tv": 0.55, "psq_w": 0.30, "psq_rule": "off&(d105|v105)", "gld_mode": "GLD_0.10", "mac": "dgs105>55_or+vixTS>1.00", "band_pp": 0.12}),
    ]

    for arch, params in cases:
        for shift_one in (False, True):
            w_pre = build_broker_weights(arch, params, pre_prefix, shift_one=shift_one)
            w_full = build_broker_weights(arch, params, pre_full_shocked, shift_one=shift_one).iloc[:cut]
            pd.testing.assert_frame_equal(w_pre, w_full, atol=1e-12)


def test_cash_account_zero_borrowing_and_psq_mutual_exclusion() -> None:
    dates = pd.bdate_range("2020-01-02", periods=300)
    # 215-bar uptrend -> 85-bar bear selloff with VIX inversion
    rets_q = np.concatenate([np.full(215, 0.0022), np.full(85, -0.0065)])
    rets_g = np.concatenate([np.full(215, 0.0010), np.full(85, 0.0012)])
    q_c = pd.Series(100.0 * np.cumprod(1.0 + rets_q), index=dates)
    g_c = pd.Series(100.0 * np.cumprod(1.0 + rets_g), index=dates)
    dgs2 = pd.Series(np.full(300, 3.0), index=dates)
    dgs10 = pd.Series(np.full(300, 3.8), index=dates)
    vts = pd.Series(np.concatenate([np.full(225, 0.88), np.full(75, 1.12)]), index=dates)

    pre = _build_pre_from_series(dates, q_c, g_c, dgs2, dgs10, vts)
    dfs = {
        "TQQQ": _make_ohlc_df(dates, 50.0 * np.cumprod(1.0 + np.clip(3.0 * rets_q, -0.5, 0.5))),
        "QLD": _make_ohlc_df(dates, 50.0 * np.cumprod(1.0 + np.clip(2.0 * rets_q, -0.5, 0.5))),
        "PSQ": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 - rets_q)),
        "GLD": _make_ohlc_df(dates, g_c.to_numpy()),
        "UGL": _make_ohlc_df(dates, 30.0 * np.cumprod(1.0 + 2.0 * rets_g)),
    }
    bil_df = _make_ohlc_df(dates, 90.0 * np.cumprod(np.full(300, 1.00015)))
    px_bil = precompute_sim_prices(dfs, bil_df, cal=dates)

    for arch, params in [
        ("Arch2A_TQQQ_Cash", {"lev_cap": 3.0, "tv": 0.45, "vk": "rv20", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "gld_mode": "UGL_0.14", "band_pp": 0.15}),
        ("Arch2B_QLD_Cash", {"lev_cap": 2.0, "tv": 0.35, "vk": "rv12", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.05", "gld_mode": "GLD_0.14", "band_pp": 0.15}),
        ("Arch3_TQQQ_PSQ_Cash", {"lev_cap": 2.5, "tv": 0.55, "psq_w": 0.30, "psq_rule": "off&(d105|v105)", "gld_mode": "GLD_0.10", "mac": "dgs105>55_or+vixTS>1.00", "band_pp": 0.12}),
    ]:
        w_df = build_broker_weights(arch, params, pre, shift_one=False)
        assert (w_df.to_numpy() >= -1e-12).all()
        assert (w_df.sum(axis=1) <= 1.0 + 1e-12).all()
        sim = simulate_multi_asset_etf(
            {c: dfs[c] for c in w_df.columns},
            bil_df,
            w_df,
            max_gross_lev=1.0,
            band_pp=params["band_pp"],
            fee_bps=5.0,
            margin_rate=0.0,
            exec_mode="close",
            pre_prices=px_bil,
        )
        assert sim["avg_gross_expo"] <= 1.0
        assert sim["max_borrowed_ratio"] == 0.0
        assert sim["cum_interest"] == 0.0
        assert sim["mc25_idx"] == []
        assert sim["mc30_idx"] == []

        if arch == "Arch3_TQQQ_PSQ_Cash":
            assert (w_df["TQQQ"] * w_df["PSQ"]).max() == 0.0
            assert (w_df["PSQ"] > 0.0).any()


def test_broker_tqqq_cli_signal_parity_and_plan(tmp_path: Path, monkeypatch, capsys) -> None:
    n = 260
    dates = pd.bdate_range("2025-01-02", periods=n)
    dates_utc = (dates + pd.Timedelta(hours=14, minutes=30)).tz_localize("UTC")
    rng = np.random.default_rng(42)

    # Moderate-vol QQQ (~24% ann -> TQQQ ~60%) + calm uptrend GLD (~10% ann -> UGL ~40% > 15pp band)
    q_ret = 0.0014 + 0.015 * rng.standard_normal(n)
    g_ret = 0.0012 + 0.006 * rng.standard_normal(n)
    q_c = 400.0 * np.cumprod(1.0 + q_ret)
    g_c = 250.0 * np.cumprod(1.0 + g_ret)
    t_c = 50.0 * np.cumprod(1.0 + 3.0 * q_ret)
    u_c = 35.0 * np.cumprod(1.0 + 2.0 * g_ret)
    bil_c = 91.0 * np.cumprod(np.full(n, 1.00015))

    _write_feather_ohlc(tmp_path / "QQQ-1d-tr.feather", dates_utc, q_c)
    _write_feather_ohlc(tmp_path / "GLD-1d-tr.feather", dates_utc, g_c)
    _write_feather_ohlc(tmp_path / "TQQQ-1d-tr.feather", dates_utc, t_c)
    _write_feather_ohlc(tmp_path / "UGL-1d-tr.feather", dates_utc, u_c)
    _write_feather_ohlc(tmp_path / "BIL-1d-tr.feather", dates_utc, bil_c)
    _write_feather_ohlc(tmp_path / "VIX-1d-tr.feather", dates_utc, np.full(n, 16.0))
    _write_feather_ohlc(tmp_path / "VIX3M-1d-tr.feather", dates_utc, np.full(n, 19.0))

    dgs_lines = ["observation_date,DGS2"] + [f"{d.strftime('%Y-%m-%d')},3.50" for d in dates]
    (tmp_path / "DGS2.csv").write_text("\n".join(dgs_lines) + "\n", encoding="utf-8")

    # Parity check against build_broker_weights for both UGL and GLD
    sig_ugl, px_ugl = compute_broker_tqqq_signals(tmp_path, gold_etf="UGL")
    sig_gld, _ = compute_broker_tqqq_signals(tmp_path, gold_etf="GLD")

    idx = pd.to_datetime(dates.date)
    q_s = pd.Series(q_c, index=idx)
    g_s = pd.Series(g_c, index=idx)
    pre = _build_pre_from_series(
        idx, q_s, g_s, pd.Series(3.50, index=idx), pd.Series(4.00, index=idx), pd.Series(16.0 / 19.0, index=idx)
    )
    w_ugl_df = build_broker_weights(
        "Arch2A_TQQQ_Cash",
        {"lev_cap": 3.0, "tv": 0.45, "vk": "rv20", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "gld_mode": "UGL_0.14", "band_pp": 0.15},
        pre,
    )
    w_gld_df = build_broker_weights(
        "Arch2A_TQQQ_Cash",
        {"lev_cap": 3.0, "tv": 0.45, "vk": "rv20", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "gld_mode": "GLD_0.14", "band_pp": 0.15},
        pre,
    )

    assert sig_ugl["TQQQ"]["target_weight"] > 0.30
    assert sig_ugl["UGL"]["target_weight"] > 0.05
    assert sig_ugl["TQQQ"]["target_weight"] + sig_ugl["UGL"]["target_weight"] <= 1.0 + 1e-8
    assert abs(sig_ugl["TQQQ"]["target_weight"] - float(w_ugl_df["TQQQ"].iloc[-1])) < 1e-6
    assert abs(sig_ugl["UGL"]["target_weight"] - float(w_ugl_df["UGL"].iloc[-1])) < 1e-6
    assert abs(sig_gld["TQQQ"]["target_weight"] - float(w_gld_df["TQQQ"].iloc[-1])) < 1e-6
    assert abs(sig_gld["GLD"]["target_weight"] - float(w_gld_df["GLD"].iloc[-1])) < 1e-6

    # Plan test 1: zero-margin allocation + BUY orders from empty account
    plan_init = build_broker_tqqq_plan(capital=100_000.0, signals=sig_ugl, prices=px_ugl, gold_etf="UGL")
    assert plan_init["profile"] == "broker_tqqq"
    assert plan_init["max_gross_lev"] == 1.0
    assert plan_init["margin_required_usd"] == 0.0
    assert plan_init["total_invested_usd"] <= 100_000.0 + 1e-6
    assert plan_init["legs"]["TQQQ"]["target_shares"] > 0
    assert plan_init["legs"]["UGL"]["target_shares"] > 0

    # Plan test 2: within 15pp dead-band skips trades; large overweight sells before buying
    near_tqqq = plan_init["legs"]["TQQQ"]["target_shares"]
    near_ugl = plan_init["legs"]["UGL"]["target_shares"]
    near_bil = plan_init["cash_leg"]["target_shares"]
    plan_hold = build_broker_tqqq_plan(
        capital=100_000.0,
        signals=sig_ugl,
        prices=px_ugl,
        gold_etf="UGL",
        current_shares={"TQQQ": near_tqqq, "UGL": near_ugl, "BIL": near_bil},
    )
    assert plan_hold["actions"] == []
    assert plan_hold["legs"]["TQQQ"]["reason"] == "within_band"

    plan_rebal = build_broker_tqqq_plan(
        capital=100_000.0,
        signals=sig_ugl,
        prices=px_ugl,
        gold_etf="UGL",
        current_shares={"TQQQ": near_tqqq + 500, "UGL": 0, "BIL": 0},
    )
    sides = [a["side"] for a in plan_rebal["actions"]]
    assert "SELL" in sides and "BUY" in sides
    assert sides.index("SELL") < sides.index("BUY")

    # Plan test 3: NONE mode excludes gold leg
    sig_none, px_none = compute_broker_tqqq_signals(tmp_path, gold_etf="NONE")
    plan_none = build_broker_tqqq_plan(capital=100_000.0, signals=sig_none, prices=px_none, gold_etf="NONE")
    assert list(plan_none["legs"].keys()) == ["TQQQ"]

    # CLI integration check via main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["us_etf_signal.py", "--profile", "broker_tqqq", "--capital", "100000", "--gold-etf", "GLD", "--data-dir", str(tmp_path), "--json"],
    )
    rc = signal_main()
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["profile"] == "broker_tqqq"
    assert out["gold_etf"] == "GLD"
    assert out["margin_required_usd"] == 0.0
    assert list(out["legs"].keys()) == ["TQQQ", "GLD"]
