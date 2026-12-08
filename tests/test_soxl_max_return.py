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
)
from research.basket_legs.qqq_shy_param_search import _sma200_hysteresis_off  # noqa: E402
from research.basket_legs.soxl_max_return_study import (  # noqa: E402
    build_max_return_weights,
    splice_inverse_or_lev_etf,
)
from research.basket_legs.soxl_mechanism_study import simulate_asymmetric_band_etf  # noqa: E402
from scripts.ops.us_etf_signal import (  # noqa: E402
    build_broker_relay_plan,
    compute_broker_relay_signals,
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


def _build_pre_max_return(
    dates: pd.DatetimeIndex,
    qqq_c: pd.Series,
    soxx_c: pd.Series,
    xlk_c: pd.Series,
    tlt_c: pd.Series,
    gld_c: pd.Series,
    dgs2: pd.Series,
    dgs10: pd.Series,
    vts: pd.Series,
) -> dict:
    brakes = _build_macro_brakes(dates, dgs2, dgs10, vts)
    brakes["vts100"] = brakes["dgs105>55_or+vixTS>1.00"]
    brakes["vts105"] = brakes["dgs105>55_or"] | (vts > 1.05).fillna(False)

    d2_105 = ((dgs2 - dgs2.shift(105)) * 100.0 > 25.0).fillna(False)
    d10_60 = ((dgs10 - dgs10.shift(60)) * 100.0 > 30.0).fillna(False)
    tlt_rate_brake = (d2_105 | d10_60).reindex(dates).fillna(True).to_numpy(dtype=bool)

    soxx_rv10 = soxx_c.pct_change().rolling(10).std(ddof=1) * np.sqrt(252.0)
    soxx_rv20 = compute_vol(soxx_c, "rv20")
    soxx_rv_asym = np.maximum(soxx_rv10.fillna(0.0), soxx_rv20.fillna(0.0))

    qqq_rv20 = compute_vol(qqq_c, "rv20")
    xlk_rv20 = compute_vol(xlk_c, "rv20")
    tlt_rv20 = compute_vol(tlt_c, "rv20")
    gld_rv20 = compute_vol(gld_c, "rv20")

    def _mom(ser: pd.Series, rv_ser: pd.Series) -> np.ndarray:
        sc = (ser.pct_change(20).fillna(0.0) + ser.pct_change(60).fillna(0.0)) / np.maximum(rv_ser.fillna(0.25), 0.10)
        return sc.fillna(-1e9).to_numpy(dtype=float)

    rs_rat = soxx_c / qqq_c
    soxx_off = np.asarray(_sma200_hysteresis_off(soxx_c, 0.03), dtype=bool)
    qqq_off = np.asarray(_sma200_hysteresis_off(qqq_c, 0.03), dtype=bool)
    xlk_off = np.asarray(_sma200_hysteresis_off(xlk_c, 0.03), dtype=bool)

    return {
        "index": dates,
        "soxx_sma_na": soxx_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "qqq_sma_na": qqq_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "xlk_sma_na": xlk_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "tlt_sma_na": tlt_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "soxx_off": soxx_off,
        "qqq_off": qqq_off,
        "xlk_off": xlk_off,
        "soxx_b50": (soxx_c < soxx_c.rolling(50).mean()).fillna(False).to_numpy(dtype=bool),
        "soxx_ret20": soxx_c.pct_change(20).fillna(0.0).to_numpy(dtype=float),
        "rs_above": {str(w): (rs_rat > rs_rat.rolling(w).mean()).fillna(False).to_numpy(dtype=bool) for w in (20, 40, 60)},
        "vix_ts_arr": vts.fillna(0.0).to_numpy(dtype=float),
        "tlt_rate_brake": tlt_rate_brake,
        "defensive_tmf_gate": soxx_off | qqq_off,
        "vols": {
            "SOXX": {"rv20": soxx_rv20.to_numpy(dtype=float), "rv_asym": soxx_rv_asym.to_numpy(dtype=float)},
            "QQQ": {"rv12": compute_vol(qqq_c, "rv12").to_numpy(dtype=float), "rv20": qqq_rv20.to_numpy(dtype=float)},
            "XLK": {"rv12": compute_vol(xlk_c, "rv12").to_numpy(dtype=float), "rv20": xlk_rv20.to_numpy(dtype=float)},
            "TLT": {"rv20": tlt_rv20.to_numpy(dtype=float)},
            "GLD": {"rv20": gld_rv20.to_numpy(dtype=float)},
        },
        "mom": {"SOXX": _mom(soxx_c, soxx_rv20), "QQQ": _mom(qqq_c, qqq_rv20), "XLK": _mom(xlk_c, xlk_rv20)},
        "gld_sig": {"v5": vote_target(gld_c).to_numpy(dtype=float)},
        "tlt_sig": {"v5": vote_target(tlt_c).to_numpy(dtype=float)},
        "brakes": {k: v.reindex(dates).fillna(False).to_numpy(dtype=bool) for k, v in brakes.items()},
    }


def test_splice_inverse_etf_preserves_real_history_and_inverts_pre_ipo() -> None:
    n = 300
    split = 120
    dates = pd.bdate_range("2020-01-02", periods=n)
    rng = np.random.default_rng(101)
    r_base = 0.0005 + 0.015 * rng.standard_normal(n)
    soxx_c = 100.0 * np.cumprod(1.0 + r_base)
    soxx_df = _make_ohlc_df(dates, soxx_c)
    irx_s = pd.Series(np.full(n, 3.0), index=dates)

    # Real SOXS begins at bar 120 with realistic -3x + 2*rf - drag
    r_soxs_real = np.clip(-3.0 * r_base[split:] + 2.0 * (0.03 / 252.0) - 0.01 / 252.0, -0.85, 1.5)
    soxs_real_c = 500.0 * np.cumprod(1.0 + np.concatenate([[0.0], r_soxs_real[1:]]))
    soxs_real_df = _make_ohlc_df(dates[split:], soxs_real_c)

    spliced_df, info = splice_inverse_or_lev_etf(
        soxs_real_df, soxx_df, irx_s, leverage=-3.0, cal=dates, default_er=0.010
    )
    assert len(spliced_df) == n
    assert not spliced_df["tr_close"].isna().any()
    assert not spliced_df["tr_open"].isna().any()
    assert not spliced_df["tr_low"].isna().any()
    assert info["spliced_pre_bars"] == split
    assert info["real_bars"] == n - split

    # Post-IPO real bars must remain exact down to machine precision
    assert np.allclose(spliced_df["tr_close"].iloc[split:].to_numpy(), soxs_real_df["tr_close"].to_numpy(), atol=1e-12)
    assert np.allclose(spliced_df["tr_open"].iloc[split:].to_numpy(), soxs_real_df["tr_open"].to_numpy(), atol=1e-12)
    assert np.allclose(spliced_df["tr_low"].iloc[split:].to_numpy(), soxs_real_df["tr_low"].to_numpy(), atol=1e-12)

    # Pre-IPO spliced bars must invert underlying SOXX daily returns (~ -3x)
    pre_r_base = pd.Series(soxx_c[:split]).pct_change().dropna().to_numpy()
    pre_r_inv = spliced_df["tr_close"].iloc[:split].pct_change().dropna().to_numpy()
    corr = float(np.corrcoef(pre_r_base, pre_r_inv)[0, 1])
    assert corr < -0.98


def test_max_return_weights_prefix_invariance_and_constraints() -> None:
    n = 420
    dates = pd.bdate_range("2020-01-02", periods=n)
    rng = np.random.default_rng(202)
    q_ret = np.where(np.arange(n) < 280, 0.0010, -0.0016) + 0.011 * rng.standard_normal(n)
    s_ret = np.where(np.arange(n) < 270, 0.0014, -0.0032) + 0.018 * rng.standard_normal(n)
    k_ret = 0.0009 + 0.012 * rng.standard_normal(n)
    t_ret = 0.0004 + 0.007 * rng.standard_normal(n)
    g_ret = 0.0005 + 0.007 * rng.standard_normal(n)

    q_s = pd.Series(100.0 * np.cumprod(1.0 + q_ret), index=dates)
    s_s = pd.Series(100.0 * np.cumprod(1.0 + s_ret), index=dates)
    k_s = pd.Series(100.0 * np.cumprod(1.0 + k_ret), index=dates)
    t_s = pd.Series(100.0 * np.cumprod(1.0 + t_ret), index=dates)
    g_s = pd.Series(100.0 * np.cumprod(1.0 + g_ret), index=dates)
    d2 = pd.Series(np.full(n, 2.0), index=dates)
    d10 = pd.Series(np.full(n, 2.5), index=dates)
    vts = pd.Series(np.full(n, 0.90), index=dates)

    # Trigger crash + rate hikes in suffix [320:390] and sharp shock in [390:] to test zero lookahead
    d10_full = d10.copy()
    d10_full.iloc[320:] = 3.20  # +70bp hike > 30bp TMF rate brake
    vts_full = vts.copy()
    vts_full.iloc[335:360] = 1.15  # crash window for SOXS

    cut = 390
    q_sh = q_s.copy()
    s_sh = s_s.copy()
    vts_sh = vts_full.copy()
    q_sh.iloc[cut:] *= 0.65
    s_sh.iloc[cut:] *= 0.45
    vts_sh.iloc[cut:] = 1.45

    pre_pre = _build_pre_max_return(
        dates[:cut], q_s.iloc[:cut], s_s.iloc[:cut], k_s.iloc[:cut], t_s.iloc[:cut], g_s.iloc[:cut],
        d2.iloc[:cut], d10_full.iloc[:cut], vts_full.iloc[:cut],
    )
    pre_full = _build_pre_max_return(dates, q_sh, s_sh, k_s, t_s, g_s, d2, d10_full, vts_sh)

    dfs = {
        "SOXL": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(3.0 * s_ret, -0.5, 0.5))),
        "SOXS": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(-3.0 * s_ret, -0.5, 0.5))),
        "TQQQ": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(3.0 * q_ret, -0.5, 0.5))),
        "TECL": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(3.0 * k_ret, -0.5, 0.5))),
        "UGL": _make_ohlc_df(dates, 30.0 * np.cumprod(1.0 + 2.0 * g_ret)),
        "TMF": _make_ohlc_df(dates, 30.0 * np.cumprod(1.0 + np.clip(3.0 * t_ret, -0.5, 0.5))),
    }
    bil_df = _make_ohlc_df(dates, 90.0 * np.cumprod(np.full(n, 1.00015)))
    px = precompute_sim_prices(dfs, bil_df, cal=dates)

    cases = [
        ("Fam2_3D_TMF", {"lev_cap": 2.5, "vk": "rv20", "tv": 0.80, "rs_win": 60, "rs_mult": 0.50, "dbl_bear": "zero_or_b50", "mac": "vts105", "def_mode": "UGL_TMF_any", "tmf_tv": 0.25, "band_down_pp": 0.12, "band_up_pp": 0.15}),
        ("Fam3_BullBear_SOXS", {"lev_cap": 2.5, "vk": "rv_asym", "tv": 0.85, "rs_win": 60, "rs_mult": 0.50, "dbl_bear": "zero_or_b50", "mac": "vts105", "def_mode": "UGL_TMF_any", "tmf_tv": 0.25, "w_soxs": 0.20, "vts_crash": 1.05, "band_down_pp": 0.08, "band_up_pp": 0.16}),
        ("Fam4_TechRelay", {"universe": "SOXL_TQQQ", "alloc": "rs_70_30", "tv_soxl": 0.75, "tv_tech": 0.50, "cap_s": 2.7, "vk": "rv20", "vk_q": "rv12", "mac": "vts105", "def_mode": "UGL_TMF_any", "tmf_tv": 0.25, "band_down_pp": 0.12, "band_up_pp": 0.15}),
        ("Fam4_TechRelay", {"universe": "SOXL_TQQQ", "alloc": "rs_50_50", "tv_soxl": 0.85, "tv_tech": 0.55, "cap_s": 2.5, "vk": "rv20", "vk_q": "rv20", "mac": "vts105", "def_mode": "UGL_TMF_any", "tmf_tv": 0.25, "band_down_pp": 0.12, "band_up_pp": 0.15}),
    ]
    for fam, params in cases:
        for shift_one in (False, True):
            w_p = build_max_return_weights(fam, params, pre_pre, shift_one=shift_one)
            w_f = build_max_return_weights(fam, params, pre_full, shift_one=shift_one).iloc[:cut]
            pd.testing.assert_frame_equal(w_p, w_f, atol=1e-12)

        w_full = build_max_return_weights(fam, params, pre_full, shift_one=False)
        assert (w_full.to_numpy() >= -1e-12).all()
        assert (w_full.sum(axis=1) <= 1.0 + 1e-12).all()
        if "SOXS" in w_full.columns:
            assert ((w_full["SOXL"] * w_full["SOXS"]) == 0.0).all()
        if "TMF" in w_full.columns:
            brake_bars = pre_full["tlt_rate_brake"]
            assert (w_full.loc[brake_bars, "TMF"] == 0.0).all()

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


def test_broker_relay_signals_parity_and_cli(tmp_path: Path, monkeypatch, capsys) -> None:
    n = 320
    dates = pd.bdate_range("2025-01-02", periods=n)
    dates_utc = (dates + pd.Timedelta(hours=14, minutes=30)).tz_localize("UTC")
    # Deterministic mild wave + trend -> moderate ~35% equity vol & clean V5=1.0 on GLD/TLT,
    # ensuring SOXL, TQQQ, UGL, TMF, and BIL all receive strictly positive weights.
    alt = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    q_ret = 0.0014 + 0.018 * alt
    s_ret = 0.0022 + 0.035 * alt
    g_ret = 0.0014 + 0.036 * alt
    t_ret = 0.0012 + 0.024 * alt

    q_c = 450.0 * np.cumprod(1.0 + q_ret)
    s_c = 150.0 * np.cumprod(1.0 + s_ret)
    soxl_c = 40.0 * np.cumprod(1.0 + np.clip(3.0 * s_ret, -0.5, 0.5))
    tqqq_c = 55.0 * np.cumprod(1.0 + np.clip(3.0 * q_ret, -0.5, 0.5))
    g_c = 250.0 * np.cumprod(1.0 + g_ret)
    u_c = 35.0 * np.cumprod(1.0 + 2.0 * g_ret)
    tlt_c = 90.0 * np.cumprod(1.0 + t_ret)
    tmf_c = 32.0 * np.cumprod(1.0 + np.clip(3.0 * t_ret, -0.5, 0.5))
    bil_c = 91.0 * np.cumprod(np.full(n, 1.00015))

    for sym, arr in [
        ("QQQ", q_c), ("SOXX", s_c), ("SOXL", soxl_c), ("TQQQ", tqqq_c),
        ("GLD", g_c), ("UGL", u_c), ("TLT", tlt_c), ("TMF", tmf_c),
        ("BIL", bil_c), ("VIX", np.full(n, 15.0)), ("VIX3M", np.full(n, 19.0)),
    ]:
        _write_feather_ohlc(tmp_path / f"{sym}-1d-tr.feather", dates_utc, arr)

    (tmp_path / "DGS2.csv").write_text(
        "\n".join(["observation_date,DGS2"] + [f"{d.strftime('%Y-%m-%d')},3.50" for d in dates]) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "DGS10.csv").write_text(
        "\n".join(["observation_date,DGS10"] + [f"{d.strftime('%Y-%m-%d')},4.00" for d in dates]) + "\n",
        encoding="utf-8",
    )

    idx = pd.to_datetime(dates.date)
    pre = _build_pre_max_return(
        idx, pd.Series(q_c, index=idx), pd.Series(s_c, index=idx), pd.Series(q_c, index=idx),
        pd.Series(tlt_c, index=idx), pd.Series(g_c, index=idx),
        pd.Series(3.50, index=idx), pd.Series(4.00, index=idx), pd.Series(15.0 / 19.0, index=idx),
    )

    mode_params = {
        "balanced": {"universe": "SOXL_TQQQ", "alloc": "rs_70_30", "tv_soxl": 0.75, "tv_tech": 0.50, "cap_s": 2.7, "vk": "rv20", "vk_q": "rv12", "mac": "vts105", "def_mode": "UGL_TMF_any", "tmf_tv": 0.25, "band_down_pp": 0.12, "band_up_pp": 0.15},
        "strict": {"universe": "SOXL_TQQQ", "alloc": "rs_50_50", "tv_soxl": 0.85, "tv_tech": 0.55, "cap_s": 2.5, "vk": "rv20", "vk_q": "rv20", "mac": "vts105", "def_mode": "UGL_TMF_any", "tmf_tv": 0.25, "band_down_pp": 0.12, "band_up_pp": 0.15},
    }
    for mode, params in mode_params.items():
        sig, px = compute_broker_relay_signals(tmp_path, mode=mode, gold_etf="UGL", use_tmf=True)
        w_study = build_max_return_weights("Fam4_TechRelay", params, pre, shift_one=False).iloc[-1]
        for col in ("SOXL", "TQQQ", "UGL", "TMF"):
            assert sig[col]["target_weight"] > 0.04
            assert abs(sig[col]["target_weight"] - float(w_study[col])) < 1e-6
        assert sig["BIL"]["target_weight"] > 0.01

    # DGS10 +45bp spike over last 60 days must activate rate brake and zero out TMF
    hike_dir = tmp_path / "rate_hike"
    hike_dir.mkdir()
    for p in tmp_path.glob("*-1d-tr.feather"):
        (hike_dir / p.name).write_bytes(p.read_bytes())
    (hike_dir / "DGS2.csv").write_text((tmp_path / "DGS2.csv").read_text(encoding="utf-8"), encoding="utf-8")
    dgs10_vals = [4.00 if i < n - 60 else 4.45 for i in range(n)]
    (hike_dir / "DGS10.csv").write_text(
        "\n".join(["observation_date,DGS10"] + [f"{d.strftime('%Y-%m-%d')},{v:.2f}" for d, v in zip(dates, dgs10_vals)]) + "\n",
        encoding="utf-8",
    )
    sig_hike, _ = compute_broker_relay_signals(hike_dir, mode="balanced", gold_etf="UGL", use_tmf=True)
    assert sig_hike["TLT"]["rate_brake"] is True
    assert sig_hike["TMF"]["target_weight"] == 0.0

    # Asymmetric 12/15pp dead-band verification
    synth_sig = {
        "SOXL": {"target_weight": 0.40},
        "TQQQ": {"target_weight": 0.20},
        "UGL": {"target_weight": 0.10},
        "TMF": {"target_weight": 0.10},
    }
    synth_px = {"SOXL": 100.0, "TQQQ": 100.0, "UGL": 100.0, "TMF": 100.0, "BIL": 100.0}
    # +13.5pp overweight exceeds down_band=12pp -> SELL; +13.5pp underweight stays within up_band=15pp -> HOLD
    plan_dn = build_broker_relay_plan(
        capital=100_000.0, signals=synth_sig, prices=synth_px,
        current_shares={"SOXL": 535, "TQQQ": 200, "UGL": 100, "TMF": 100, "BIL": 65},
    )
    assert plan_dn["legs"]["SOXL"]["reason"] == "rebalance"
    assert plan_dn["legs"]["SOXL"]["delta_shares"] == -135
    assert plan_dn["margin_required_usd"] == 0.0

    plan_up = build_broker_relay_plan(
        capital=100_000.0, signals=synth_sig, prices=synth_px,
        current_shares={"SOXL": 265, "TQQQ": 200, "UGL": 100, "TMF": 100, "BIL": 335},
    )
    assert plan_up["legs"]["SOXL"]["reason"] == "within_band"
    assert plan_up["legs"]["SOXL"]["delta_shares"] == 0

    # CLI test
    monkeypatch.setattr(
        sys,
        "argv",
        ["us_etf_signal.py", "--profile", "broker_relay", "--capital", "100000", "--data-dir", str(tmp_path), "--json"],
    )
    rc = signal_main()
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["profile"] == "broker_relay"
    assert out["relay_mode"] == "balanced"
    assert out["use_tmf"] is True
    assert out["band_down_pp"] == 0.12
    assert out["band_up_pp"] == 0.15
    assert out["margin_required_usd"] == 0.0
    assert out["legs"]["SOXL"]["target_shares"] > 0
    assert out["legs"]["TQQQ"]["target_shares"] > 0
    assert out["legs"]["TMF"]["target_shares"] > 0


def test_fam5_co_convexity_3way_canary_and_cli(tmp_path: Path, monkeypatch, capsys) -> None:
    n = 320
    dates = pd.bdate_range("2025-01-02", periods=n)
    dates_utc = (dates + pd.Timedelta(hours=14, minutes=30)).tz_localize("UTC")

    # Test 1: Zero-lookahead prefix invariance, co-allocation UGL+TMF proportional share, and canary throttling
    alt = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    q_ret = 0.0014 + 0.018 * alt
    k_ret = 0.0014 + 0.018 * alt
    s_ret = np.where(np.arange(n) < 230, 0.0022 + 0.032 * alt, -0.0040 + 0.025 * alt)
    g_ret = 0.0015 + 0.008 * alt  # low vol -> GLD uncapped ~2.0x -> UGL 1.0x
    t_ret = 0.0012 + 0.010 * alt  # low vol -> TLT uncapped ~2.4x -> TMF 0.8x

    q_s = pd.Series(400.0 * np.cumprod(1.0 + q_ret), index=dates)
    k_s = pd.Series(200.0 * np.cumprod(1.0 + k_ret), index=dates)
    s_s = pd.Series(150.0 * np.cumprod(1.0 + s_ret), index=dates)
    g_s = pd.Series(250.0 * np.cumprod(1.0 + g_ret), index=dates)
    t_s = pd.Series(90.0 * np.cumprod(1.0 + t_ret), index=dates)
    d2 = pd.Series(np.full(n, 3.50), index=dates)
    d10 = pd.Series(np.full(n, 4.00), index=dates)
    vts = pd.Series(np.full(n, 0.85), index=dates)

    # Bar [280:295] triggers equity macro brake (vts=1.20) while bond rate brake stays OFF -> equities=0, UGL+TMF share 1.0
    vts_full = vts.copy()
    vts_full.iloc[280:295] = 1.20
    # Bar [305:] shocks suffix to verify strict causal prefix invariance before 305
    cut = 305
    s_sh = s_s.copy()
    vts_sh = vts_full.copy()
    s_sh.iloc[cut:] *= 0.50
    vts_sh.iloc[cut:] = 1.40

    pre_pre = _build_pre_max_return(dates[:cut], q_s.iloc[:cut], s_s.iloc[:cut], k_s.iloc[:cut], t_s.iloc[:cut], g_s.iloc[:cut], d2.iloc[:cut], d10.iloc[:cut], vts_full.iloc[:cut])
    pre_full = _build_pre_max_return(dates, q_s, s_sh, k_s, t_s, g_s, d2, d10, vts_sh)

    p_ultra = {"alloc": "rs_3way", "tv_soxl": 0.95, "tv_tech": 0.62, "cap_s": 2.8, "vk": "rv20", "vk_q": "rv12", "mac": "vts105", "canary": True, "gold_tv": 0.26, "gold_cap": 2.0, "tmf_tv": 0.38, "tmf_cap": 2.4, "co_share": True, "band_down_pp": 0.12, "band_up_pp": 0.15}
    p_nocan = dict(p_ultra, canary=False)
    for shift_one in (False, True):
        wp = build_max_return_weights("Fam5_CoConvexityRelay", p_ultra, pre_pre, shift_one=shift_one)
        wf = build_max_return_weights("Fam5_CoConvexityRelay", p_ultra, pre_full, shift_one=shift_one).iloc[:cut]
        pd.testing.assert_frame_equal(wp, wf, atol=1e-12)

    w_full = build_max_return_weights("Fam5_CoConvexityRelay", p_ultra, pre_full, shift_one=False)
    w_nocan = build_max_return_weights("Fam5_CoConvexityRelay", p_nocan, pre_full, shift_one=False)
    assert (w_full.sum(axis=1) <= 1.0 + 1e-12).all()
    assert (w_full.to_numpy() >= -1e-12).all()

    # Co-allocation check during brake window [282:294]: both UGL > 0.3 and TMF > 0.3 and UGL+TMF == 1.0
    sub_br = w_full.iloc[282:294]
    assert (sub_br["SOXL"] == 0.0).all() and (sub_br["TQQQ"] == 0.0).all() and (sub_br["TECL"] == 0.0).all()
    assert (sub_br["UGL"] > 0.30).all() and (sub_br["TMF"] > 0.30).all()
    assert np.allclose((sub_br["UGL"] + sub_br["TMF"]).to_numpy(), 1.0, atol=1e-12)

    # Canary check on bar [270] where SOXX is double-bear (off & rs_weak) while QQQ/XLK remain bull
    b_can = 270
    assert pre_full["soxx_off"][b_can] and (not pre_full["rs_above"]["60"][b_can])
    assert w_full["SOXL"].iloc[b_can] == 0.0
    assert np.isclose(w_full["TQQQ"].iloc[b_can], 0.60 * w_nocan["TQQQ"].iloc[b_can], atol=1e-12)
    assert np.isclose(w_full["TECL"].iloc[b_can], 0.60 * w_nocan["TECL"].iloc[b_can], atol=1e-12)

    # Test 2: Full active feather parity (< 1e-6) for ultra, max_wealth, lowdd & CLI --relay-mode ultra
    s_bull_ret = 0.0036 + 0.036 * alt
    k_bull_ret = 0.0014 + 0.015 * alt
    q_bull_ret = 0.0014 + 0.015 * alt
    g_mod_ret = 0.0014 + 0.026 * alt
    t_mod_ret = 0.0012 + 0.024 * alt

    q_c = 450.0 * np.cumprod(1.0 + q_bull_ret)
    k_c = 220.0 * np.cumprod(1.0 + k_bull_ret)
    s_c = 150.0 * np.cumprod(1.0 + s_bull_ret)
    soxl_c = 40.0 * np.cumprod(1.0 + np.clip(3.0 * s_bull_ret, -0.5, 0.5))
    tecl_c = 65.0 * np.cumprod(1.0 + np.clip(3.0 * k_bull_ret, -0.5, 0.5))
    tqqq_c = 55.0 * np.cumprod(1.0 + np.clip(3.0 * q_bull_ret, -0.5, 0.5))
    g_c = 250.0 * np.cumprod(1.0 + g_mod_ret)
    u_c = 35.0 * np.cumprod(1.0 + 2.0 * g_mod_ret)
    tlt_c = 90.0 * np.cumprod(1.0 + t_mod_ret)
    tmf_c = 32.0 * np.cumprod(1.0 + np.clip(3.0 * t_mod_ret, -0.5, 0.5))
    bil_c = 91.0 * np.cumprod(np.full(n, 1.00015))

    for sym, arr in [
        ("QQQ", q_c), ("XLK", k_c), ("SOXX", s_c), ("SOXL", soxl_c), ("TECL", tecl_c), ("TQQQ", tqqq_c),
        ("GLD", g_c), ("UGL", u_c), ("TLT", tlt_c), ("TMF", tmf_c),
        ("BIL", bil_c), ("VIX", np.full(n, 15.0)), ("VIX3M", np.full(n, 19.0)),
    ]:
        _write_feather_ohlc(tmp_path / f"{sym}-1d-tr.feather", dates_utc, arr)

    (tmp_path / "DGS2.csv").write_text("\n".join(["observation_date,DGS2"] + [f"{d.strftime('%Y-%m-%d')},3.50" for d in dates]) + "\n", encoding="utf-8")
    (tmp_path / "DGS10.csv").write_text("\n".join(["observation_date,DGS10"] + [f"{d.strftime('%Y-%m-%d')},4.00" for d in dates]) + "\n", encoding="utf-8")

    idx = pd.to_datetime(dates.date)
    pre_act = _build_pre_max_return(
        idx, pd.Series(q_c, index=idx), pd.Series(s_c, index=idx), pd.Series(k_c, index=idx),
        pd.Series(tlt_c, index=idx), pd.Series(g_c, index=idx),
        pd.Series(3.50, index=idx), pd.Series(4.00, index=idx), pd.Series(15.0 / 19.0, index=idx),
    )

    fam5_modes = {
        "ultra": {"alloc": "rs_3way", "tv_soxl": 0.95, "tv_tech": 0.62, "cap_s": 2.8, "vk": "rv20", "vk_q": "rv12", "mac": "vts105", "canary": True, "gold_tv": 0.26, "gold_cap": 2.0, "tmf_tv": 0.38, "tmf_cap": 2.4, "co_share": True},
        "max_wealth": {"alloc": "rs_50_50", "tv_soxl": 0.95, "tv_tech": 0.62, "cap_s": 2.8, "vk": "rv20", "vk_q": "rv12", "mac": "vts105", "canary": False, "gold_tv": 0.30, "gold_cap": 2.0, "tmf_tv": 0.45, "tmf_cap": 2.4, "co_share": True},
        "lowdd": {"alloc": "rs_50_50", "tv_soxl": 0.75, "tv_tech": 0.50, "cap_s": 2.7, "vk": "rv20", "vk_q": "rv12", "mac": "vts105", "canary": False, "gold_tv": 0.30, "gold_cap": 2.0, "tmf_tv": 0.45, "tmf_cap": 2.4, "co_share": True},
    }
    for mode, params in fam5_modes.items():
        sig, _ = compute_broker_relay_signals(tmp_path, mode=mode, gold_etf="UGL", use_tmf=True)
        w_st = build_max_return_weights("Fam5_CoConvexityRelay", params, pre_act, shift_one=False).iloc[-1]
        for col in w_st.index:
            assert sig[col]["target_weight"] > 0.04
            assert abs(sig[col]["target_weight"] - float(w_st[col])) < 1e-6

    monkeypatch.setattr(
        sys,
        "argv",
        ["us_etf_signal.py", "--profile", "broker_relay", "--relay-mode", "ultra", "--capital", "100000", "--data-dir", str(tmp_path), "--json"],
    )
    rc = signal_main()
    assert rc == 0
    out_u = json.loads(capsys.readouterr().out)
    assert out_u["relay_mode"] == "ultra"
    assert out_u["use_tecl"] is True
    assert out_u["margin_required_usd"] == 0.0
    assert out_u["legs"]["SOXL"]["target_shares"] > 0
    assert out_u["legs"]["TECL"]["target_shares"] > 0
    assert out_u["legs"]["TQQQ"]["target_shares"] > 0
    assert out_u["legs"]["TMF"]["target_shares"] > 0

