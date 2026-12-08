from __future__ import annotations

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
from research.basket_legs.relay_limit_audit import (  # noqa: E402
    ULTRA_PARAMS,
    compute_downside_vol,
    compute_vts_hysteresis,
    eval_ultra_perturbation,
)
from research.basket_legs.soxl_max_return_study import build_max_return_weights  # noqa: E402
from research.basket_legs.soxl_mechanism_study import (  # noqa: E402
    eval_soxl_splits,
    precompute_soxl_bounds,
    simulate_asymmetric_band_etf,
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


def test_downside_vol_prefix_invariance_and_monotone_zero() -> None:
    n = 180
    cut = 120
    dates = pd.bdate_range("2022-01-03", periods=n)
    rng = np.random.default_rng(7)
    rets = 0.0005 + 0.018 * rng.standard_normal(n)
    c_base = pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates)
    c_shock = c_base.copy()
    c_shock.iloc[cut:] *= 0.40

    dv_pre = compute_downside_vol(c_base.iloc[:cut], window=20)
    dv_full = compute_downside_vol(c_shock, window=20).iloc[:cut]
    pd.testing.assert_series_equal(dv_pre, dv_full, atol=1e-12)

    # Purely rising prices must produce exact 0.0 downside semi-deviation after warmup.
    c_up = pd.Series(100.0 * np.cumprod(np.full(n, 1.003)), index=dates)
    dv_up = compute_downside_vol(c_up, window=20)
    assert np.allclose(dv_up.iloc[19:].to_numpy(dtype=float), 0.0, atol=1e-12)


def test_vts_hysteresis_state_machine_and_prefix_invariance() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10)
    vals = [0.95, 1.02, 1.05, 1.06, np.nan, 1.02, 1.00, 0.99, 1.02, 1.08]
    vts = pd.Series(vals, index=dates)
    expected = np.array([False, False, False, True, True, True, True, False, False, True], dtype=bool)
    got = compute_vts_hysteresis(vts, enter=1.05, exit_level=1.00)
    assert np.array_equal(got, expected)

    cut = 7
    vts_shock = vts.copy()
    vts_shock.iloc[cut:] = 2.00
    got_pre = compute_vts_hysteresis(vts.iloc[:cut], enter=1.05, exit_level=1.00)
    got_full = compute_vts_hysteresis(vts_shock, enter=1.05, exit_level=1.00)[:cut]
    assert np.array_equal(got_pre, got_full)


def test_eval_ultra_perturbation_zero_parity_and_non_mutation() -> None:
    dates = pd.bdate_range("2010-01-04", periods=320)
    rng = np.random.default_rng(99)
    n = len(dates)
    q_r = 0.0011 + 0.012 * rng.standard_normal(n)
    s_r = 0.0016 + 0.020 * rng.standard_normal(n)
    k_r = 0.0010 + 0.011 * rng.standard_normal(n)
    t_r = 0.0004 + 0.007 * rng.standard_normal(n)
    g_r = 0.0005 + 0.008 * rng.standard_normal(n)

    qqq_c = pd.Series(100.0 * np.cumprod(1.0 + q_r), index=dates)
    soxx_c = pd.Series(100.0 * np.cumprod(1.0 + s_r), index=dates)
    xlk_c = pd.Series(100.0 * np.cumprod(1.0 + k_r), index=dates)
    tlt_c = pd.Series(100.0 * np.cumprod(1.0 + t_r), index=dates)
    gld_c = pd.Series(100.0 * np.cumprod(1.0 + g_r), index=dates)
    d2 = pd.Series(np.full(n, 2.0), index=dates)
    d10 = pd.Series(np.full(n, 2.5), index=dates)
    vts = pd.Series(np.where(np.arange(n) == 260, 1.09, 0.92), index=dates)

    brakes = _build_macro_brakes(dates, d2, d10, vts)
    brakes["vts105"] = brakes["dgs105>55_or"] | (vts > 1.05).fillna(False)
    rs_rat = soxx_c / qqq_c
    rs60_orig = (rs_rat > rs_rat.rolling(60).mean()).fillna(False).to_numpy(dtype=bool)
    rs50 = (rs_rat > rs_rat.rolling(50).mean()).fillna(False).to_numpy(dtype=bool)

    pre = {
        "index": dates,
        "soxx_sma_na": soxx_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "qqq_sma_na": qqq_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "xlk_sma_na": xlk_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "tlt_sma_na": tlt_c.rolling(200).mean().isna().to_numpy(dtype=bool),
        "soxx_off": np.asarray(_sma200_hysteresis_off(soxx_c, 0.03), dtype=bool),
        "qqq_off": np.asarray(_sma200_hysteresis_off(qqq_c, 0.03), dtype=bool),
        "xlk_off": np.asarray(_sma200_hysteresis_off(xlk_c, 0.03), dtype=bool),
        "rs_above": {"50": rs50, "60": rs60_orig.copy()},
        "vts_arr": vts.to_numpy(dtype=float),
        "dgs2_105_bp": ((d2 - d2.shift(105)) * 100.0).fillna(0.0).to_numpy(dtype=float),
        "tlt_rate_brake": np.zeros(n, dtype=bool),
        "vols": {
            "SOXX": {"rv20": compute_vol(soxx_c, "rv20").to_numpy(dtype=float)},
            "QQQ": {"rv12": compute_vol(qqq_c, "rv12").to_numpy(dtype=float)},
            "XLK": {"rv12": compute_vol(xlk_c, "rv12").to_numpy(dtype=float)},
            "TLT": {"rv20": compute_vol(tlt_c, "rv20").to_numpy(dtype=float)},
            "GLD": {"rv20": compute_vol(gld_c, "rv20").to_numpy(dtype=float)},
        },
        "gld_sig": {"v5": vote_target(gld_c).to_numpy(dtype=float)},
        "tlt_sig": {"v5": vote_target(tlt_c).to_numpy(dtype=float)},
        "brakes": {"vts105": brakes["vts105"].to_numpy(dtype=bool)},
    }
    dfs = {
        "SOXL": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(3.0 * s_r, -0.5, 0.5))),
        "TECL": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(3.0 * k_r, -0.5, 0.5))),
        "TQQQ": _make_ohlc_df(dates, 40.0 * np.cumprod(1.0 + np.clip(3.0 * q_r, -0.5, 0.5))),
        "UGL": _make_ohlc_df(dates, 30.0 * np.cumprod(1.0 + 2.0 * g_r)),
        "TMF": _make_ohlc_df(dates, 30.0 * np.cumprod(1.0 + np.clip(3.0 * t_r, -0.5, 0.5))),
    }
    bil_df = _make_ohlc_df(dates, 90.0 * np.cumprod(np.full(n, 1.00015)))
    px_bil = precompute_sim_prices(dfs, bil_df, cal=dates)
    bounds = precompute_soxl_bounds(dates)

    # 1. Exact parity at default Ultra parameters
    w_ref = build_max_return_weights("Fam5_CoConvexityRelay", ULTRA_PARAMS, pre, shift_one=False)
    sim_ref = simulate_asymmetric_band_etf(
        {c: dfs[c] for c in w_ref.columns},
        bil_df,
        w_ref,
        max_gross_lev=1.0,
        band_down_pp=ULTRA_PARAMS["band_down_pp"],
        band_up_pp=ULTRA_PARAMS["band_up_pp"],
        fee_bps=5.0,
        margin_rate=0.0,
        exec_mode="close",
        pre_prices=px_bil,
    )
    sp_ref = eval_soxl_splits(sim_ref["equity_arr"], [], [], bounds)
    got_zero = eval_ultra_perturbation(pre, dfs, bil_df, px_bil, bounds)
    assert np.isclose(got_zero["2010+Real"]["total_ret_pct"], sp_ref["2010+Real"]["total_ret_pct"], atol=1e-12)
    assert np.isclose(got_zero["2010+Real"]["mdd_pct"], sp_ref["2010+Real"]["mdd_pct"], atol=1e-12)
    assert np.isclose(got_zero["wealth_10k_10p"], round(10_000.0 * (1.0 + sp_ref["2010+Real"]["total_ret_pct"] / 100.0), 1), atol=1e-12)

    # 2. Perturbation with rs_win=50 and b_dn > b_up does not mutate pre dict and clamps b_up_eff >= b_dn
    got_pert = eval_ultra_perturbation(pre, dfs, bil_df, px_bil, bounds, b_dn=0.14, b_up=0.10, rs_win=50)
    assert got_pert["2010+Real"]["cagr_pct"] is not None
    assert np.array_equal(pre["rs_above"]["60"], rs60_orig)
    assert "_pert_tmp" not in pre["brakes"]
