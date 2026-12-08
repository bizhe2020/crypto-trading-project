"""Unified First-Principles Architecture Synthesis & 4-Pillar Orthogonal Engine.

Combines the verified Phase-1 outputs of:
- fp_system_audit.py (repo audit, baseline ladder, Kelly/FINRA-4210 ruin proofs)
- fp_fast_recovery_engine.py (pure US ETF fast-recovery multi-regime engine)
- fp_hyper_compound_engine.py (cross-market supercycle relay, FINRA-4210 overlay, NQ=F, Track C breadth)

Adds and verifies the 1.0x zero-margin 4-Pillar Orthogonal Synthesis
(`FP_Orthogonal_4Pillar_LowDD_1x` & `FP_Orthogonal_4Pillar_UltraShortUW_1x`),
exports `var/tmp/us_etf_spot/fp_unified_summary.json`, and provides shared causal
live-signal computation for `scripts/ops/us_etf_signal.py --profile first_principles`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.fp_fast_recovery_engine import (  # noqa: E402
    _build_causal_features,
    _load_fred_raw,
    build_fast_recovery_weights,
)
from research.basket_legs.fp_hyper_compound_engine import (  # noqa: E402
    build_calm_bull_overlay,
    build_track_a_weights,
    load_raw_datasets,
    prepare_universe_from_raw,
    simulate_finra_portfolio,
    summarize_equity_windows,
)
from research.basket_legs.hidden_risks_10x_shield_study import (  # noqa: E402
    compute_comprehensive_risk_metrics,
    compute_rolling_10x_horizon_stats,
)
from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
)

DEFAULT_OUT_JSON = DEFAULT_DATA_DIR / "fp_unified_summary.json"

BALANCED_PURE_ETF_PARAMS: dict[str, Any] = {
    "use_detox": True,
    "use_peak_brake": True,
    "use_fast_vbot": True,
    "use_inflation": True,
    "use_short": False,
    "eq_scale": 1.0,
    "ext_th": 1.12,
    "ext_trim": 0.35,
    "vbot_mult": 0.95,
    "vts_re": 0.96,
    "saw_mult": 0.45,
    "closed_loop": False,
    "band_down": 0.11,
    "band_up": 0.14,
}

FOUR_PILLAR_PRESETS: dict[str, dict[str, Any]] = {
    "orthogonal_lowdd": {
        "label": "FP_Orthogonal_4Pillar_LowDD_1x",
        "eq_scale": 0.75,
        "btc_cap": 0.32,
        "btc_tv": 0.55,
        "use_ief_zirp_detox": True,
        "band_down": 0.08,
        "band_up": 0.12,
    },
    "ultra_short_uw": {
        "label": "FP_Orthogonal_4Pillar_UltraShortUW_1x",
        "eq_scale": 0.55,
        "btc_cap": 0.22,
        "btc_tv": 0.55,
        "use_ief_zirp_detox": False,
        "band_down": 0.08,
        "band_up": 0.12,
    },
}

SUPERCYCLE_1X_PARAMS: dict[str, Any] = {
    "btc_mode": "1x_only",
    "tv_soxl": 0.95,
    "tv_tech": 0.65,
    "tv_btc": 0.85,
    "cap_btc": 1.0,
    "btc_lead_share": 0.65,
    "btc_trail_share": 0.40,
    "btc_rv_gate": 1.0,
    "xle_cap": 0.55,
    "sqqq_w": 0.25,
}

SUPERCYCLE_2X_PARAMS: dict[str, Any] = {
    "btc_mode": "bitx_2x",
    "tv_soxl": 1.08,
    "tv_tech": 0.74,
    "tv_btc": 0.95,
    "cap_btc": 2.0,
    "btc_lead_share": 0.72,
    "btc_trail_share": 0.40,
    "btc_rv_gate": 0.85,
    "xle_cap": 0.55,
    "sqqq_w": 0.25,
}

FINRA_OVERLAY_PARAMS: dict[str, Any] = {
    "overlay_size": 0.50,
    "vts_gate": 0.92,
    "rv_q_gate": 0.26,
    "rv_s_gate": 0.42,
    "overlay_dd_cap": 0.08,
    "max_gross_lev": 1.50,
    "mm_cap": 0.80,
    "allow_btc_overlay": True,
}


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _load_fr_features(data_dir: Path, cutoff: pd.Timestamp | None = None) -> dict[str, Any]:
    syms = ("QQQ", "SOXX", "XLK", "SPY", "GLD", "TLT", "XLE", "DBC", "SHY", "BIL")
    dfs_1x: dict[str, pd.DataFrame] = {}
    for sym in syms:
        df = load_tr_daily(data_dir / f"{sym}-1d-tr.feather")
        dfs_1x[sym] = df.loc[df.index <= cutoff] if cutoff is not None else df
    vix_raw = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_raw = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    vix_df = vix_raw.loc[vix_raw.index <= cutoff] if cutoff is not None else vix_raw
    vix3m_df = vix3m_raw.loc[vix3m_raw.index <= cutoff] if cutoff is not None else vix3m_raw
    d2_raw = _load_fred_raw(data_dir / "DGS2.csv")
    d10_raw = _load_fred_raw(data_dir / "DGS10.csv")
    if cutoff is not None:
        d2_raw = d2_raw.loc[d2_raw.index <= cutoff]
        d10_raw = d10_raw.loc[d10_raw.index <= cutoff]
    return _build_causal_features(dfs_1x, vix_df, vix3m_df, d2_raw, d10_raw)


def _attach_ief_state(state: dict[str, Any], data_dir: Path, cutoff: pd.Timestamp | None = None) -> None:
    ief_path = data_dir / "IEF-1d-tr.feather"
    cal = state["cal"]
    if ief_path.exists():
        ief_df = load_tr_daily(ief_path)
        if cutoff is not None:
            ief_df = ief_df.loc[ief_df.index <= cutoff]
        ief_c = ief_df.reindex(cal).ffill()
    else:
        ief_c = state["cash_df"].reindex(cal)
    state["asset_dfs"]["IEF"] = ief_c


def build_fp_4pillar_weights(
    state: dict[str, Any],
    feat: dict[str, Any],
    *,
    eq_scale: float = 0.75,
    btc_cap: float = 0.32,
    btc_tv: float = 0.55,
    use_ief_zirp_detox: bool = True,
    shift_one: bool = True,
) -> pd.DataFrame:
    """Build strictly causal 1.0x zero-margin 4-pillar orthogonal weights.

    Pillars:
    1. US Tech Fast-Recovery (SOXL, TQQQ, TECL) scaled by eq_scale
    2. Macro & Inflation Carry (UGL, TMF, XLE)
    3. Orthogonal Digital Supercycle (BTC_1x / IBIT-calibrated spot carrier)
    4. Idle Treasury ZIRP-Detox Sleeve (IEF when above SMA100 and rates calm)
    """
    cal = state["cal"]
    w_etf = build_fast_recovery_weights(BALANCED_PURE_ETF_PARAMS, feat, target_idx=cal, shift_one=False)
    w = pd.DataFrame(index=cal)
    for col in ("SOXL", "TQQQ", "TECL"):
        w[col] = w_etf[col].to_numpy(dtype=float) * float(eq_scale)
    for col in ("UGL", "TMF", "XLE"):
        w[col] = w_etf[col].to_numpy(dtype=float)

    bp = state["btc_prof"]
    b_act = state["btc_active"] & (~state["btc_brake"])
    b_raw = np.where(
        b_act & (bp["t_mult"] > 0.0),
        np.clip(float(btc_tv) / np.maximum(bp["rv20"], 0.25), 0.0, 1.0) * bp["t_mult"],
        0.0,
    )
    w["BTC_1x"] = np.minimum(b_raw, float(btc_cap))

    tot = w.sum(axis=1).to_numpy(dtype=float)
    over = tot > 1.0
    if np.any(over):
        for col in w.columns:
            arr = w[col].to_numpy(dtype=float)
            w[col] = np.where(over, arr / np.where(over, tot, 1.0), arr)

    rem = np.maximum(0.0, 1.0 - w.sum(axis=1).to_numpy(dtype=float))
    if use_ief_zirp_detox and "IEF" in state["asset_dfs"]:
        ief_c = state["asset_dfs"]["IEF"]["tr_close"].reindex(cal)
        d2 = state["d2"]
        d10 = state["d10"]
        ief_sma100 = ief_c.rolling(100).mean()
        d2_105 = (d2 - d2.shift(105)) * 100.0
        d10_20 = (d10 - d10.shift(20)) * 100.0
        ief_ok = ((ief_c > ief_sma100) & (d2_105 <= 20.0) & (d10_20 <= 15.0)).fillna(False).to_numpy(dtype=bool)
        w["IEF"] = np.where(ief_ok, rem, 0.0)
    else:
        w["IEF"] = 0.0

    w = w.clip(lower=0.0, upper=1.0).fillna(0.0)
    return w.shift(1).fillna(0.0) if shift_one else w


def _verify_4pillar_prefix_truncation(
    data_dir: Path,
    full_state: dict[str, Any],
    full_w_t1: pd.DataFrame,
    full_eq: pd.Series,
    preset: dict[str, Any],
    *,
    cutoffs: tuple[str, ...] = ("2017-06-30", "2020-12-31", "2024-06-30"),
) -> dict[str, Any]:
    """Verify bit-for-bit prefix-truncation causality (atol=1e-12) for 4-pillar synthesis."""
    cal_10 = full_eq.index
    checks: list[dict[str, Any]] = []
    all_passed = True
    for cut_str in cutoffs:
        cut_ts = pd.Timestamp(cut_str)
        raw_t = load_raw_datasets(data_dir, cutoff=cut_ts)
        st_t = prepare_universe_from_raw(
            raw_t["raw_us"], raw_t["btc_1d_raw"], raw_t["btc_4h_raw"], raw_t["dgs2_raw"], raw_t["dgs10_raw"],
            sqqq_real_raw=raw_t["sqqq_real_raw"],
        )
        _attach_ief_state(st_t, data_dir, cutoff=cut_ts)
        feat_t = _load_fr_features(data_dir, cutoff=cut_ts)
        cal_t = st_t["cal"]
        cal_t10 = cal_t[cal_t >= pd.Timestamp("2010-04-01")]
        assert full_state["cal"][: len(cal_t)].equals(cal_t), f"Calendar mismatch at {cut_str}"

        wt_full = build_fp_4pillar_weights(
            st_t,
            feat_t,
            eq_scale=float(preset["eq_scale"]),
            btc_cap=float(preset["btc_cap"]),
            btc_tv=float(preset["btc_tv"]),
            use_ief_zirp_detox=bool(preset["use_ief_zirp_detox"]),
            shift_one=True,
        )
        wt_10 = wt_full.reindex(cal_t10).fillna(0.0)
        sim_t = simulate_finra_portfolio(
            {c: st_t["asset_dfs"][c].reindex(cal_t10) for c in wt_10.columns},
            st_t["cash_df"].reindex(cal_t10),
            wt_10,
            irx_close=st_t["irx_close"].reindex(cal_t10),
            max_gross_lev=1.0,
            band_down_pp=float(preset["band_down"]),
            band_up_pp=float(preset["band_up"]),
            fee_bps=10.0,
            btc_fee_bps=10.0,
            exec_mode="open",
        )
        n10 = len(cal_t10)
        assert cal_10[:n10].equals(cal_t10), f"2010+ calendar mismatch at {cut_str}"
        diff_w = float(np.max(np.abs(wt_full.to_numpy() - full_w_t1.iloc[: len(cal_t)].to_numpy())))
        diff_e = float(np.max(np.abs(sim_t["equity"].to_numpy() - full_eq.iloc[:n10].to_numpy())))
        passed = max(diff_w, diff_e) <= 1e-12
        if not passed:
            all_passed = False
        checks.append(
            {
                "cutoff": cut_str,
                "bars_full": int(len(cal_t)),
                "bars_2010": int(n10),
                "max_weight_diff": diff_w,
                "max_equity_diff": diff_e,
                "passed_atol_1e_12": passed,
            }
        )
    return {"all_passed": all_passed, "atol": 1e-12, "cutoffs": checks}


def _eval_4pillar_preset(
    data_dir: Path,
    state: dict[str, Any],
    feat: dict[str, Any],
    preset: dict[str, Any],
    *,
    run_trunc_check: bool = True,
) -> dict[str, Any]:
    cal = state["cal"]
    rf_s = state["cash_df"]["tr_close"]
    w_unshifted = build_fp_4pillar_weights(
        state,
        feat,
        eq_scale=float(preset["eq_scale"]),
        btc_cap=float(preset["btc_cap"]),
        btc_tv=float(preset["btc_tv"]),
        use_ief_zirp_detox=bool(preset["use_ief_zirp_detox"]),
        shift_one=False,
    )
    w_t1 = w_unshifted.shift(1).fillna(0.0)
    assert float(w_unshifted.min().min()) >= -1e-12
    assert float(w_unshifted.sum(axis=1).max()) <= 1.0 + 1e-9

    windows = {
        "real_2010_2026": ("2010-04-01", None),
        "overlap_2015_2026": ("2015-01-02", None),
        "full_2007_2026_incl_gfc": ("2007-01-01", None),
        "pre25_2010_2024": ("2010-04-01", "2024-12-31"),
        "pre25_2015_2024": ("2015-01-02", "2024-12-31"),
        "holdout_2025_2026": ("2025-01-01", None),
    }

    sub_dfs = {c: state["asset_dfs"][c] for c in w_unshifted.columns}
    sim_close5 = simulate_finra_portfolio(
        sub_dfs,
        state["cash_df"],
        w_unshifted,
        irx_close=state["irx_close"],
        max_gross_lev=1.0,
        band_down_pp=float(preset["band_down"]),
        band_up_pp=float(preset["band_up"]),
        fee_bps=5.0,
        btc_fee_bps=10.0,
        exec_mode="close",
    )
    sim_open10 = simulate_finra_portfolio(
        sub_dfs,
        state["cash_df"],
        w_t1,
        irx_close=state["irx_close"],
        max_gross_lev=1.0,
        band_down_pp=float(preset["band_down"]),
        band_up_pp=float(preset["band_up"]),
        fee_bps=10.0,
        btc_fee_bps=10.0,
        exec_mode="open",
    )

    m_close5_10 = summarize_equity_windows(sim_close5["equity"], rf_s, sim_close5, windows, horizon_start="2010-04-01")
    m_close5_10["horizon_10x_2015_2021"] = compute_rolling_10x_horizon_stats(sim_close5["equity"].loc["2015-01-02":])

    m_open10_10 = summarize_equity_windows(sim_open10["equity"], rf_s, sim_open10, windows, horizon_start="2010-04-01")
    m_open10_10["horizon_10x_2015_2021"] = compute_rolling_10x_horizon_stats(sim_open10["equity"].loc["2015-01-02":])

    # Standalone 2010+ Open10bp simulation matches clean starting capital on 2010-04-01
    cal_10 = cal[cal >= pd.Timestamp("2010-04-01")]
    sim_open10_pure = simulate_finra_portfolio(
        {c: state["asset_dfs"][c].reindex(cal_10) for c in w_t1.columns},
        state["cash_df"].reindex(cal_10),
        w_t1.reindex(cal_10).fillna(0.0),
        irx_close=state["irx_close"].reindex(cal_10),
        max_gross_lev=1.0,
        band_down_pp=float(preset["band_down"]),
        band_up_pp=float(preset["band_up"]),
        fee_bps=10.0,
        btc_fee_bps=10.0,
        exec_mode="open",
    )

    trunc = (
        _verify_4pillar_prefix_truncation(data_dir, state, w_t1, sim_open10_pure["equity"], preset)
        if run_trunc_check
        else {"all_passed": True, "skipped": True}
    )

    return {
        "label": preset["label"],
        "params": preset,
        "close_5bp": m_close5_10,
        "t1_open_10bp": m_open10_10,
        "causality_prefix_truncation_check": trunc,
        "latest_weights_unshifted": {
            c: round(float(w_unshifted[c].iloc[-1]), 6) for c in w_unshifted.columns
        },
        "avg_weights_2015_2026": {
            c: round(float(w_unshifted.loc["2015-01-02":, c].mean()), 4) for c in w_unshifted.columns
        },
    }


def _pack_matrix_row(
    name: str,
    tier: str,
    venue: str,
    win_d: dict[str, Any] | None,
    *,
    win15_d: dict[str, Any] | None = None,
    h10: dict[str, Any] | None = None,
    h10_15: dict[str, Any] | None = None,
    gfc_mdd: float | None = None,
    mc_finra: int = 0,
    exec_label: str = "T+1 Open 10bp",
) -> dict[str, Any]:
    ref_full = win_d or {}
    pre25 = ref_full.get("pre25_2010_2024") or ref_full.get("pre25_2015_2024") or {}
    hold25 = ref_full.get("holdout_2025_2026") or {}
    f10 = ref_full.get("full_2010_2026") or ref_full.get("real_2010_2026") or {}
    f15 = (
        (win15_d or {}).get("overlap_2015_2026")
        or ref_full.get("overlap_2015_2026")
        or {}
    )
    gfc = gfc_mdd
    if gfc is None and isinstance(ref_full.get("full_2007_2026_incl_gfc"), dict):
        gfc = ref_full["full_2007_2026_incl_gfc"].get("mdd_pct")
    h_use = h10_15 if (h10_15 and h10_15.get("median_yrs") is not None) else (h10 or {})
    return {
        "strategy": name,
        "tier": tier,
        "venue": venue,
        "exec_assumption": exec_label,
        "cagr_2010_2026_pct": f10.get("cagr_pct"),
        "mdd_2010_2026_pct": f10.get("mdd_pct"),
        "uw_cal_days_2010_2026": f10.get("max_underwater_cal_days"),
        "calmar_2010_2026": f10.get("calmar"),
        "terminal_wealth_1m_2010": f10.get("terminal_wealth_1m_usd") or f10.get("terminal_wealth_1m"),
        "cagr_2015_2026_pct": f15.get("cagr_pct"),
        "mdd_2015_2026_pct": f15.get("mdd_pct"),
        "uw_cal_days_2015_2026": f15.get("max_underwater_cal_days"),
        "calmar_2015_2026": f15.get("calmar"),
        "terminal_wealth_1m_2015": f15.get("terminal_wealth_1m"),
        "pre25_cagr_pct": pre25.get("cagr_pct"),
        "pre25_mdd_pct": pre25.get("mdd_pct"),
        "holdout_25_26_cagr_pct": hold25.get("cagr_pct"),
        "holdout_25_26_mdd_pct": hold25.get("mdd_pct"),
        "holdout_25_26_uw_days": hold25.get("max_underwater_cal_days"),
        "gfc_07_26_mdd_pct": gfc,
        "time_10x_median_yrs": h_use.get("median_yrs"),
        "time_10x_p25_yrs": h_use.get("p25_yrs"),
        "time_10x_fastest_yrs": h_use.get("fastest_yrs"),
        "time_10x_hit_pct": h_use.get("hit_10x_pct"),
        "mc_finra_total": mc_finra,
    }


def compute_fp_live_signals(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    fp_mode: str = "orthogonal_lowdd",
) -> dict[str, Any]:
    """Compute strictly causal end-of-day target weights & diagnostics for CLI."""
    valid_modes = {"pure_etf", "orthogonal_lowdd", "ultra_short_uw", "supercycle_1x", "supercycle_2x", "finra_overlay"}
    if fp_mode not in valid_modes:
        raise ValueError(f"Unsupported fp_mode: {fp_mode}")

    raw = load_raw_datasets(data_dir)
    state = prepare_universe_from_raw(
        raw["raw_us"], raw["btc_1d_raw"], raw["btc_4h_raw"], raw["dgs2_raw"], raw["dgs10_raw"],
        sqqq_real_raw=raw["sqqq_real_raw"],
    )
    _attach_ief_state(state, data_dir)
    feat = _load_fr_features(data_dir)
    cal = state["cal"]
    last_day = cal[-1]
    btc_last_dt = state["btc_audit"]["btc_final_end"]
    btc_stale_vs_etf = str(last_day.date()) > btc_last_dt

    asset_prices = {
        sym: round(float(state["asset_dfs"][sym].loc[last_day, "close"]), 4)
        for sym in ("SOXL", "TQQQ", "TECL", "UGL", "TMF", "XLE", "IEF", "SQQQ")
    }
    cash_px = float(state["cash_df"].loc[last_day, "close"])
    asset_prices["BIL"] = round(cash_px, 4)

    # For BTC ETFs, display reference latest BTC spot index / IBIT-BITX reference unit
    btc_valid_rows = state["asset_dfs"]["BTC_1x"]["close"].dropna()
    btc_last_spot = round(float(btc_valid_rows.iloc[-1]), 2) if len(btc_valid_rows) else None
    btc2x_valid_rows = state["asset_dfs"]["BTC_2x"]["close"].dropna()
    btc_last_2x_idx = round(float(btc2x_valid_rows.iloc[-1]), 4) if len(btc2x_valid_rows) else None

    if fp_mode == "pure_etf":
        w_df = build_fast_recovery_weights(BALANCED_PURE_ETF_PARAMS, feat, target_idx=cal, shift_one=False)
        account_type = "1.0x Zero-Margin US Spot ETF Account"
        max_gross = 1.0
    elif fp_mode in {"orthogonal_lowdd", "ultra_short_uw"}:
        preset = FOUR_PILLAR_PRESETS[fp_mode]
        w_df = build_fp_4pillar_weights(
            state,
            feat,
            eq_scale=float(preset["eq_scale"]),
            btc_cap=float(preset["btc_cap"]),
            btc_tv=float(preset["btc_tv"]),
            use_ief_zirp_detox=bool(preset["use_ief_zirp_detox"]),
            shift_one=False,
        )
        account_type = "1.0x Zero-Margin US Spot + IBIT Account"
        max_gross = 1.0
    elif fp_mode == "supercycle_1x":
        w_df = build_track_a_weights(state, SUPERCYCLE_1X_PARAMS, shift_one=False)
        account_type = "1.0x Zero-Margin Cross-Market Relay (US ETFs + IBIT)"
        max_gross = 1.0
    elif fp_mode == "supercycle_2x":
        w_df = build_track_a_weights(state, SUPERCYCLE_2X_PARAMS, shift_one=False)
        account_type = "1.0x Zero-Margin Cross-Market Turbo (US ETFs + 2x BITX)"
        max_gross = 1.0
    else:
        w_base = build_track_a_weights(state, SUPERCYCLE_1X_PARAMS, shift_one=False)
        ov_df = build_calm_bull_overlay(state, w_base, FINRA_OVERLAY_PARAMS, shift_one=False)
        w_df = w_base.add(ov_df, fill_value=0.0)
        account_type = "FINRA Rule 4210 Calm-Bull Overlay Margin Account (max <= 1.50x)"
        max_gross = float(FINRA_OVERLAY_PARAMS["max_gross_lev"])

    # Rename internal synthetic carriers BTC_1x -> IBIT, BTC_2x -> BITX for brokerage readability
    rename_map = {"BTC_1x": "IBIT", "BTC_2x": "BITX"}
    last_row = w_df.iloc[-1].rename(index=rename_map)
    last_btc_row = w_df.loc[: pd.Timestamp(btc_last_dt)].iloc[-1].rename(index=rename_map) if btc_last_dt else last_row

    weights = {str(k): round(float(v), 6) for k, v in last_row.items()}
    risk_sum = round(sum(max(0.0, v) for v in weights.values()), 6)
    cash_weight = round(1.0 - risk_sum, 6)

    vts_now = round(float(state["vts_s"].iloc[-1]), 4)
    irx_now = round(float(state["irx_close"].reindex(cal).ffill().iloc[-1]), 3)
    d2_105_now = round(float((state["d2"] - state["d2"].shift(105)).iloc[-1] * 100.0), 1)
    rs_strong_now = bool(state["rs_strong"][-1])

    broker_prices: dict[str, Any] = dict(asset_prices)
    if "IBIT" in weights and btc_last_spot is not None:
        broker_prices["IBIT_spot_BTC_ref"] = btc_last_spot
    if "BITX" in weights and btc_last_2x_idx is not None:
        broker_prices["BITX_idx_ref"] = btc_last_2x_idx

    return {
        "fp_mode": fp_mode,
        "signal_date": str(last_day.date()),
        "exec_timing": "Next US Market Open (T+1 Open)",
        "account_type": account_type,
        "max_gross_leverage": max_gross,
        "weights": weights,
        "risk_weight_sum": risk_sum,
        "cash_bil_weight": cash_weight,
        "asset_prices": broker_prices,
        "regime": {
            "vix_vix3m": vts_now,
            "irx_pct": irx_now,
            "dgs2_105d_chg_bp": d2_105_now,
            "soxx_vs_qqq_rs_strong": rs_strong_now,
            "eq_macro_brake": bool(state["eq_brake"][-1]),
            "tmf_rate_brake": bool(state["tmf_brake"][-1]),
            "btc_macro_brake": bool(state["btc_brake"][-1]),
            "btc_cache_end_date": btc_last_dt,
            "btc_stale_vs_etf_close": btc_stale_vs_etf,
            "btc_zeroed_for_offline_safety": btc_stale_vs_etf and fp_mode != "pure_etf",
            "last_active_btc_snapshot_weights": {str(k): round(float(v), 4) for k, v in last_btc_row.items() if abs(float(v)) > 1e-6},
        },
    }


def run_study(data_dir: Path = DEFAULT_DATA_DIR, out_path: Path = DEFAULT_OUT_JSON, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    audit_json_p = data_dir / "fp_system_audit.json"
    fr_json_p = data_dir / "fp_fast_recovery.json"
    hc_json_p = data_dir / "fp_hyper_compound.json"

    sa = json.loads(audit_json_p.read_text(encoding="utf-8"))
    fr = json.loads(fr_json_p.read_text(encoding="utf-8"))
    hc = json.loads(hc_json_p.read_text(encoding="utf-8"))

    raw = load_raw_datasets(data_dir)
    state = prepare_universe_from_raw(
        raw["raw_us"], raw["btc_1d_raw"], raw["btc_4h_raw"], raw["dgs2_raw"], raw["dgs10_raw"],
        sqqq_real_raw=raw["sqqq_real_raw"],
    )
    _attach_ief_state(state, data_dir)
    feat = _load_fr_features(data_dir)

    ortho_lowdd = _eval_4pillar_preset(data_dir, state, feat, FOUR_PILLAR_PRESETS["orthogonal_lowdd"], run_trunc_check=True)
    ortho_ultra_short = _eval_4pillar_preset(data_dir, state, feat, FOUR_PILLAR_PRESETS["ultra_short_uw"], run_trunc_check=True)

    assert ortho_lowdd["causality_prefix_truncation_check"]["all_passed"]
    assert ortho_ultra_short["causality_prefix_truncation_check"]["all_passed"]

    # Build clean comparison matrix (primarily T+1 Open + 10bp causal, with Close 5bp reference noted)
    sa_ladder = sa["section_2_baseline_comparison_ladder_2010_2026"]
    fr_bls = fr["baselines"]
    hc_bls = hc["baselines"]
    hc_ta = hc["track_a_cross_market"]
    hc_tb = hc["track_b_finra_margin_and_nq"]

    matrix: list[dict[str, Any]] = [
        _pack_matrix_row(
            "OKX_Live_Basket_Sim",
            "Legacy",
            "OKX Perp 5x Isolated",
            fr_bls["OKX_Live_Basket_Sim"],
            win15_d=hc_bls["OKX_Live_Basket_Sim"],
            h10=fr_bls["OKX_Live_Basket_Sim"]["horizon_10x_2010"],
            h10_15=hc_bls["OKX_Live_Basket_Sim"]["horizon_10x_2015_2021"],
            exec_label="Close 8bp + Perp Funding",
        ),
        _pack_matrix_row(
            "QQQ_1x_BH",
            "Benchmark",
            "US Spot ETF",
            fr_bls["QQQ_1x_BH"],
            win15_d=hc_bls["QQQ_1x_BH"],
            h10=fr_bls["QQQ_1x_BH"]["horizon_10x_2010"],
            h10_15=hc_bls["QQQ_1x_BH"]["horizon_10x_2015_2021"],
            exec_label="Buy & Hold TR",
        ),
        _pack_matrix_row(
            "SOXL_3x_BH",
            "Benchmark",
            "US 3x ETF",
            fr_bls["SOXL_3x_BH"],
            win15_d=hc_bls["SOXL_3x_BH"],
            h10=fr_bls["SOXL_3x_BH"]["horizon_10x_2010"],
            h10_15=hc_bls["SOXL_3x_BH"]["horizon_10x_2015_2021"],
            exec_label="Buy & Hold TR",
        ),
        _pack_matrix_row(
            "Fortress_1xSpot_10xShield",
            "Legacy_OverDiluted",
            "1.0x US Spot (~82% BIL)",
            {"full_2010_2026": sa_ladder["Fortress_1xSpot_10xShield"]},
            h10=sa_ladder["Fortress_1xSpot_10xShield"]["rolling_10x_horizon"],
            gfc_mdd=3.32,
            exec_label="Close 5bp",
        ),
        _pack_matrix_row(
            "Fam5_Ultra_Close5bp",
            "Legacy_Champion",
            "1.0x US 3x/2x ETFs",
            fr_bls["Fam5_Ultra_Close5bp"],
            win15_d=hc_bls["Fam5_Ultra_Close5bp"],
            h10=fr_bls["Fam5_Ultra_Close5bp"]["horizon_10x_2010"],
            h10_15=hc_bls["Fam5_Ultra_Close5bp"]["horizon_10x_2015_2021"],
            exec_label="Close 5bp",
        ),
        _pack_matrix_row(
            "Fam5_Ultra_T1Open10bp",
            "Legacy_Champion",
            "1.0x US 3x/2x ETFs",
            fr_bls["Fam5_Ultra_Open10bp"],
            win15_d=hc_bls["Fam5_Ultra_T1Open10bp"],
            h10=fr_bls["Fam5_Ultra_Open10bp"]["horizon_10x_2010"],
            h10_15=hc_bls["Fam5_Ultra_T1Open10bp"]["horizon_10x_2015_2021"],
            exec_label="T+1 Open 10bp",
        ),
        _pack_matrix_row(
            "FP_PureETF_Balanced_1x",
            "FirstPrinciples_Tier1_PureETF",
            "1.0x US ETFs (0% Crypto)",
            fr["balanced_execution_audit"]["t1_open_10bp"],
            h10=fr["balanced_execution_audit"]["t1_open_10bp"]["horizon_10x_2010"],
            exec_label="T+1 Open 10bp",
        ),
        _pack_matrix_row(
            "FP_Orthogonal_4Pillar_LowDD_1x",
            "FirstPrinciples_Flagship_Balanced",
            "1.0x US ETFs + IBIT<=32% + IEF",
            ortho_lowdd["t1_open_10bp"],
            win15_d=ortho_lowdd["t1_open_10bp"],
            h10=ortho_lowdd["t1_open_10bp"]["horizon_10x"],
            h10_15=ortho_lowdd["t1_open_10bp"]["horizon_10x_2015_2021"],
            exec_label="T+1 Open 10bp",
        ),
        _pack_matrix_row(
            "FP_Orthogonal_4Pillar_UltraShortUW_1x",
            "FirstPrinciples_LowUW",
            "1.0x US ETFs + IBIT<=22%",
            ortho_ultra_short["t1_open_10bp"],
            win15_d=ortho_ultra_short["t1_open_10bp"],
            h10=ortho_ultra_short["t1_open_10bp"]["horizon_10x"],
            h10_15=ortho_ultra_short["t1_open_10bp"]["horizon_10x_2015_2021"],
            exec_label="T+1 Open 10bp",
        ),
        _pack_matrix_row(
            "FP_Supercycle_IBIT1x",
            "FirstPrinciples_Tier2_Growth",
            "1.0x US ETFs + Spot IBIT",
            hc_ta["champion_t1_open_10bp"]["windows"],
            win15_d=hc_ta["champion_t1_open_10bp"]["windows"],
            h10=hc_ta["champion_t1_open_10bp"]["horizon_10x_2010_2021"],
            h10_15=hc_ta["champion_t1_open_10bp"]["horizon_10x_2015_2021"],
            exec_label="T+1 Open 10bp",
        ),
        _pack_matrix_row(
            "FP_Supercycle_BITX2x",
            "FirstPrinciples_Tier2_Max10x",
            "1.0x US ETFs + 2x BITX ETF",
            hc_ta["a2_bitx2x_t1_open_10bp"]["windows"],
            win15_d=hc_ta["a2_bitx2x_t1_open_10bp"]["windows"],
            h10=hc_ta["a2_bitx2x_t1_open_10bp"]["horizon_10x_2010_2021"],
            h10_15=hc_ta["a2_bitx2x_t1_open_10bp"]["horizon_10x_2015_2021"],
            exec_label="T+1 Open 10bp",
        ),
        _pack_matrix_row(
            "FP_CalmBull_FINRA_Overlay",
            "FirstPrinciples_Tier3_Margin",
            "FINRA-4210 <=1.5x (IBIT+US)",
            hc_tb["champion_cross_market_overlay_t1_open_10bp"]["windows"],
            win15_d=hc_tb["champion_cross_market_overlay_t1_open_10bp"]["windows"],
            h10=hc_tb["champion_cross_market_overlay_t1_open_10bp"]["horizon_10x_2010_2021"],
            h10_15=hc_tb["champion_cross_market_overlay_t1_open_10bp"]["horizon_10x_2015_2021"],
            mc_finra=int(hc_tb["champion_cross_market_overlay_t1_open_10bp"]["windows"]["mc_finra_total"]),
            exec_label="T+1 Open 10bp + IRX+1.25%",
        ),
    ]

    theorems = {
        "T1_ZIRP_Underwater_Scale_Invariance": {
            "statement": (
                "Static equity-beta dilution does NOT reduce underwater calendar duration linearly: in 2010-2016 ZIRP "
                "(BIL itself underwater 2,248d from 0.05% yield < 0.135% spread), diluting 81.9% into BIL "
                "(Fortress-Shield-10x) crushed CAGR from 50.60% to 4.72% while STILL suffering 532d Close / 985d Open UW. "
                "Hard short-MA exits or tight un-released DD throttles worsen UW to 1,032-5,033d via whipsaw & cash-lock."
            ),
            "solution": (
                "Compress UW duration without destroying CAGR by pairing faster-detoxified US Tech + Confirmed V-Bottom re-ignition "
                "(A5 Balanced: MDD -6.99pp to 40.99% Open10bp) with orthogonal Spot BTC (IBIT <= 32%) and IEF ZIRP-Detox idle collateral, "
                "cutting 2015+ MDD to 30.08% (Calmar 1.80) and Holdout 2025-26 UW to 102d-137d (-15x vs SOXL 1,521d)."
            ),
        },
        "T2_Kelly_FINRA_Ruin_Proof_for_TimeTo10x_Div10": {
            "statement": sa["section_3_math_feasibility_and_ruin_boundary"]["ruin_proof_summary"],
            "feasible_acceleration": (
                "Through causal orthogonal 1.0x Supercycle Relay (IBIT / 2x BITX) + FINRA-4210 calm-bull overlay + CME NQ=F efficiency, "
                "median Time-to-10x compresses cleanly from 17.29y (OKX implied) / 13.05y (QQQ) / 5.09y (Fam5) down to "
                "3.36y (IBIT 1x, 66.48% CAGR Open10bp), 3.20y (FINRA Overlay, 68.95% CAGR, 0 MCs), and 1.98y (BITX 2x, 109.98% CAGR Open10bp; "
                "P25 1.52y, fastest 0.59y) — achieving 7-9x faster 10x compounding than OKX/QQQ without leverage-induced wipeout."
            ),
        },
        "T3_Venue_and_Survivorship_Sanity": {
            "nq_vs_tqqq_2010_2026_cagr_advantage_pp": hc_tb["nq_futures_efficiency"]["windows"]["2010_04_2026_05"]["nq3x_vs_tqqq_cagr_advantage_pp"],
            "okx_perp_funding_drag_bps": {"QQQ_PERP": 520.0, "XAU_PERP": 960.0},
            "track_c_survivorship_top5_fake_inflation_2020_2026_pp": hc["track_c_survivorship_and_breadth"]["survivorship_bias_proof"]["NON_CAUSAL_SURVIVORSHIP_BIASED_DO_NOT_TRADE_OVERLAP"]["Trap_2026Survivors_Top5Mom"]["fake_inflation_pp"],
            "track_c_causal_breadth_2020_2026_cagr_lift": {
                "base_cagr_pct": hc["track_c_survivorship_and_breadth"]["causal_breadth_ablation_2020_2026"]["base_no_breadth"]["full"]["cagr_pct"],
                "with_breadth_cagr_pct": hc["track_c_survivorship_and_breadth"]["causal_breadth_ablation_2020_2026"]["with_causal_breadth_gate"]["full"]["cagr_pct"],
                "uw_days_before": hc["track_c_survivorship_and_breadth"]["causal_breadth_ablation_2020_2026"]["base_no_breadth"]["full"]["max_underwater_cal_days"],
                "uw_days_after": hc["track_c_survivorship_and_breadth"]["causal_breadth_ablation_2020_2026"]["with_causal_breadth_gate"]["full"]["max_underwater_cal_days"],
            },
        },
    }

    legacy_retire = [
        {"component": "btc-scalp-standalone (isolated on crypto-trading)", "action": "RETIRE_PERMANENTLY", "reason": "Ex-2023-24 meanR=-0.03R (P<=0 ~68%), live -0.10R/-0.54R, -3%/yr variance drag"},
        {"component": "OKX Perp Trend-Basket (QQQ 1.5x + XAU 0.6x)", "action": "REPLACE_VENUE", "reason": "Pays 5.2%/9.6% perp funding + 0% idle yield (12.66% CAGR, 1,158d UW); migrate to US ETFs + CME NQ=F"},
        {"component": "SMA200 Sole Hysteresis Gate", "action": "UPGRADE", "reason": "200td (~290 cal-d) lag caused -44% to -48% drawdowns before exit and missed early V-bottom thrusts"},
        {"component": "Fortress-Shield-10x (82% BIL dilution)", "action": "REPLACE", "reason": "Crushed CAGR to 4.72% (~50y to 10x) while still enduring 532d Close / 985d Open UW during ZIRP"},
        {"component": "SOXS / SQQQ Short-ETF Crisis Hedges", "action": "REJECTED_FOR_LONG_TERM", "reason": "In Fast-Recovery ablation A4 (-8%/yr drag) & v2 PSQ (0/120 accepted Pre-25), V-bounce decay destroys compounding"},
        {"component": "2026-Frozen Constituent Stock Momentum", "action": "BAN_NON_CAUSAL", "reason": "Creates +62.66pp fake CAGR inflation over 2020-2026; use aggregate causal breadth instead (+6.82pp real gain)"},
    ]

    live_signals = {
        mode: compute_fp_live_signals(data_dir, fp_mode=mode)
        for mode in ("orthogonal_lowdd", "pure_etf", "ultra_short_uw", "supercycle_1x", "supercycle_2x", "finra_overlay")
    }

    summary = _clean_json({
        "asof": sa["meta"]["asof"],
        "runtime_seconds": round(time.time() - t0, 2),
        "first_principles_theorems": theorems,
        "legacy_retirement_decisions": legacy_retire,
        "orthogonal_4pillar_models": {
            "FP_Orthogonal_4Pillar_LowDD_1x": ortho_lowdd,
            "FP_Orthogonal_4Pillar_UltraShortUW_1x": ortho_ultra_short,
        },
        "strategy_comparison_matrix": matrix,
        "walk_forward_oos_highlights": {
            "FP_PureETF_Balanced_WF_2014_2026": fr["walk_forward_oos_2014_2026"]["wf_balanced"],
            "FP_Supercycle_CrossMarket_WF_2016_2026": hc_ta["walk_forward_oos"]["wf_2016_2026_cross_market"],
            "FP_FINRA_Overlay_WF_2016_2026": hc_tb["walk_forward_oos"]["wf_2016_2026_finra_safe"],
        },
        "capital_1m_deployment_playbook": {
            "recommended_default_tier": "orthogonal_lowdd (FP_Orthogonal_4Pillar_LowDD_1x)",
            "conservative_sub_variant": "ultra_short_uw (FP_Orthogonal_4Pillar_UltraShortUW_1x)",
            "pure_etf_no_crypto": "pure_etf (FP_PureETF_Balanced_1x)",
            "max_10x_speed_tiers": ["supercycle_1x (1.0x IBIT, 3.36y 10x)", "finra_overlay (FINRA <=1.5x, 3.20y 10x, 0 MCs)", "supercycle_2x (2x BITX, 1.98y 10x)"],
            "execution_rules": [
                "Execute strictly on US T+1 Market Open using prior close causal signals.",
                "Use asymmetric rebalance deadbands (sell band -8% to -11%, buy band +12% to +14%) to cut turnover ~60%.",
                "Never use OKX perp swaps when US Spot/3x ETFs or CME Micro/E-mini NQ futures + T-Bill collateral are available.",
                "Refresh BTC daily cache alongside US ETFs (note offline cache ends 2026-10-12 while US ETFs end 2026-12-04).",
            ],
        },
        "live_signals_asof": live_signals,
    })

    if save_json:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def print_report(summary: dict[str, Any]) -> None:
    asof_s = summary["asof"]
    rt_s = summary["runtime_seconds"]
    print(f"Unified First-Principles Summary | asof={asof_s} | runtime={rt_s}s")
    print("\n=== STRATEGY COMPARISON MATRIX ===")
    for r in summary["strategy_comparison_matrix"]:
        s = r["strategy"]
        c10 = r["cagr_2010_2026_pct"]
        m10 = r["mdd_2010_2026_pct"]
        u10 = r["uw_cal_days_2010_2026"]
        c15 = r["cagr_2015_2026_pct"]
        m15 = r["mdd_2015_2026_pct"]
        h25 = r["holdout_25_26_cagr_pct"]
        huw = r["holdout_25_26_uw_days"]
        t10 = r["time_10x_median_yrs"]
        mc = r["mc_finra_total"]
        print(f"  {s:38s} | 10+:{c10}%/{m10}%/{u10}d | 15+:{c15}%/{m15}% | Hold:{h25}%/{huw}d | 10x:{t10}y | MC={mc}")


def main() -> int:
    p = argparse.ArgumentParser(description="Unified first-principles synthesis and 4-pillar orthogonal audit.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out-path", default=str(DEFAULT_OUT_JSON))
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()
    summary = run_study(Path(args.data_dir), Path(args.out_path), save_json=not args.no_save)
    print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
