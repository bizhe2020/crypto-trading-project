"""FP-v3 Gear 3 (v2): De-Overfitted 5-Pillar Accelerator, CME Futures + BIL Collateral,
S-Curve BTC Maturation Stress, and FINRA-4210 Single-Dial Pareto Frontier (1999-2026).

Strictly built on `fp_v3_zero_cliff_orthogonal_core` (Weekly Friday Dual-Momentum + Shrunk Cov),
`fp_v3_data_universe` (27.9y 1999-2026), and `fp_v3_impossibility_and_anti_overfit` (7-Gate API).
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

import research.time_in_market.explore as E  # noqa: E402
from research.basket_legs.fp_v3_data_universe import (  # noqa: E402
    V3_DATA_DIR,
    load_v3_raw_files,
    prepare_v3_universe,
)
from research.basket_legs.fp_v3_impossibility_and_anti_overfit import (  # noqa: E402
    cscv_pbo_audit,
    deflated_sharpe_audit,
    stationary_block_bootstrap,
    subperiod_7era_table,
)
from research.basket_legs.fp_v3_zero_cliff_orthogonal_core import (  # noqa: E402
    build_v3_target_exposures,
    map_risk_weights_to_cash_carriers,
    precompute_v3_core_signals,
)
from research.basket_legs.hidden_risks_10x_shield_study import (  # noqa: E402
    compute_comprehensive_risk_metrics,
    compute_rolling_10x_horizon_stats,
)
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR, run_okx_benchmark  # noqa: E402


DEFAULT_OUT_JSON = DEFAULT_DATA_DIR / "fp_v3_pareto_accelerator.json"
PARETO_VOL_GRID: tuple[float, ...] = (0.06, 0.10, 0.15, 0.22, 0.30, 0.38, 0.46)
UNIVERSAL_CONSTANTS: dict[str, float] = {
    "tau_z": 1.0,
    "gamma": 2.5,
    "corr_shrink": 0.25,
    "l1_deadband": 0.05,
    "extra_risk_weight": 0.65,
}

V3_FINRA_MAINT_MAP: dict[str, float] = {
    "UPRO": 0.75, "TQQQ": 0.75, "TECL": 0.75, "SOXL": 0.75, "TMF": 0.75, "SQQQ": 0.75, "SOXS": 0.75,
    "QLD": 0.50, "UGL": 0.50, "BTC_2x": 0.50,
    "ES_F": 0.12, "NQ_F": 0.12, "GC_F": 0.12, "ZN_F": 0.04,
}
FUT_DIRECT_MAP: tuple[tuple[str, str], ...] = (
    ("SPY", "ES_F"),
    ("QQQ", "NQ_F"),
    ("GLD", "GC_F"),
    ("IEF", "ZN_F"),
)
FUT_FALLBACK_SPECS: tuple[tuple[str, str], ...] = (
    ("ES_F", "SPY"),
    ("NQ_F", "QQQ"),
    ("GC_F", "GLD"),
    ("ZN_F", "IEF"),
)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    return obj


def causal_splice_futures_proxy(
    real_fut_df: pd.DataFrame | None,
    spot_df: pd.DataFrame,
    irx_close: pd.Series,
    cal: pd.DatetimeIndex,
    *,
    spread_ann: float = 0.0035,
) -> pd.DataFrame:
    """Prefix-causal CME futures return index with pre-2000-09 spot parity fallback."""
    sp = spot_df.reindex(cal).ffill()
    sp_c = sp["tr_close"].to_numpy(dtype=float)
    sp_o = sp["tr_open"].to_numpy(dtype=float)
    sp_l = sp["tr_low"].to_numpy(dtype=float)
    irx_lag = (
        irx_close.reindex(cal).ffill().bfill().fillna(2.0).clip(lower=0.0).shift(1).bfill().fillna(2.0) / 100.0
    ).to_numpy(dtype=float)
    gaps = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).to_numpy(dtype=float)

    n = len(cal)
    r_par = np.zeros(n, dtype=float)
    for i in range(1, n):
        if np.isfinite(sp_c[i - 1]) and sp_c[i - 1] > 0.0 and np.isfinite(sp_c[i]):
            r_s = sp_c[i] / sp_c[i - 1] - 1.0
            r_par[i] = float(np.clip(r_s - (irx_lag[i] + spread_ann) * (gaps[i] / 365.0), -0.92, 2.5))

    safe_c = np.where(np.isfinite(sp_c) & (sp_c > 0.0), sp_c, 1.0)
    so_ratio = np.where((sp_c > 0.0) & np.isfinite(sp_o), sp_o / safe_c, 1.0)
    sl_ratio = np.where((sp_c > 0.0) & np.isfinite(sp_l), sp_l / safe_c, 1.0)

    real_r = (
        real_fut_df.reindex(cal)
        if (real_fut_df is not None and not real_fut_df.empty)
        else pd.DataFrame(index=cal, columns=["tr_open", "tr_low", "tr_close"])
    )
    fv = real_r["tr_close"].first_valid_index()
    split_pos = n if fv is None else int(cal.get_loc(fv))

    tr_c, tr_o, tr_l = np.empty(n, dtype=float), np.empty(n, dtype=float), np.empty(n, dtype=float)
    if split_pos == n:
        tr_c[0] = 100.0
        for i in range(1, n):
            tr_c[i] = tr_c[i - 1] * (1.0 + r_par[i])
        tr_o = tr_c * so_ratio
        tr_l = tr_c * sl_ratio
    else:
        rc = real_r["tr_close"].to_numpy(dtype=float)
        ro = real_r["tr_open"].to_numpy(dtype=float)
        rl = real_r["tr_low"].to_numpy(dtype=float)
        for i in range(split_pos, n):
            if np.isfinite(rc[i]) and rc[i] > 0.0:
                tr_c[i] = rc[i]
                tr_o[i] = ro[i] if (np.isfinite(ro[i]) and ro[i] > 0.0) else rc[i]
                tr_l[i] = rl[i] if (np.isfinite(rl[i]) and rl[i] > 0.0) else rc[i]
            else:
                tr_c[i] = tr_c[i - 1]
                tr_o[i] = tr_c[i]
                tr_l[i] = tr_c[i]
        cur = float(tr_c[split_pos])
        for i in range(split_pos - 1, -1, -1):
            cur = cur / (1.0 + r_par[i + 1])
            tr_c[i] = cur
            tr_o[i] = cur * so_ratio[i]
            tr_l[i] = cur * sl_ratio[i]

    return pd.DataFrame(
        {"open": tr_o, "high": tr_c, "low": tr_l, "close": tr_c, "adjclose": tr_c, "tr_open": tr_o, "tr_low": tr_l, "tr_close": tr_c},
        index=cal,
    )


def sanitize_v3_universe(uni: dict[str, Any]) -> dict[str, Any]:
    """Repair BTC IBIT post-2026-10 open/low gaps, causal futures holiday ffill & pre-SOXX SOXL mask."""
    cal: pd.DatetimeIndex = uni["cal"]
    asset_dfs = {k: df.copy() for k, df in uni["asset_dfs"].items()}
    irx_close: pd.Series = uni["irx_close"]

    if "IBIT" in asset_dfs and not asset_dfs["IBIT"].empty:
        ib = asset_dfs["IBIT"].reindex(cal)
        ib_c = ib["tr_close"].to_numpy(dtype=float)
        ib_o = ib["tr_open"].to_numpy(dtype=float)
        ib_l = ib["tr_low"].to_numpy(dtype=float)
        valid_ib = np.isfinite(ib_c) & (ib_c > 0.0)
        safe_ib_c = np.where(valid_ib, ib_c, 1.0)
        r_o = np.where(valid_ib & np.isfinite(ib_o), ib_o / safe_ib_c, 1.0)
        r_l = np.where(valid_ib & np.isfinite(ib_l), ib_l / safe_ib_c, 1.0)
        for bkey, lev_m in (("BTC_1x", 1.0), ("BTC_2x", 2.0)):
            if bkey not in asset_dfs:
                continue
            bdf = asset_dfs[bkey].reindex(cal)
            bc = bdf["tr_close"].to_numpy(dtype=float)
            bo = bdf["tr_open"].to_numpy(dtype=float).copy()
            bl = bdf["tr_low"].to_numpy(dtype=float).copy()
            fix_o = np.isfinite(bc) & (bc > 0.0) & (~np.isfinite(bo) | (bo <= 0.0)) & valid_ib
            if np.any(fix_o):
                bo = np.where(fix_o, bc * np.clip(1.0 + lev_m * (r_o - 1.0), 0.10, 3.0), bo)
                bl = np.where(fix_o, np.minimum(bo, bc * np.clip(1.0 + lev_m * (r_l - 1.0), 0.05, 1.0)), bl)
                bdf["tr_open"] = bo
                bdf["open"] = bo
                bdf["tr_low"] = bl
                bdf["low"] = bl
            asset_dfs[bkey] = bdf

    if "SOXX" in asset_dfs and "SOXL" in asset_dfs:
        fv_s = asset_dfs["SOXX"]["tr_close"].first_valid_index()
        if fv_s is not None:
            pre_m = cal < fv_s
            if np.any(pre_m):
                for col in asset_dfs["SOXL"].columns:
                    asset_dfs["SOXL"].loc[pre_m, col] = np.nan

    for fsym, ssym in FUT_FALLBACK_SPECS:
        raw_f = asset_dfs.get(fsym)
        if raw_f is not None and not raw_f.empty and raw_f["tr_close"].notna().any():
            fr = raw_f.reindex(cal)
            fv = fr["tr_close"].first_valid_index()
            if fv is not None:
                c_raw = fr["tr_close"].copy()
                na_hole = (cal >= fv) & c_raw.isna()
                c_fill = c_raw.ffill()
                for col in ("open", "high", "low", "close", "adjclose", "tr_open", "tr_low", "tr_close"):
                    if col in fr.columns:
                        s_col = fr[col].copy()
                        s_col.loc[na_hole] = c_fill.loc[na_hole]
                        fr[col] = s_col
            asset_dfs[f"{fsym}_RAW"] = fr
        asset_dfs[f"{fsym}_CONT"] = causal_splice_futures_proxy(asset_dfs.get(f"{fsym}_RAW"), asset_dfs[ssym], irx_close, cal, spread_ann=0.0035)

    out = dict(uni)
    out["asset_dfs"] = asset_dfs
    return out


def apply_btc_drift_haircut(uni: dict[str, Any], *, pos_excess_mult: float) -> dict[str, Any]:
    """Subtract fixed secular excess log-drift `(1 - pos_excess_mult) * 0.001589` while keeping 100% crashes/vol."""
    out = dict(uni)
    asset_dfs = {k: df.copy() for k, df in uni["asset_dfs"].items()}
    if "BTC_1x" not in asset_dfs:
        out["asset_dfs"] = asset_dfs
        return out

    cal: pd.DatetimeIndex = uni["cal"]
    b1 = asset_dfs["BTC_1x"].reindex(cal)
    c1 = b1["tr_close"].to_numpy(dtype=float)
    o1 = b1["tr_open"].to_numpy(dtype=float)
    l1 = b1["tr_low"].to_numpy(dtype=float)
    idx_v = np.flatnonzero(np.isfinite(c1) & (c1 > 0.0))
    if len(idx_v) < 2:
        out["asset_dfs"] = asset_dfs
        return out

    nc1 = np.full(len(cal), np.nan, dtype=float)
    no1 = np.full(len(cal), np.nan, dtype=float)
    nl1 = np.full(len(cal), np.nan, dtype=float)
    first_i = int(idx_v[0])
    nc1[first_i] = float(c1[first_i])
    no1[first_i] = float(o1[first_i]) if np.isfinite(o1[first_i]) else nc1[first_i]
    nl1[first_i] = float(l1[first_i]) if np.isfinite(l1[first_i]) else nc1[first_i]

    delta_lr = (1.0 - float(pos_excess_mult)) * 0.001589
    for k in range(1, len(idx_v)):
        i, prev_i = int(idx_v[k]), int(idx_v[k - 1])
        lr_i = math.log(max(c1[i] / c1[prev_i], 1e-6)) - delta_lr
        nc1[i] = nc1[prev_i] * math.exp(lr_i)
        or_i = (o1[i] / c1[i]) if (np.isfinite(o1[i]) and c1[i] > 0.0) else 1.0
        lr_low_i = (l1[i] / c1[i]) if (np.isfinite(l1[i]) and c1[i] > 0.0) else 1.0
        no1[i] = nc1[i] * or_i
        nl1[i] = min(no1[i], nc1[i], nc1[i] * lr_low_i)

    asset_dfs["BTC_1x"] = pd.DataFrame(
        {"open": no1, "high": nc1, "low": nl1, "close": nc1, "adjclose": nc1, "tr_open": no1, "tr_low": nl1, "tr_close": nc1},
        index=cal,
    )
    out["asset_dfs"] = asset_dfs
    return out


def map_tier_a_cash(
    w_1x_df: pd.DataFrame,
    asset_dfs: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tier (a): 1.0x Cash ETF carriers (zero borrowing, BTC_1x strictly <= 1x, zero dummy SOXL)."""
    cal = w_1x_df.index
    soxx_ready = (
        asset_dfs["SOXX"]["tr_close"].reindex(cal).notna().to_numpy(dtype=bool)
        if "SOXX" in asset_dfs
        else np.zeros(len(cal), dtype=bool)
    )
    w_car = map_risk_weights_to_cash_carriers(w_1x_df, max_gross_cash=1.0, prefer_qld=True)
    if "SOXL" in w_car.columns and "SMH" in w_car.columns and not np.all(soxx_ready):
        pre_s = (~soxx_ready) & (w_car["SOXL"].to_numpy(dtype=float) > 1e-12)
        if np.any(pre_s):
            w_car.loc[pre_s, "SMH"] = np.minimum(1.0, w_car.loc[pre_s, "SMH"] + 3.0 * w_car.loc[pre_s, "SOXL"])
            w_car.loc[pre_s, "SOXL"] = 0.0
            rs = w_car.loc[pre_s].sum(axis=1)
            over = rs > 1.0
            if np.any(over):
                idx_o = rs.index[over]
                w_car.loc[idx_o] = w_car.loc[idx_o].div(rs.loc[idx_o], axis=0)
    w_fut_empty = pd.DataFrame(0.0, index=cal, columns=["ES_F_CONT", "NQ_F_CONT", "GC_F_CONT", "ZN_F_CONT"])
    return w_car, w_fut_empty


def _apply_intraday_mm_safety_scale(
    w_phys: np.ndarray,
    phys_maint: np.ndarray,
    w_fut: np.ndarray,
    fut_maint: np.ndarray,
    port_cov_vol: np.ndarray,
    *,
    mm_ceiling: float = 0.88,
    crash_sigmas: float = 6.5,
) -> np.ndarray:
    """Smooth continuous causal FINRA+CME safety factor preserving exact pillar proportions."""
    mm_load = w_phys @ phys_maint + w_fut @ fut_maint
    crash_buf = float(crash_sigmas) * (port_cov_vol / math.sqrt(252.0))
    tot_load = mm_load + crash_buf
    need_cap = (np.sum(w_phys, axis=1) > 1.0) | (np.sum(w_fut, axis=1) > 0.0)
    scale = np.where(need_cap & (tot_load > mm_ceiling), mm_ceiling / np.maximum(tot_load, 1e-12), 1.0)
    return np.clip(scale, 0.0, 1.0)


def map_tier_b_futures(
    w_1x_df: pd.DataFrame,
    port_cov_vol: pd.Series,
    signals: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tier (b): Map SPY/QQQ/GLD/IEF/TLT onto CME Futures + BIL collateral with causal safety cap."""
    cal = w_1x_df.index
    w_phys = np.maximum(w_1x_df.to_numpy(dtype=float).copy(), 0.0)
    pcols = list(w_1x_df.columns)
    pidx = {c: j for j, c in enumerate(pcols)}

    fut_cols = ["ES_F_CONT", "NQ_F_CONT", "GC_F_CONT", "ZN_F_CONT"]
    w_fut = np.zeros((len(cal), len(fut_cols)), dtype=float)
    fidx = {c: k for k, c in enumerate(fut_cols)}

    for spot_s, fut_s in FUT_DIRECT_MAP:
        if spot_s in pidx:
            js, kf = pidx[spot_s], fidx[f"{fut_s}_CONT"]
            w_fut[:, kf] += w_phys[:, js]
            w_phys[:, js] = 0.0

    sidx = signals["sym_to_idx"]
    if "TLT" in pidx and "TLT" in sidx and "IEF" in sidx:
        jt = pidx["TLT"]
        sig_tlt = signals["sigma_mat"][:, sidx["TLT"]]
        sig_ief = signals["sigma_mat"][:, sidx["IEF"]]
        dur_ratio = np.clip(sig_tlt / np.maximum(sig_ief, 0.045), 1.0, 2.6)
        w_fut[:, fidx["ZN_F_CONT"]] += w_phys[:, jt] * dur_ratio
        w_phys[:, jt] = 0.0

    pm = np.asarray([V3_FINRA_MAINT_MAP.get(c, 0.25) for c in pcols], dtype=float)
    fm = np.asarray([0.12, 0.12, 0.12, 0.04], dtype=float)
    pv = port_cov_vol.reindex(cal).fillna(0.0).to_numpy(dtype=float)
    sc = _apply_intraday_mm_safety_scale(w_phys, pm, w_fut, fm, pv, mm_ceiling=0.88, crash_sigmas=6.5)

    return (
        pd.DataFrame(w_phys * sc[:, None], index=cal, columns=pcols),
        pd.DataFrame(w_fut * sc[:, None], index=cal, columns=fut_cols),
    )


def map_tier_c_finra(
    w_1x_df: pd.DataFrame,
    port_cov_vol: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tier (c): Pure 1x ETFs on FINRA Rule 4210 dynamic vol-scaled IBKR Pro margin."""
    cal = w_1x_df.index
    w_phys = np.maximum(w_1x_df.to_numpy(dtype=float).copy(), 0.0)
    pcols = list(w_1x_df.columns)
    pm = np.asarray([V3_FINRA_MAINT_MAP.get(c, 0.25) for c in pcols], dtype=float)
    w_fut = np.zeros((len(cal), 4), dtype=float)
    fm = np.asarray([0.12, 0.12, 0.12, 0.04], dtype=float)
    pv = port_cov_vol.reindex(cal).fillna(0.0).to_numpy(dtype=float)
    sc = _apply_intraday_mm_safety_scale(w_phys, pm, w_fut, fm, pv, mm_ceiling=0.88, crash_sigmas=6.5)
    return (
        pd.DataFrame(w_phys * sc[:, None], index=cal, columns=pcols),
        pd.DataFrame(w_fut, index=cal, columns=["ES_F_CONT", "NQ_F_CONT", "GC_F_CONT", "ZN_F_CONT"]),
    )


def simulate_v3_execution_tier(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    w_phys_df: pd.DataFrame,
    w_fut_df: pd.DataFrame,
    irx_close: pd.Series,
    *,
    l1_deadband: float = 0.05,
    max_phys_cash: float = 1.0,
    fee_bps: float = 10.0,
    btc_fee_bps: float = 10.0,
    fut_fee_bps: float = 2.0,
    margin_spread: float = 0.0100,
    exec_mode: str = "open",
    mm_rebal_trigger: float = 0.80,
) -> dict[str, Any]:
    """Unified L1-deadband simulator with exact intraday tr_low FINRA-4210 & CME futures variation margin."""
    if exec_mode not in {"open", "close"}:
        raise ValueError("exec_mode must be open or close")
    cal = w_phys_df.index
    nd = len(cal)
    pcols = list(w_phys_df.columns)
    fcols = list(w_fut_df.columns)
    np_c, nf_c = len(pcols), len(fcols)
    f_tr = "tr_open" if exec_mode == "open" else "tr_close"

    def _stack(cols: list[str], field: str) -> np.ndarray:
        if not cols:
            return np.zeros((nd, 0), dtype=float)
        return np.column_stack([
            asset_dfs[c][field].reindex(cal).to_numpy(dtype=float) if (c in asset_dfs and not asset_dfs[c].empty) else np.full(nd, np.nan)
            for c in cols
        ])

    p_tr_raw, p_lo_raw, p_cl_raw = _stack(pcols, f_tr), _stack(pcols, "tr_low"), _stack(pcols, "tr_close")
    valid_p = np.isfinite(p_tr_raw) & (p_tr_raw > 0.0) & np.isfinite(p_cl_raw) & (p_cl_raw > 0.0)
    p_tr = np.where(valid_p, p_tr_raw, 1.0)
    p_cl = np.where(valid_p, p_cl_raw, 1.0)
    p_lo = np.where(valid_p & np.isfinite(p_lo_raw) & (p_lo_raw > 0.0), p_lo_raw, p_cl)

    f_tr_raw, f_lo_raw, f_cl_raw = _stack(fcols, f_tr), _stack(fcols, "tr_low"), _stack(fcols, "tr_close")
    valid_f = np.isfinite(f_tr_raw) & (f_tr_raw > 0.0) & np.isfinite(f_cl_raw) & (f_cl_raw > 0.0)
    f_tr_a = np.where(valid_f, f_tr_raw, 1.0)
    f_cl_a = np.where(valid_f, f_cl_raw, 1.0)
    f_lo_a = np.where(valid_f & np.isfinite(f_lo_raw) & (f_lo_raw > 0.0), f_lo_raw, f_cl_a)

    s_tr = cash_df[f_tr].reindex(cal).ffill().bfill().to_numpy(dtype=float)
    s_cl = cash_df["tr_close"].reindex(cal).ffill().bfill().to_numpy(dtype=float)
    s_lo_raw = cash_df["tr_low"].reindex(cal).ffill().bfill().to_numpy(dtype=float)
    s_lo = np.where(np.isfinite(s_lo_raw) & (s_lo_raw > 0.0), s_lo_raw, s_cl)

    w_p = np.where(valid_p, np.maximum(np.nan_to_num(w_phys_df.to_numpy(dtype=float), nan=0.0), 0.0), 0.0)
    if max_phys_cash <= 1.0 + 1e-9:
        rs_p = w_p.sum(axis=1)
        over_p = rs_p > float(max_phys_cash)
        if np.any(over_p):
            w_p[over_p] *= float(max_phys_cash) / rs_p[over_p, None]
    w_f = np.where(valid_f, np.maximum(np.nan_to_num(w_fut_df.to_numpy(dtype=float), nan=0.0), 0.0), 0.0)

    pm_arr = np.asarray([V3_FINRA_MAINT_MAP.get(c, 0.25) for c in pcols], dtype=float)
    fm_arr = np.asarray([0.04 if c.startswith("ZN_F") else 0.12 for c in fcols], dtype=float)
    p_fee = np.asarray([(btc_fee_bps if c.startswith("BTC_") else fee_bps) * 1e-4 for c in pcols], dtype=float)
    s_fee_r = float(fee_bps) * 1e-4
    f_fee_r = float(fut_fee_bps) * 1e-4

    irx_rate = (
        irx_close.reindex(cal).ffill().bfill().fillna(2.0).clip(lower=0.0).shift(1).bfill().fillna(2.0) / 100.0
        + float(margin_spread)
    ).clip(lower=0.0).to_numpy(dtype=float)
    gaps = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).to_numpy(dtype=float)
    day_strs = [str(d.date()) for d in cal]

    cash = 1.0
    sh_p = np.zeros(np_c, dtype=float)
    q_f = np.zeros(nf_c, dtype=float)
    prev_f_cl = np.ones(nf_c, dtype=float)
    s_sh = 0.0

    eq_arr = np.ones(nd, dtype=float)
    phys_arr = np.zeros(nd, dtype=float)
    fut_arr = np.zeros(nd, dtype=float)
    bil_arr = np.zeros(nd, dtype=float)
    borr_arr = np.zeros(nd, dtype=float)
    mc_days: list[str] = []
    mc_idx: list[int] = []
    rebal_days, cum_interest, cum_fees, min_ex_liq = 0, 0.0, 0.0, 1.0
    db = float(l1_deadband)

    for i in range(nd):
        if nf_c > 0 and np.any(q_f > 0.0):
            for k in np.flatnonzero(q_f > 0.0):
                if valid_f[i, k]:
                    cash += q_f[k] * (f_tr_a[i, k] - prev_f_cl[k])
                else:
                    q_f[k] = 0.0

        pr, plo, pcl = p_tr[i], p_lo[i], p_cl[i]
        fr, flo, fcl = f_tr_a[i], f_lo_a[i], f_cl_a[i]
        sp, splo, spcl = float(s_tr[i]), float(s_lo[i]), float(s_cl[i])

        cur_mv = sh_p * pr
        cur_fmv = q_f * fr
        eq_trade = cash + float(np.sum(cur_mv)) + s_sh * sp

        cw_p = (cur_mv / eq_trade) if eq_trade > 1e-12 else np.zeros(np_c, dtype=float)
        cw_f = (cur_fmv / eq_trade) if eq_trade > 1e-12 else np.zeros(nf_c, dtype=float)
        tw_p, tw_f = w_p[i], w_f[i]

        l1 = float(np.sum(np.abs(tw_p - cw_p))) + (float(np.sum(np.abs(tw_f - cw_f))) if nf_c > 0 else 0.0)
        cur_mm = (float(np.sum(cur_mv * pm_arr)) + (float(np.sum(cur_fmv * fm_arr)) if nf_c > 0 else 0.0)) / max(eq_trade, 1e-12)
        tgt_mm = float(np.sum(tw_p * pm_arr)) + (float(np.sum(tw_f * fm_arr)) if nf_c > 0 else 0.0)
        mm_trig = (cur_mm > float(mm_rebal_trigger)) and (cur_mm > tgt_mm + 0.02)
        need = (l1 > db) or mm_trig

        if need:
            rebal_days += 1
            pos_eq = max(eq_trade, 0.0)
            deltas_p = tw_p * pos_eq - cur_mv
            for j in np.flatnonzero(deltas_p < -1e-12):
                sa = min(-float(deltas_p[j]), float(cur_mv[j]))
                fee = sa * p_fee[j]
                cash += sa - fee
                cum_fees += fee
                sh_p[j] = 0.0 if sa >= float(cur_mv[j]) - 1e-12 else max(0.0, sh_p[j] - sa / float(pr[j]))

            buy_idx = np.flatnonzero((deltas_p > 1e-12) & valid_p[i])
            if len(buy_idx) > 0:
                if max_phys_cash <= 1.0 + 1e-9:
                    avail = cash + s_sh * sp * (1.0 - s_fee_r)
                    nc = float(np.sum(deltas_p[buy_idx] * (1.0 + p_fee[buy_idx])))
                    sc = min(1.0, max(0.0, avail) / nc) if nc > 0.0 else 1.0
                else:
                    sc = 1.0
                cash_need = float(np.sum(deltas_p[buy_idx] * sc * (1.0 + p_fee[buy_idx])))
                if cash < cash_need and s_sh > 0.0 and sp > 0.0:
                    ss = min(s_sh * sp, (cash_need - cash) / max(1.0 - s_fee_r, 1e-9))
                    if ss > 1e-12:
                        fee_s = ss * s_fee_r
                        cash += ss - fee_s
                        cum_fees += fee_s
                        s_sh = 0.0 if ss >= s_sh * sp - 1e-12 else max(0.0, s_sh - ss / sp)
                for j in buy_idx:
                    ba = float(deltas_p[j]) * sc
                    if ba <= 1e-12:
                        continue
                    fee = ba * p_fee[j]
                    cash -= ba + fee
                    cum_fees += fee
                    sh_p[j] += ba / float(pr[j])

            if nf_c > 0:
                for k in range(nf_c):
                    tgt_n = float(tw_f[k]) * pos_eq if valid_f[i, k] else 0.0
                    cur_n = float(cur_fmv[k])
                    df_n = abs(tgt_n - cur_n)
                    if df_n > 1e-12:
                        fee_f = df_n * f_fee_r
                        cash -= fee_f
                        cum_fees += fee_f
                        q_f[k] = (tgt_n / float(fr[k])) if (tgt_n > 1e-12 and fr[k] > 0.0) else 0.0

        cur_s = s_sh * sp
        cash_tgt = max(0.0, cash + cur_s)
        if cash_tgt <= 1e-12 and s_sh > 0.0:
            fee_s = cur_s * s_fee_r
            cash += cur_s - fee_s
            cum_fees += fee_s
            s_sh = 0.0
        elif cash < -1e-12 and s_sh > 0.0 and sp > 0.0:
            ss = min(cur_s, -cash / max(1.0 - s_fee_r, 1e-9))
            if ss > 1e-12:
                fee_s = ss * s_fee_r
                cash += ss - fee_s
                cum_fees += fee_s
                s_sh = 0.0 if ss >= cur_s - 1e-12 else max(0.0, s_sh - ss / sp)
        elif cash_tgt > 1e-12 and sp > 0.0 and (need or abs(cash_tgt - cur_s) > 0.02 * max(eq_trade, 1e-9)):
            ds = cash_tgt - cur_s
            if ds > 1e-12:
                bs = min(ds, max(0.0, cash / (1.0 + s_fee_r)))
                if bs > 1e-12:
                    fee_s = bs * s_fee_r
                    cash -= bs + fee_s
                    cum_fees += fee_s
                    s_sh += bs / sp
            elif ds < -1e-12:
                ss = min(-ds, cur_s)
                if ss > 1e-12:
                    fee_s = ss * s_fee_r
                    cash += ss - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0 if ss >= cur_s - 1e-12 else max(0.0, s_sh - ss / sp)

        if abs(cash) < 1e-12:
            cash = 0.0

        has_fut_now = nf_c > 0 and bool(np.any(q_f > 1e-12))
        if cash < -1e-9 or has_fut_now:
            mv_plo = sh_p * plo
            mv_slo = s_sh * splo
            fut_mtm_lo = float(np.sum(q_f * (flo - fr))) if has_fut_now else 0.0
            eq_lo = cash + float(np.sum(mv_plo)) + mv_slo + fut_mtm_lo
            mm_fut_lo = float(np.sum((q_f * flo) * fm_arr)) if has_fut_now else 0.0
            s_hc = 0.01 if (cash >= -1e-9 and has_fut_now) else 0.25
            mm_req_lo = float(np.sum(mv_plo * pm_arr)) + mm_fut_lo + mv_slo * s_hc
            ex_liq = (eq_lo - mm_req_lo) / max(eq_lo, 1e-9)
            if ex_liq < min_ex_liq:
                min_ex_liq = ex_liq
            if eq_lo < mm_req_lo or eq_lo <= 0.0:
                mc_days.append(day_strs[i])
                mc_idx.append(i)

        if has_fut_now:
            cash += float(np.sum(q_f * (fcl - fr)))
        if nf_c > 0:
            prev_f_cl = np.where(valid_f[i], fcl, prev_f_cl)

        borrowed = max(0.0, -cash)
        if borrowed > 0.0:
            interest = borrowed * (irx_rate[i] / 365.0) * gaps[i]
            cash -= interest
            cum_interest += interest

        mv_pcl = float(np.sum(sh_p * pcl))
        mv_scl = s_sh * spcl
        eq_cl = cash + mv_pcl + mv_scl
        if eq_cl <= 1e-6:
            eq_arr[i:] = 0.0
            break
        eq_arr[i] = eq_cl
        phys_arr[i] = mv_pcl / eq_cl
        fut_arr[i] = (float(np.sum(q_f * fcl)) / eq_cl) if has_fut_now else 0.0
        bil_arr[i] = mv_scl / eq_cl
        borr_arr[i] = borrowed / eq_cl

    yrs = max((cal[-1] - cal[0]).days / 365.25, 1e-9)
    return {
        "equity": pd.Series(eq_arr, index=cal, name="equity"),
        "equity_arr": eq_arr,
        "w_phys_eff": pd.DataFrame(w_p, index=cal, columns=pcols),
        "w_fut_eff": pd.DataFrame(w_f, index=cal, columns=fcols),
        "rebal_per_year": round(rebal_days / yrs, 1),
        "avg_phys_expo": round(float(np.mean(phys_arr)), 3),
        "avg_fut_notional": round(float(np.mean(fut_arr)), 3),
        "avg_gross_expo": round(float(np.mean(phys_arr + fut_arr)), 3),
        "max_gross_expo": round(float(np.max(phys_arr + fut_arr)), 3),
        "avg_bil_collateral": round(float(np.mean(bil_arr)), 3),
        "max_borrowed_ratio": round(float(np.max(borr_arr)), 3),
        "cum_interest": round(cum_interest, 4),
        "cum_fees": round(cum_fees, 4),
        "mc_finra_total": len(mc_days),
        "mc_finra_pre25": sum(1 for d in mc_days if d <= "2024-12-31"),
        "mc_finra_holdout": sum(1 for d in mc_days if d >= "2025-01-01"),
        "mc_finra_days": mc_days[:15],
        "mc_finra_idx": mc_idx,
        "min_finra_excess_liq_pct": round(min_ex_liq * 100.0, 2),
    }


def run_cme_futures_efficiency_audit(uni: dict[str, Any]) -> dict[str, Any]:
    """Compare CME ES/NQ/GC/ZN + BIL collateral vs 1x & 3x/2x leveraged ETF carriers."""
    cal: pd.DatetimeIndex = uni["cal"]
    adfs = uni["asset_dfs"]
    bil_c = uni["cash_df"]["tr_close"].reindex(cal).ffill()
    irx_s = (uni["irx_close"].reindex(cal).ffill().bfill().fillna(2.0).clip(lower=0.0).shift(1).bfill().fillna(2.0) / 100.0)
    gaps = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0)
    r_bil = bil_c.pct_change(fill_method=None).fillna(0.0)

    specs = (
        ("ES_F_vs_SPY_UPRO", "ES_F_RAW", "SPY", "UPRO", 3.0),
        ("NQ_F_vs_QQQ_TQQQ", "NQ_F_RAW", "QQQ", "TQQQ", 3.0),
        ("GC_F_vs_GLD_UGL", "GC_F_RAW", "GLD", "UGL", 2.0),
        ("ZN_F_vs_IEF_TMF", "ZN_F_RAW", "IEF", "TMF", 3.0),
    )
    out: dict[str, Any] = {}
    for name, f_raw, spot_s, lev_s, lm in specs:
        if f_raw not in adfs:
            continue
        fc = adfs[f_raw]["tr_close"].dropna()
        sc = adfs[spot_s]["tr_close"].dropna()
        lc = adfs[lev_s]["tr_close"].dropna()
        ov = fc.index.intersection(sc.index).intersection(lc.index).sort_values()
        wins: dict[str, Any] = {}
        for wname, st in (("full_futures_overlap", str(ov[0].date())), ("modern_2010_2026", "2010-04-01")):
            sub = ov[ov >= pd.Timestamp(st)]
            if len(sub) < 100:
                continue
            rf_s = r_bil.reindex(sub).fillna(0.0)
            r_fut = fc.reindex(sub).pct_change(fill_method=None).fillna(0.0)
            r_sp = sc.reindex(sub).pct_change(fill_method=None).fillna(0.0)
            r_lv = lc.reindex(sub).pct_change(fill_method=None).fillna(0.0)
            yrs = max((sub[-1] - sub[0]).days / 365.25, 1e-6)

            def _cagr(r_arr: pd.Series) -> float:
                return round((float((1.0 + np.clip(r_arr, -0.95, 3.0)).cumprod().iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0, 2)

            fut_bil_1x = _cagr(rf_s + r_fut)
            spot_1x = _cagr(r_sp)
            fut_bil_lx = _cagr(rf_s + lm * r_fut)
            lev_etf_lx = _cagr(r_lv)
            avg_irx = float(irx_s.reindex(sub).mean() * 100.0)
            r_rf_d = irx_s.reindex(sub) * (gaps.reindex(sub) / 365.0)
            imp_fin = float((r_sp - r_fut).mean() * 252.0 * 100.0)
            wins[wname] = {
                "start": str(sub[0].date()),
                "end": str(sub[-1].date()),
                "corr_fut_vs_spot": round(float(r_fut.corr(r_sp)), 4),
                "spot_1x_cagr_pct": spot_1x,
                "fut_plus_bil_1x_cagr_pct": fut_bil_1x,
                "lev_mult": lm,
                "lev_etf_cagr_pct": lev_etf_lx,
                "fut_plus_bil_lev_cagr_pct": fut_bil_lx,
                "fut_vs_lev_etf_advantage_pp": round(fut_bil_lx - lev_etf_lx, 2),
                "avg_irx_pct": round(avg_irx, 2),
                "implied_financing_pct": round(imp_fin, 2),
                "implied_spread_over_irx_bps": round((imp_fin - avg_irx) * 100.0, 1),
                "lev_etf_measured_drag_bps": round(float(((lm * r_sp - (lm - 1.0) * r_rf_d) - r_lv).mean() * 252.0 * 10000.0), 1),
            }
        out[name] = wins
    return out


def _safe_eras_table(eq_s: pd.Series, rf_s: pd.Series) -> dict[str, Any]:
    """Safely summarize 7-era metrics even if extreme Kelly-ruin test hits 0 equity."""
    if float(eq_s.min()) > 1e-8:
        return subperiod_7era_table(eq_s, rf_s)
    zero_row = {
        "cagr_pct": -100.0,
        "mdd_pct": 100.0,
        "ann_vol_pct": 100.0,
        "sharpe": -1.0,
        "excess_sharpe": -1.0,
        "calmar": -1.0,
        "max_underwater_cal_days": int((eq_s.index[-1] - eq_s.index[0]).days),
        "available": True,
        "wiped_out": True,
    }
    keys = (
        "1999_2002_DotCom", "2003_2007_Expansion", "2007_2009_GFC",
        "2010_2014_PostGFC", "2015_2019_TighteningChop", "2020_2024_CovidInflationAI",
        "2025_2026_BlindHoldout", "full_1999_2026", "modern_2010_2026",
        "overlap_2015_2026", "pre25_1999_2024",
    )
    return {k: dict(zero_row) for k in keys}


def _eval_tier_run(
    signals: dict[str, Any],
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    irx_close: pd.Series,
    rf_s: pd.Series,
    *,
    tier: str,
    target_vol: float,
    tau_z: float = 1.0,
    gamma: float = 2.5,
    corr_shrink: float = 0.25,
    l1_deadband: float = 0.05,
    drop_syms: tuple[str, ...] = (),
    exec_mode: str = "open",
    fee_bps: float = 10.0,
    btc_fee_bps: float = 10.0,
    compute_full_tables: bool = True,
) -> dict[str, Any]:
    exp = build_v3_target_exposures(
        signals,
        target_vol=float(target_vol),
        tau_z=tau_z,
        gamma=gamma,
        corr_shrink=corr_shrink,
        drop_syms=drop_syms,
        extra_risk_weight=0.65,
        rebalance_cadence="weekly",
        ief_cap=0.65,
        dbc_cap=0.40,
    )
    w_1x, pv = exp["w_1x"], exp["port_cov_vol"]

    if tier == "cash_1x_etf":
        w_p_raw, w_f_raw = map_tier_a_cash(w_1x, asset_dfs)
        max_p = 1.0
    elif tier == "cme_futures_bil":
        w_p_raw, w_f_raw = map_tier_b_futures(w_1x, pv, signals)
        max_p = 10.0
    elif tier == "finra_4210_etf":
        w_p_raw, w_f_raw = map_tier_c_finra(w_1x, pv)
        max_p = 10.0
    else:
        raise ValueError(f"Unknown tier: {tier}")

    w_p = w_p_raw.shift(1).fillna(0.0) if exec_mode == "open" else w_p_raw
    w_f = w_f_raw.shift(1).fillna(0.0) if exec_mode == "open" else w_f_raw
    sim = simulate_v3_execution_tier(
        asset_dfs,
        cash_df,
        w_p,
        w_f,
        irx_close,
        l1_deadband=l1_deadband,
        max_phys_cash=max_p,
        fee_bps=fee_bps,
        btc_fee_bps=btc_fee_bps,
        fut_fee_bps=2.0,
        margin_spread=0.0100,
        exec_mode=exec_mode,
    )
    eq_s = sim["equity"]
    rets_s = (eq_s / eq_s.shift(1) - 1.0).dropna()
    out: dict[str, Any] = {
        "tier": tier,
        "target_vol": float(target_vol),
        "exec_mode": exec_mode,
        "eq": eq_s,
        "eq_arr": sim["equity_arr"],
        "rets": rets_s,
        "w_p": w_p,
        "w_f": w_f,
        "mc_finra_idx": sim["mc_finra_idx"],
        "mc_finra_total": sim["mc_finra_total"],
        "mc_finra_pre25": sim["mc_finra_pre25"],
        "mc_finra_holdout": sim["mc_finra_holdout"],
        "mc_finra_days": sim["mc_finra_days"],
        "min_finra_excess_liq_pct": sim["min_finra_excess_liq_pct"],
        "avg_phys_expo": sim["avg_phys_expo"],
        "avg_fut_notional": sim["avg_fut_notional"],
        "avg_gross_expo": sim["avg_gross_expo"],
        "max_gross_expo": sim["max_gross_expo"],
        "avg_bil_collateral": sim["avg_bil_collateral"],
        "max_borrowed_ratio": sim["max_borrowed_ratio"],
        "cum_interest": sim["cum_interest"],
        "cum_fees": sim["cum_fees"],
        "rebal_per_year": sim["rebal_per_year"],
    }
    if compute_full_tables:
        btc_col = w_p["BTC_1x"].to_numpy(dtype=float) if "BTC_1x" in w_p.columns else np.zeros(len(eq_s))
        btc_sub = btc_col[w_p.index >= pd.Timestamp("2016-01-01")]
        pre_sub = w_p.loc[:"2024-12-31"]
        eq_10 = eq_s.loc["2010-04-01":]
        eq_15 = eq_s.loc["2015-01-02":]
        wiped = float(eq_s.min()) <= 1e-8
        out.update({
            "wiped_out": wiped,
            "eras": _safe_eras_table(eq_s, rf_s),
            "dsr_n200": deflated_sharpe_audit(rets_s, n_trials=200, sr_std=0.25) if not wiped else {"prob_true_skill": 0.0, "passed_95": False},
            "dsr_n5000": deflated_sharpe_audit(rets_s, n_trials=5000, sr_std=0.28) if not wiped else {"prob_true_skill": 0.0, "passed_95": False},
            "horizon_10x_1999": compute_rolling_10x_horizon_stats(eq_s) if (len(eq_s) >= 60 and not wiped) else {},
            "horizon_10x_2010": compute_rolling_10x_horizon_stats(eq_10) if (len(eq_10) >= 60 and not wiped) else {},
            "horizon_10x_2015": compute_rolling_10x_horizon_stats(eq_15) if (len(eq_15) >= 60 and not wiped) else {},
            "avg_btc_w_2016_26": round(float(np.mean(btc_sub)), 4) if len(btc_sub) > 0 else 0.0,
            "max_single_w_pre25": round(float(np.max(pre_sub.to_numpy(dtype=float))), 4) if len(pre_sub) > 0 else 0.0,
        })
    return out


def _pack_public(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "tier": res["tier"],
        "target_vol": res["target_vol"],
        "exec_mode": res["exec_mode"],
        "eras": res["eras"],
        "dsr": res["dsr_n5000"],
        "dsr_n200": res["dsr_n200"],
        "dsr_n5000": res["dsr_n5000"],
        "horizon_10x_1999": res["horizon_10x_1999"],
        "horizon_10x_2010": res["horizon_10x_2010"],
        "horizon_10x_2015": res["horizon_10x_2015"],
        "mc_finra_total": res["mc_finra_total"],
        "mc_finra_pre25": res["mc_finra_pre25"],
        "mc_finra_holdout": res["mc_finra_holdout"],
        "mc_finra_days": res["mc_finra_days"],
        "min_finra_excess_liq_pct": res["min_finra_excess_liq_pct"],
        "avg_phys_expo": res["avg_phys_expo"],
        "avg_fut_notional": res["avg_fut_notional"],
        "avg_gross_expo": res["avg_gross_expo"],
        "max_gross_expo": res["max_gross_expo"],
        "avg_bil_collateral": res["avg_bil_collateral"],
        "max_borrowed_ratio": res["max_borrowed_ratio"],
        "cum_interest": res["cum_interest"],
        "cum_fees": res["cum_fees"],
        "rebal_per_year": res["rebal_per_year"],
        "avg_btc_w_2016_26": res["avg_btc_w_2016_26"],
        "max_single_w_pre25": res["max_single_w_pre25"],
    }


def _run_prefix_truncation_gear3(
    tv_cash: float,
    tv_fut: float,
    tv_finra: float,
    ref_cash: dict[str, Any],
    ref_fut: dict[str, Any],
    ref_finra: dict[str, Any],
    cutoffs: tuple[str, ...] = ("2002-12-31", "2008-12-31", "2018-12-31", "2024-06-30"),
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    all_passed = True
    for c_str in cutoffs:
        raw_t = load_v3_raw_files(cutoff=pd.Timestamp(c_str))
        uni_t = sanitize_v3_universe(prepare_v3_universe(raw_t))
        sig_t = precompute_v3_core_signals(uni_t, extra_pillars=("BTC_1x",))
        cal_t = uni_t["cal"]
        adfs_t, cdf_t, irx_t, rf_t = uni_t["asset_dfs"], uni_t["cash_df"], uni_t["irx_close"], uni_t["cash_df"]["tr_close"]

        r_c = _eval_tier_run(sig_t, adfs_t, cdf_t, irx_t, rf_t, tier="cash_1x_etf", target_vol=tv_cash, exec_mode="open", fee_bps=10.0, compute_full_tables=False)
        r_f = _eval_tier_run(sig_t, adfs_t, cdf_t, irx_t, rf_t, tier="cme_futures_bil", target_vol=tv_fut, exec_mode="open", fee_bps=10.0, compute_full_tables=False)
        r_m = _eval_tier_run(sig_t, adfs_t, cdf_t, irx_t, rf_t, tier="finra_4210_etf", target_vol=tv_finra, exec_mode="open", fee_bps=10.0, compute_full_tables=False)

        dc_w = float(np.max(np.abs(r_c["w_p"].to_numpy() - ref_cash["w_p"].loc[cal_t, r_c["w_p"].columns].to_numpy())))
        dc_e = float(np.max(np.abs(r_c["eq"].to_numpy() - ref_cash["eq"].loc[cal_t].to_numpy())))
        df_wp = float(np.max(np.abs(r_f["w_p"].to_numpy() - ref_fut["w_p"].loc[cal_t, r_f["w_p"].columns].to_numpy())))
        df_wf = float(np.max(np.abs(r_f["w_f"].to_numpy() - ref_fut["w_f"].loc[cal_t, r_f["w_f"].columns].to_numpy())))
        df_e = float(np.max(np.abs(r_f["eq"].to_numpy() - ref_fut["eq"].loc[cal_t].to_numpy())))
        dm_w = float(np.max(np.abs(r_m["w_p"].to_numpy() - ref_finra["w_p"].loc[cal_t, r_m["w_p"].columns].to_numpy())))
        dm_e = float(np.max(np.abs(r_m["eq"].to_numpy() - ref_finra["eq"].loc[cal_t].to_numpy())))
        mx = max(dc_w, dc_e, df_wp, df_wf, df_e, dm_w, dm_e)
        passed = mx <= 1e-12
        if not passed:
            all_passed = False
        rows.append({
            "cutoff": c_str,
            "bars": int(len(cal_t)),
            "cash_w_diff": dc_w,
            "cash_eq_diff": dc_e,
            "fut_w_diff": max(df_wp, df_wf),
            "fut_eq_diff": df_e,
            "finra_w_diff": dm_w,
            "finra_eq_diff": dm_e,
            "passed": passed,
        })
    return {"all_passed": all_passed, "atol": 1e-12, "cutoffs": rows}


def run_v3_pareto_accelerator(*, save_json: bool = True, out_path: Path = DEFAULT_OUT_JSON) -> dict[str, Any]:
    t0 = time.time()
    raw = load_v3_raw_files()
    uni = sanitize_v3_universe(prepare_v3_universe(raw))
    cal = uni["cal"]
    asset_dfs, cash_df, irx_close = uni["asset_dfs"], uni["cash_df"], uni["irx_close"]
    rf_s = cash_df["tr_close"]

    signals = precompute_v3_core_signals(uni, extra_pillars=("BTC_1x",))
    cme_audit = run_cme_futures_efficiency_audit(uni)

    tiers = ("cash_1x_etf", "cme_futures_bil", "finra_4210_etf")
    frontier_cache: dict[str, dict[float, dict[str, Any]]] = {t: {} for t in tiers}
    frontier_rows: list[dict[str, Any]] = []
    for tv in PARETO_VOL_GRID:
        for tier_name in tiers:
            res = _eval_tier_run(
                signals, asset_dfs, cash_df, irx_close, rf_s,
                tier=tier_name, target_vol=tv, exec_mode="open", fee_bps=10.0,
            )
            frontier_cache[tier_name][tv] = res
            er = res["eras"]
            frontier_rows.append({
                "tier": tier_name,
                "target_vol": tv,
                "mc_finra_total": res["mc_finra_total"],
                "mc_finra_pre25": res["mc_finra_pre25"],
                "min_finra_excess_liq_pct": res["min_finra_excess_liq_pct"],
                "avg_gross_expo": res["avg_gross_expo"],
                "rebal_per_year": res["rebal_per_year"],
                "max_single_w_pre25": res["max_single_w_pre25"],
                "pre25_1999_2024": er["pre25_1999_2024"],
                "full_1999_2026": er["full_1999_2026"],
                "modern_2010_2026": er["modern_2010_2026"],
                "overlap_2015_2026": er["overlap_2015_2026"],
                "holdout_2025_2026": er["2025_2026_BlindHoldout"],
                "horizon_10x_1999": res["horizon_10x_1999"],
                "horizon_10x_2015": res["horizon_10x_2015"],
            })

    exp_ung = build_v3_target_exposures(signals, target_vol=0.46, extra_risk_weight=0.65, rebalance_cadence="weekly", ief_cap=0.65, dbc_cap=0.40)
    w_ung = exp_ung["w_1x"].shift(1).fillna(0.0)
    w_f0 = pd.DataFrame(0.0, index=cal, columns=["ES_F_CONT", "NQ_F_CONT", "GC_F_CONT", "ZN_F_CONT"])
    sim_ung = simulate_v3_execution_tier(
        asset_dfs, cash_df, w_ung, w_f0, irx_close,
        l1_deadband=0.05, max_phys_cash=10.0, fee_bps=10.0, margin_spread=0.0100, exec_mode="open", mm_rebal_trigger=99.0,
    )
    ungated_counterexample = {
        "label": "Ungated_NoFINRASafetyCap_tv0.46",
        "wiped_out": float(sim_ung["equity"].min()) <= 1e-8,
        "mc_finra_total": sim_ung["mc_finra_total"],
        "mc_finra_sample_days": sim_ung["mc_finra_days"][:10],
        "min_finra_excess_liq_pct": sim_ung["min_finra_excess_liq_pct"],
        "full_1999_2026": (
            {"cagr_pct": -100.0, "mdd_pct": 100.0, "wiped_out": True}
            if float(sim_ung["equity"].min()) <= 1e-8
            else compute_comprehensive_risk_metrics(sim_ung["equity"], rf_s)
        ),
    }

    def _pick_cash_champ() -> float:
        elig = [
            tv for tv in PARETO_VOL_GRID
            if frontier_cache["cash_1x_etf"][tv]["max_single_w_pre25"] <= 1.0001
            and frontier_cache["cash_1x_etf"][tv]["eras"]["pre25_1999_2024"]["mdd_pct"] <= 28.0
        ]
        pool = elig if elig else list(PARETO_VOL_GRID)
        return max(
            pool,
            key=lambda tv: (
                frontier_cache["cash_1x_etf"][tv]["eras"]["pre25_1999_2024"]["cagr_pct"]
                + 4.0 * frontier_cache["cash_1x_etf"][tv]["eras"]["pre25_1999_2024"]["calmar"]
            ),
        )

    def _pick_levered_champ(tier_name: str) -> float:
        pre_ok = [
            tv for tv in PARETO_VOL_GRID
            if frontier_cache[tier_name][tv]["mc_finra_pre25"] == 0
            and not frontier_cache[tier_name][tv].get("wiped_out", False)
        ]
        if not pre_ok:
            raise RuntimeError(f"No FINRA-safe candidate found pre-2025 for {tier_name}")
        safe_48 = [tv for tv in pre_ok if frontier_cache[tier_name][tv]["eras"]["pre25_1999_2024"]["mdd_pct"] <= 48.0]
        safe_55 = [tv for tv in pre_ok if frontier_cache[tier_name][tv]["eras"]["pre25_1999_2024"]["mdd_pct"] <= 55.0]
        pool = safe_48 if safe_48 else (safe_55 if safe_55 else pre_ok)
        return max(
            pool,
            key=lambda tv: frontier_cache[tier_name][tv]["eras"]["pre25_1999_2024"]["cagr_pct"],
        )

    tv_cash = _pick_cash_champ()
    tv_fut = _pick_levered_champ("cme_futures_bil")
    tv_finra = _pick_levered_champ("finra_4210_etf")

    champ_cash_open = frontier_cache["cash_1x_etf"][tv_cash]
    champ_fut_open = frontier_cache["cme_futures_bil"][tv_fut]
    champ_finra_open = frontier_cache["finra_4210_etf"][tv_finra]

    champ_cash_close = _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="cash_1x_etf", target_vol=tv_cash, exec_mode="close", fee_bps=5.0)
    champ_fut_close = _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="cme_futures_bil", target_vol=tv_fut, exec_mode="close", fee_bps=5.0)
    champ_finra_close = _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="finra_4210_etf", target_vol=tv_finra, exec_mode="close", fee_bps=5.0)

    orig_f = E.LONG_FUNDING_PER_DAY
    try:
        okx_res = run_okx_benchmark(asset_dfs["QQQ"], asset_dfs["GLD"])
    finally:
        E.LONG_FUNDING_PER_DAY = orig_f
    okx_eq = okx_res["equity"].reindex(cal).ffill().dropna()
    baselines = {
        "SPY_1x_BH": subperiod_7era_table(asset_dfs["SPY"]["tr_close"], rf_s),
        "QQQ_1x_BH": subperiod_7era_table(asset_dfs["QQQ"]["tr_close"], rf_s),
        "SOXL_3x_Spliced_BH": subperiod_7era_table(asset_dfs["SOXL"]["tr_close"].dropna(), rf_s),
        "OKX_Live_Basket_Sim": subperiod_7era_table(okx_eq, rf_s),
        "BTC_1x_BH": subperiod_7era_table(asset_dfs["BTC_1x"]["tr_close"].dropna().loc["2015-01-02":], rf_s),
    }

    scurve_stress: dict[str, Any] = {}
    for s_lbl, mult in (
        ("btc_100pct_actual", 1.0),
        ("btc_50pct_drift_haircut", 0.50),
        ("btc_25pct_drift_haircut", 0.25),
        ("btc_0pct_zero_excess_drift", 0.0),
    ):
        if mult == 1.0:
            uni_s, sig_s = uni, signals
        else:
            uni_s = apply_btc_drift_haircut(uni, pos_excess_mult=mult)
            sig_s = precompute_v3_core_signals(uni_s, extra_pillars=("BTC_1x",))
        adfs_s, cdf_s, irx_s, rf_st = uni_s["asset_dfs"], uni_s["cash_df"], uni_s["irx_close"], uni_s["cash_df"]["tr_close"]
        btc_bh_st = subperiod_7era_table(adfs_s["BTC_1x"]["tr_close"].dropna().loc["2015-01-02":], rf_st)
        r_cash_s = _eval_tier_run(sig_s, adfs_s, cdf_s, irx_s, rf_st, tier="cash_1x_etf", target_vol=tv_cash, exec_mode="open", fee_bps=10.0)
        r_fut_s = _eval_tier_run(sig_s, adfs_s, cdf_s, irx_s, rf_st, tier="cme_futures_bil", target_vol=tv_fut, exec_mode="open", fee_bps=10.0)
        r_fin_s = _eval_tier_run(sig_s, adfs_s, cdf_s, irx_s, rf_st, tier="finra_4210_etf", target_vol=tv_finra, exec_mode="open", fee_bps=10.0)
        scurve_stress[s_lbl] = {
            "btc_1x_standalone_2015_2026": btc_bh_st["overlap_2015_2026"],
            "v3_pareto_accel_1x_open10bp": _pack_public(r_cash_s),
            "v3_futures_finra_open10bp": _pack_public(r_fut_s),
            "v3_etf_finra_open10bp": _pack_public(r_fin_s),
        }

    cf_specs = (
        ("Full_5Pillar", ()),
        ("Ex_BTC", ("BTC_1x",)),
        ("Ex_SOXX_SMH", ("SOXX", "SMH")),
        ("Ex_Tech_All", ("SMH", "SOXX", "XLK", "QQQ")),
        ("Ex_Tech_And_BTC", ("SMH", "SOXX", "XLK", "QQQ", "BTC_1x")),
    )
    counterfactuals: dict[str, Any] = {"v3_pareto_accel_1x": {}, "v3_futures_finra": {}}
    for cname, drops in cf_specs:
        rc = champ_cash_open if not drops else _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="cash_1x_etf", target_vol=tv_cash, drop_syms=drops, exec_mode="open", fee_bps=10.0)
        rf_res = champ_fut_open if not drops else _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="cme_futures_bil", target_vol=tv_fut, drop_syms=drops, exec_mode="open", fee_bps=10.0)
        counterfactuals["v3_pareto_accel_1x"][cname] = _pack_public(rc)
        counterfactuals["v3_futures_finra"][cname] = _pack_public(rf_res)

    # CSCV PBO (both 27-variant structural stability around selected tv AND full 108-variant grid)
    cscv_cash, cscv_fut, cscv_cash_27, cscv_fut_27, cscv_finra_27 = {}, {}, {}, {}, {}
    wf_fut_eqs, wf_fut_mcs, wf_fut_labels = [], [], []
    wf_cash_eqs, wf_cash_labels = [], []
    for tz in (0.75, 1.0, 1.25):
        for gm in (1.5, 2.5, 3.5):
            for cs in (0.15, 0.25, 0.35):
                tag27 = f"tz{tz}_g{gm}_cs{cs}"
                r_c27 = _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="cash_1x_etf", target_vol=tv_cash, tau_z=tz, gamma=gm, corr_shrink=cs, exec_mode="open", fee_bps=10.0, compute_full_tables=False)
                r_f27 = _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="cme_futures_bil", target_vol=tv_fut, tau_z=tz, gamma=gm, corr_shrink=cs, exec_mode="open", fee_bps=10.0, compute_full_tables=False)
                r_m27 = _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="finra_4210_etf", target_vol=tv_finra, tau_z=tz, gamma=gm, corr_shrink=cs, exec_mode="open", fee_bps=10.0, compute_full_tables=False)
                cscv_cash_27[tag27] = r_c27["rets"]
                cscv_fut_27[tag27] = r_f27["rets"]
                cscv_finra_27[tag27] = r_m27["rets"]

                for tv_m in (0.15, 0.22, 0.30, 0.38):
                    rc_v = _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="cash_1x_etf", target_vol=tv_m, tau_z=tz, gamma=gm, corr_shrink=cs, exec_mode="open", fee_bps=10.0, compute_full_tables=False)
                    rf_v = _eval_tier_run(signals, asset_dfs, cash_df, irx_close, rf_s, tier="cme_futures_bil", target_vol=tv_m, tau_z=tz, gamma=gm, corr_shrink=cs, exec_mode="open", fee_bps=10.0, compute_full_tables=False)
                    tag = f"tv{tv_m}_{tag27}"
                    cscv_cash[tag] = rc_v["rets"]
                    cscv_fut[tag] = rf_v["rets"]
                    wf_cash_eqs.append(rc_v["eq_arr"])
                    wf_cash_labels.append({"target_vol": tv_m, "tau_z": tz, "gamma": gm, "corr_shrink": cs})
                    wf_fut_eqs.append(rf_v["eq_arr"])
                    wf_fut_mcs.append(rf_v["mc_finra_idx"])
                    wf_fut_labels.append({"target_vol": tv_m, "tau_z": tz, "gamma": gm, "corr_shrink": cs})

    pbo_cash_108 = cscv_pbo_audit(pd.DataFrame(cscv_cash).dropna(), n_blocks=16)
    pbo_fut_108 = cscv_pbo_audit(pd.DataFrame(cscv_fut).dropna(), n_blocks=16)
    pbo_cash_27 = cscv_pbo_audit(pd.DataFrame(cscv_cash_27).dropna(), n_blocks=16)
    pbo_fut_27 = cscv_pbo_audit(pd.DataFrame(cscv_fut_27).dropna(), n_blocks=16)
    pbo_finra_27 = cscv_pbo_audit(pd.DataFrame(cscv_finra_27).dropna(), n_blocks=16)

    def _run_wf_oos(eq_list: list[np.ndarray], mc_list: list[list[int]] | None, labels: list[dict[str, float]], *, max_mdd_tr: float) -> dict[str, Any]:
        segs, picks = [], []
        for yr in range(2005, 2027):
            tr1 = int(cal.searchsorted(pd.Timestamp(f"{yr - 1}-12-31"), side="right"))
            te0 = int(cal.searchsorted(pd.Timestamp(f"{yr}-01-01"), side="left"))
            te1 = int(cal.searchsorted(pd.Timestamp(f"{yr}-12-31"), side="right"))
            yrs_tr = max((cal[tr1 - 1] - cal[0]).days / 365.25, 1.0)
            best_i, best_sc, fb_i, fb_sc = 0, -1e9, 0, -1e9
            for idx_w, arr in enumerate(eq_list):
                if mc_list is not None and any(mci < tr1 for mci in mc_list[idx_w]):
                    continue
                seg = arr[:tr1]
                c_tr = (seg[-1] ** (1.0 / yrs_tr) - 1.0) * 100.0
                d_tr = float(np.max(1.0 - seg / np.maximum.accumulate(seg))) * 100.0
                sc = c_tr / max(d_tr, 1.0) + 0.03 * c_tr
                if d_tr <= max_mdd_tr and sc > best_sc:
                    best_sc, best_i = sc, idx_w
                if sc > fb_sc:
                    fb_sc, fb_i = sc, idx_w
            pick = best_i if best_sc > -1e8 else fb_i
            if te1 > te0:
                ab = eq_list[pick]
                segs.append(pd.Series(ab[te0:te1] / ab[te0 - 1 : te1 - 1] - 1.0, index=cal[te0:te1]))
                picks.append({"year": yr, "picked": labels[pick]})
        wfeq = (1.0 + pd.concat(segs).sort_index()).cumprod()
        return {
            "wf_2005_2026": compute_comprehensive_risk_metrics(wfeq, rf_s.reindex(wfeq.index)),
            "wf_2015_2026": compute_comprehensive_risk_metrics(wfeq.loc["2015-01-02":], rf_s.reindex(wfeq.loc["2015-01-02":].index)),
            "wf_2025_2026_holdout": compute_comprehensive_risk_metrics(wfeq.loc["2025-01-01":], rf_s.reindex(wfeq.loc["2025-01-01":].index)),
            "yearly_picks_recent": picks[-6:],
        }

    wf_oos = {
        "cash_1x_etf": _run_wf_oos(wf_cash_eqs, None, wf_cash_labels, max_mdd_tr=36.0),
        "cme_futures_bil": _run_wf_oos(wf_fut_eqs, wf_fut_mcs, wf_fut_labels, max_mdd_tr=55.0),
    }

    boot_cash = stationary_block_bootstrap(champ_cash_open["rets"], n_sims=1000, mean_block=21, seed=42)
    boot_fut = stationary_block_bootstrap(champ_fut_open["rets"], n_sims=1000, mean_block=21, seed=43)
    boot_finra = stationary_block_bootstrap(champ_finra_open["rets"], n_sims=1000, mean_block=21, seed=44)

    trunc_audit = _run_prefix_truncation_gear3(tv_cash, tv_fut, tv_finra, champ_cash_open, champ_fut_open, champ_finra_open)
    assert trunc_audit["all_passed"], "Gear 3 prefix truncation causality check failed!"

    spy_99 = baselines["SPY_1x_BH"]["full_1999_2026"]
    okx_10 = baselines["OKX_Live_Basket_Sim"]["modern_2010_2026"]
    fut_99 = champ_fut_open["eras"]["full_1999_2026"]
    fut_15 = champ_fut_open["eras"]["overlap_2015_2026"]

    summary = _clean_json({
        "runtime_seconds": round(time.time() - t0, 2),
        "universe_start": str(cal[0].date()),
        "universe_end": str(cal[-1].date()),
        "bars": int(len(cal)),
        "parameter_count": 5,
        "universal_constants": UNIVERSAL_CONSTANTS,
        "selected_pre25_target_vol": {
            "v3_pareto_accel_1x": tv_cash,
            "v3_futures_finra": tv_fut,
            "v3_etf_finra": tv_finra,
        },
        "cme_futures_collateral_audit": cme_audit,
        "pareto_frontier_7pt_open10bp": frontier_rows,
        "ungated_margin_counterexample": ungated_counterexample,
        "baselines": baselines,
        "champions": {
            "v3_pareto_accel_1x_open10bp": _pack_public(champ_cash_open),
            "v3_pareto_accel_1x_close5bp": _pack_public(champ_cash_close),
            "v3_futures_finra_open10bp": _pack_public(champ_fut_open),
            "v3_futures_finra_close5bp": _pack_public(champ_fut_close),
            "v3_etf_finra_open10bp": _pack_public(champ_finra_open),
            "v3_etf_finra_close5bp": _pack_public(champ_finra_close),
        },
        "speed_ratios_vs_benchmarks": {
            "fut_open10bp_99_26_cagr_over_spy": round(fut_99["cagr_pct"] / max(spy_99["cagr_pct"], 0.1), 2),
            "fut_open10bp_15_26_cagr_over_okx10": round(fut_15["cagr_pct"] / max(okx_10["cagr_pct"], 0.1), 2),
        },
        "scurve_btc_maturation_stress_open10bp": scurve_stress,
        "counterfactuals_leave_winners_out_open10bp": counterfactuals,
        "anti_overfit_audits": {
            "cscv_pbo_cash_27": pbo_cash_27,
            "cscv_pbo_futures_27": pbo_fut_27,
            "cscv_pbo_finra_27": pbo_finra_27,
            "cscv_pbo_cash_108": pbo_cash_108,
            "cscv_pbo_futures_108": pbo_fut_108,
            "bootstrap_1000_cash": boot_cash,
            "bootstrap_1000_futures": boot_fut,
            "bootstrap_1000_finra": boot_finra,
            "walk_forward_oos_2005_2026": wf_oos,
        },
        "causality_prefix_truncation_check": trunc_audit,
    })
    if save_json:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _fmt(m: dict[str, Any] | None) -> str:
    if not m or not m.get("available", True):
        return "N/A"
    c, d, u, cal = m["cagr_pct"], m["mdd_pct"], m["max_underwater_cal_days"], m["calmar"]
    return f"{c:5.2f}%/{d:5.2f}%/{u:4d}d/C={cal:4.2f}"


def print_report(summary: dict[str, Any]) -> None:
    st, en, rt = summary["universe_start"], summary["universe_end"], summary["runtime_seconds"]
    sel = summary["selected_pre25_target_vol"]
    tv_c, tv_f, tv_m = sel["v3_pareto_accel_1x"], sel["v3_futures_finra"], sel["v3_etf_finra"]
    print(f"FP-v3 Gear 3 Pareto v2 | {st}..{en} | tv_cash={tv_c} tv_fut={tv_f} tv_finra={tv_m} | {rt}s")

    print("\n=== CHAMPIONS (T+1 Open 10bp vs Close 5bp) ===")
    for k in (
        "v3_pareto_accel_1x_open10bp", "v3_pareto_accel_1x_close5bp",
        "v3_futures_finra_open10bp", "v3_futures_finra_close5bp",
        "v3_etf_finra_open10bp", "v3_etf_finra_close5bp",
    ):
        g = summary["champions"][k]
        er = g["eras"]
        s99 = _fmt(er.get("full_1999_2026"))
        s10 = _fmt(er.get("modern_2010_2026"))
        s15 = _fmt(er.get("overlap_2015_2026"))
        sh = _fmt(er.get("2025_2026_BlindHoldout"))
        mc = g["mc_finra_total"]
        liq = g["min_finra_excess_liq_pct"]
        reb = g["rebal_per_year"]
        h15 = g["horizon_10x_2015"].get("median_yrs")
        d2 = g["dsr_n200"]["prob_true_skill"]
        d5 = g["dsr_n5000"]["prob_true_skill"]
        print(f"  {k:30s} | 99:{s99} | 10:{s10} | 15:{s15} | H:{sh} | 10x15={h15}y Reb={reb} MC={mc} Liq={liq}% DSR={d2}/{d5}")

    print("\n=== S-CURVE BTC MATURATION DRIFT HAIRCUT (T+1 Open 10bp) ===")
    for sk, sv in summary["scurve_btc_maturation_stress_open10bp"].items():
        b_c = sv["btc_1x_standalone_2015_2026"]["cagr_pct"]
        c_15 = sv["v3_pareto_accel_1x_open10bp"]["eras"]["overlap_2015_2026"]["cagr_pct"]
        f_15 = sv["v3_futures_finra_open10bp"]["eras"]["overlap_2015_2026"]["cagr_pct"]
        f_mc = sv["v3_futures_finra_open10bp"]["mc_finra_total"]
        print(f"  {sk:25s} | BTC_1x={b_c:5.2f}% | Accel1x_15={c_15:5.2f}% | FutFINRA_15={f_15:5.2f}% (MC={f_mc})")

    ao = summary["anti_overfit_audits"]
    pc27, pf27 = ao["cscv_pbo_cash_27"]["pbo_pct"], ao["cscv_pbo_futures_27"]["pbo_pct"]
    pc108, pf108 = ao["cscv_pbo_cash_108"]["pbo_pct"], ao["cscv_pbo_futures_108"]["pbo_pct"]
    pt = summary["causality_prefix_truncation_check"]["all_passed"]
    print(f"\n=== ANTI-OVERFIT: PBO27(Cash/Fut)={pc27}%/{pf27}% | PBO108={pc108}%/{pf108}% | PrefixTruncPASS={pt} ===")


def main() -> int:
    p = argparse.ArgumentParser(description="Run FP-v3 Gear 3 Pareto 10x Accelerator (v2).")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = p.parse_args()
    summary = run_v3_pareto_accelerator(save_json=not args.no_save, out_path=Path(args.out_json))
    print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
