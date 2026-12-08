"""First-principles Hyper-Compound Asset Universe & Carrier Engine (Tracks A, B, C)."""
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
from research.basket_legs.hidden_risks_10x_shield_study import (  # noqa: E402
    build_fortress_core_weights,
    compute_comprehensive_risk_metrics,
    compute_rolling_10x_horizon_stats,
)
from research.basket_legs.mdd30_optimizer import compute_vol  # noqa: E402
from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
    run_okx_benchmark,
)
from strategy.trend_vote import vote_target  # noqa: E402

NY = "America/New_York"
PUBLIC_ETF_DIR = ROOT / "data" / "public" / "etf"
NQ_FUT_PATH = ROOT / "data" / "public" / "futures_full" / "NQ=F-1d.feather"
BREADTH_PATH = ROOT / "data" / "public" / "breadth" / "qqq_constituent_breadth-1d.feather"
CONSTITUENTS_DIR = ROOT / "data" / "public" / "qqq_constituents"
BTC_4H_PATH = ROOT / "var" / "tmp" / "time_in_market" / "BTC_USDT_USDT-4h-futures.feather"
DEFAULT_OUT_PATH = DEFAULT_DATA_DIR / "fp_hyper_compound.json"

MAINT_FRAC_MAP: dict[str, float] = {
    "SOXL": 0.75, "TQQQ": 0.75, "TECL": 0.75, "TMF": 0.75, "SQQQ": 0.75, "SOXS": 0.75,
    "UGL": 0.50, "QLD": 0.50, "BTC_2x": 0.50,
    "QQQ": 0.25, "SOXX": 0.25, "XLK": 0.25, "GLD": 0.25, "TLT": 0.25,
    "XLE": 0.25, "DBC": 0.25, "SPY": 0.25, "SHY": 0.25, "BIL": 0.25, "BTC_1x": 0.25,
}
BTC_ACTIVE_START = pd.Timestamp("2015-01-02")
BTC_DATA_END = pd.Timestamp("2026-10-14")


def _clean_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and NaN/Inf into strict JSON types."""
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


def _normalize_ny_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV feather frame to NY trade day with tr_open/tr_low/tr_close."""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if "date" not in out.columns:
        tcol = next((c for c in ("timestamp", "datetime", "open_time") if c in out.columns), None)
        if tcol is None:
            raise ValueError("missing date/timestamp column")
        out = out.rename(columns={tcol: "date"})
    raw_dt = pd.to_datetime(out["date"])
    if raw_dt.dt.tz is not None:
        utc_dt = raw_dt.dt.tz_convert("UTC")
        if float((utc_dt.dt.hour == 0).mean()) > 0.90:
            out["day"] = utc_dt.dt.normalize().dt.tz_localize(None)
        else:
            out["day"] = raw_dt.dt.tz_convert(NY).dt.normalize().dt.tz_localize(None)
    else:
        out["day"] = raw_dt.dt.normalize()
    out = out.sort_values("date", kind="mergesort").drop_duplicates("day", keep="last").set_index("day").sort_index()
    close = pd.to_numeric(out["close"], errors="coerce").astype(float)
    adj = pd.to_numeric(out["adjclose"], errors="coerce").astype(float) if "adjclose" in out.columns else close
    factor = np.where(close > 0.0, adj / close, 1.0)
    res = pd.DataFrame(
        {
            "open": pd.to_numeric(out["open"], errors="coerce").astype(float),
            "high": pd.to_numeric(out["high"], errors="coerce").astype(float),
            "low": pd.to_numeric(out["low"], errors="coerce").astype(float),
            "close": close, "adjclose": adj,
            "tr_open": pd.to_numeric(out["open"], errors="coerce").astype(float) * factor,
            "tr_low": pd.to_numeric(out["low"], errors="coerce").astype(float) * factor,
            "tr_close": adj,
        },
        index=out.index,
    )
    res = res.dropna(subset=["open", "high", "low", "close", "tr_open", "tr_low", "tr_close"])
    return res[(res["open"] > 0.0) & (res["low"] > 0.0) & (res["close"] > 0.0)]


def causal_splice_lev_etf(
    real_df: pd.DataFrame,
    base_df: pd.DataFrame,
    irx_close: pd.Series,
    *,
    leverage: float,
    cal: pd.DatetimeIndex,
    ann_drag: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strictly prefix-causal pre-listing splice & trailing extension using fixed structural drag."""
    base_c = base_df["tr_close"].reindex(cal)
    base_o = base_df["tr_open"].reindex(cal)
    base_l = base_df["tr_low"].reindex(cal)
    base_h = (base_df["high"] * (base_df["tr_close"] / base_df["close"])).reindex(cal)
    irx_lag = irx_close.reindex(cal).ffill().bfill().fillna(2.0).clip(lower=0.0).shift(1).bfill().fillna(2.0) / 100.0
    gaps = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).to_numpy(dtype=float)

    real_r = real_df.reindex(cal) if not real_df.empty else pd.DataFrame(index=cal, columns=["tr_open", "tr_low", "tr_close"])
    first_valid = real_r["tr_close"].first_valid_index()
    split_pos = len(cal) if first_valid is None else int(cal.get_loc(first_valid))

    r_base = base_c.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    r_irx_step = (irx_lag.to_numpy(dtype=float) / 365.0) * gaps
    drag_step = (float(ann_drag) / 365.0) * gaps
    fin_mult = -(leverage - 1.0) if leverage > 0.0 else (abs(leverage) - 1.0)
    bo_r = (base_o / base_c).fillna(1.0).to_numpy(dtype=float)
    bl_r = (base_l / base_c).fillna(1.0).to_numpy(dtype=float)
    bh_r = (base_h / base_c).fillna(1.0).to_numpy(dtype=float)

    tr_c, tr_o, tr_l = np.empty(len(cal), dtype=float), np.empty(len(cal), dtype=float), np.empty(len(cal), dtype=float)
    if split_pos == len(cal):
        tr_c[0] = tr_o[0] = tr_l[0] = 100.0
        for i in range(1, len(cal)):
            rs = float(np.clip(leverage * r_base[i] + fin_mult * r_irx_step[i] - drag_step[i], -0.92, 3.0))
            tr_c[i] = tr_c[i - 1] * (1.0 + rs)
            tr_o[i] = tr_c[i] * float(np.clip(1.0 + leverage * (bo_r[i] - 1.0), 0.15, 3.0))
            tr_l[i] = tr_c[i] * float(np.clip(1.0 + leverage * ((bl_r[i] if leverage > 0.0 else bh_r[i]) - 1.0), 0.05, 1.0))
    else:
        rc_a, ro_a, rl_a = real_r["tr_close"].to_numpy(dtype=float), real_r["tr_open"].to_numpy(dtype=float), real_r["tr_low"].to_numpy(dtype=float)
        for i in range(split_pos, len(cal)):
            if np.isfinite(rc_a[i]) and rc_a[i] > 0.0:
                tr_c[i] = rc_a[i]
                tr_o[i] = ro_a[i] if np.isfinite(ro_a[i]) else rc_a[i]
                tr_l[i] = rl_a[i] if np.isfinite(rl_a[i]) else rc_a[i]
            else:
                rs = float(np.clip(leverage * r_base[i] + fin_mult * r_irx_step[i] - drag_step[i], -0.92, 3.0))
                tr_c[i] = tr_c[i - 1] * (1.0 + rs)
                tr_o[i] = tr_c[i] * float(np.clip(1.0 + leverage * (bo_r[i] - 1.0), 0.15, 3.0))
                tr_l[i] = tr_c[i] * float(np.clip(1.0 + leverage * ((bl_r[i] if leverage > 0.0 else bh_r[i]) - 1.0), 0.05, 1.0))
        cur_c = float(tr_c[split_pos])
        for i in range(split_pos - 1, -1, -1):
            rs = float(np.clip(leverage * r_base[i + 1] + fin_mult * r_irx_step[i + 1] - drag_step[i + 1], -0.92, 3.0))
            cur_c = cur_c / (1.0 + rs)
            tr_c[i] = cur_c
            tr_o[i] = cur_c * float(np.clip(1.0 + leverage * (bo_r[i] - 1.0), 0.15, 3.0))
            tr_l[i] = cur_c * float(np.clip(1.0 + leverage * ((bl_r[i] if leverage > 0.0 else bh_r[i]) - 1.0), 0.05, 1.0))

    spliced_df = pd.DataFrame(
        {"open": tr_o, "high": tr_c, "low": tr_l, "close": tr_c, "adjclose": tr_c, "tr_open": tr_o, "tr_low": tr_l, "tr_close": tr_c},
        index=cal,
    )
    info = {"real_start": str(first_valid.date()) if first_valid is not None else "synthetic_only", "real_bars": max(0, len(cal) - split_pos), "spliced_pre_bars": split_pos, "fixed_causal_drag_pct": round(float(ann_drag) * 100.0, 2)}
    return spliced_df, info


def load_btc_extended_utc(
    btc_1d_raw: pd.DataFrame,
    btc_4h_raw: pd.DataFrame | None,
    *,
    max_ext_date: pd.Timestamp = BTC_DATA_END,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build survivorship-free UTC daily BTC series from BTC-USD-1d extended by completed 4h UTC bars."""
    d1 = btc_1d_raw.copy()
    d1.columns = [str(c).strip().lower() for c in d1.columns]
    tc1 = "date" if "date" in d1.columns else next(c for c in ("timestamp", "datetime", "open_time") if c in d1.columns)
    d1["day"] = pd.to_datetime(d1[tc1], utc=True).dt.normalize().dt.tz_localize(None)
    d1 = d1.sort_values(tc1, kind="mergesort").drop_duplicates("day", keep="last").set_index("day").sort_index()
    for col in ("open", "high", "low", "close"):
        d1[col] = pd.to_numeric(d1[col], errors="coerce").astype(float)
    d1 = d1[["open", "high", "low", "close"]].dropna()
    d1 = d1[d1["close"] > 0.0]

    base_end = d1.index[-1]
    ext_bars = 0
    if btc_4h_raw is not None and not btc_4h_raw.empty and base_end < max_ext_date:
        d4 = btc_4h_raw.copy()
        d4.columns = [str(c).strip().lower() for c in d4.columns]
        tc4 = "date" if "date" in d4.columns else next(c for c in ("timestamp", "datetime", "open_time") if c in d4.columns)
        d4["dt"] = pd.to_datetime(d4[tc4], utc=True)
        d4 = d4.sort_values("dt", kind="mergesort").drop_duplicates("dt", keep="last")
        d4["day"] = d4["dt"].dt.normalize().dt.tz_localize(None)
        for col in ("open", "high", "low", "close"):
            d4[col] = pd.to_numeric(d4[col], errors="coerce").astype(float)
        grp = d4.groupby("day", sort=True).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), cnt=("close", "size"))
        grp = grp[grp["cnt"] == 6][["open", "high", "low", "close"]]
        if base_end in grp.index:
            a4, a1 = float(grp.at[base_end, "close"]), float(d1.at[base_end, "close"])
            ext_sub = grp.loc[(grp.index > base_end) & (grp.index <= max_ext_date)].copy()
            if not ext_sub.empty and a4 > 0.0 and a1 > 0.0:
                d1 = pd.concat([d1, ext_sub * (a1 / a4)], axis=0)
                d1 = d1[~d1.index.duplicated(keep="first")].sort_index()
                ext_bars = int(len(ext_sub))
    return d1, {"btc_1d_start": str(d1.index[0].date()), "btc_1d_raw_end": str(base_end.date()), "btc_4h_extended_bars": ext_bars, "btc_final_end": str(d1.index[-1].date()), "total_btc_utc_days": int(len(d1))}


def align_btc_carriers_to_us_cal(
    btc_utc: pd.DataFrame,
    irx_close: pd.Series,
    cal: pd.DatetimeIndex,
    *,
    ibit_fee: float = 0.0025,
    bitx_er: float = 0.0185,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map UTC BTC daily bars to US equity calendar (capturing weekend lows) for BTC_1x & BTC_2x."""
    c_utc, o_utc, l_utc = btc_utc["close"], btc_utc["open"], btc_utc["low"]
    btc_start, btc_end = btc_utc.index[0], btc_utc.index[-1]
    irx_lag = irx_close.reindex(cal).ffill().bfill().fillna(2.0).clip(lower=0.0).shift(1).bfill().fillna(2.0) / 100.0
    gaps = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).to_numpy(dtype=float)

    n = len(cal)
    o1, l1, c1 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    o2, l2, c2 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    prev_c_raw = prev_c1 = prev_c2 = np.nan
    utc_vals = btc_utc.index

    for i, day in enumerate(cal):
        if day < btc_start or day > btc_end or day not in c_utc.index:
            continue
        raw_c, raw_o = float(c_utc.at[day]), float(o_utc.at[day])
        if i > 0:
            span_mask = (utc_vals > cal[i - 1]) & (utc_vals <= day)
            span_low = float(l_utc.loc[span_mask].min()) if np.any(span_mask) else float(l_utc.at[day])
        else:
            span_low = float(l_utc.at[day])
        if np.isnan(prev_c_raw):
            c1[i] = c2[i] = 100.0
            o1[i] = 100.0 * (raw_o / raw_c)
            l1[i] = min(o1[i], c1[i], 100.0 * (span_low / raw_c))
            o2[i] = 100.0 * max(0.20, 1.0 + 2.0 * (raw_o / raw_c - 1.0))
            l2[i] = min(o2[i], c2[i], 100.0 * max(0.05, 1.0 + 2.0 * (span_low / raw_c - 1.0)))
        else:
            r_btc, gap_yr = raw_c / prev_c_raw - 1.0, gaps[i] / 365.0
            r1 = max(-0.95, r_btc - ibit_fee * gap_yr)
            r2 = max(-0.95, 2.0 * r_btc - (float(irx_lag.iloc[i]) + bitx_er) * gap_yr)
            c1[i], c2[i] = prev_c1 * (1.0 + r1), prev_c2 * (1.0 + r2)
            o1[i] = c1[i] * (raw_o / raw_c)
            l1[i] = min(o1[i], c1[i], prev_c1 * max(0.05, span_low / prev_c_raw))
            o2[i] = c2[i] * float(np.clip(1.0 + 2.0 * (raw_o / raw_c - 1.0), 0.10, 3.0))
            l2[i] = min(o2[i], c2[i], prev_c2 * float(np.clip(1.0 + 2.0 * (span_low / prev_c_raw - 1.0), 0.04, 1.0)))
        prev_c_raw, prev_c1, prev_c2 = raw_c, c1[i], c2[i]

    def _pack(oa: np.ndarray, la: np.ndarray, ca: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({"open": oa, "high": ca, "low": la, "close": ca, "adjclose": ca, "tr_open": oa, "tr_low": la, "tr_close": ca}, index=cal)

    return _pack(o1, l1, c1), _pack(o2, l2, c2)


def simulate_finra_portfolio(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    *,
    irx_close: pd.Series,
    margin_spread: float = 0.0125,
    max_gross_lev: float = 1.0,
    band_down_pp: float = 0.08,
    band_up_pp: float = 0.14,
    fee_bps: float = 5.0,
    btc_fee_bps: float = 10.0,
    exec_mode: str = "close",
    overlay_df: pd.DataFrame | None = None,
    overlay_dd_cap: float = 0.08,
    mm_cap: float | None = None,
    maint_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Strictly causal FINRA Rule 4210 portfolio simulator with IBKR Pro daily margin interest."""
    if exec_mode not in {"open", "close"}:
        raise ValueError(f"exec_mode must be open or close, got {exec_mode}")

    assets = list(weights_df.columns)
    if overlay_df is not None:
        for c in overlay_df.columns:
            if c not in assets:
                assets.append(c)
    cal = weights_df.index
    nd, na = len(cal), len(assets)
    mmap = MAINT_FRAC_MAP if maint_map is None else maint_map
    maint_arr = np.asarray([float(mmap.get(a, 0.25)) for a in assets], dtype=float)
    fee_arr = np.asarray([(float(btc_fee_bps) if a.startswith("BTC_") else float(fee_bps)) * 1e-4 for a in assets], dtype=float)
    cash_fee_r = float(fee_bps) * 1e-4

    tr_field = "tr_open" if exec_mode == "open" else "tr_close"
    px_tr = np.column_stack([asset_dfs[a][tr_field].reindex(cal).to_numpy(dtype=float) for a in assets])
    px_lo = np.column_stack([asset_dfs[a]["tr_low"].reindex(cal).to_numpy(dtype=float) for a in assets])
    px_cl = np.column_stack([asset_dfs[a]["tr_close"].reindex(cal).to_numpy(dtype=float) for a in assets])
    s_tr = cash_df[tr_field].reindex(cal).to_numpy(dtype=float)
    s_lo = cash_df["tr_low"].reindex(cal).to_numpy(dtype=float)
    s_cl = cash_df["tr_close"].reindex(cal).to_numpy(dtype=float)

    w_base = np.maximum(np.nan_to_num(weights_df.reindex(columns=assets, fill_value=0.0).to_numpy(dtype=float), nan=0.0), 0.0)
    w_ov = np.maximum(np.nan_to_num(overlay_df.reindex(index=cal, columns=assets, fill_value=0.0).to_numpy(dtype=float), nan=0.0), 0.0) if overlay_df is not None else np.zeros_like(w_base)

    irx_rate = (irx_close.reindex(cal).ffill().bfill().fillna(2.0).clip(lower=0.0).shift(1).bfill().fillna(2.0) / 100.0 + float(margin_spread)).clip(lower=0.0).to_numpy(dtype=float)
    gaps = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).to_numpy(dtype=float)
    day_strs = [str(d.date()) for d in cal]

    b_dn, b_up, max_lev = float(band_down_pp), float(band_up_pp), float(max_gross_lev)
    cash, shares, s_sh, last_valid_px = 1.0, np.zeros(na, dtype=float), 0.0, np.ones(na, dtype=float)
    eq_arr, eff_w_arr = np.ones(nd, dtype=float), np.zeros((nd, na), dtype=float)
    gross_arr, borrowed_arr = np.zeros(nd, dtype=float), np.zeros(nd, dtype=float)
    mc_finra_days: list[str] = []
    mc_finra_idx: list[int] = []
    hwm, cum_interest, cum_fees, rebal_days, min_excess_liq_pct = 1.0, 0.0, 0.0, 0, 1.0

    for i in range(nd):
        for j in range(na):
            if np.isfinite(px_cl[i, j]) and px_cl[i, j] > 0.0:
                last_valid_px[j] = px_cl[i, j]
        p_row = np.where(np.isfinite(px_tr[i]) & (px_tr[i] > 0.0), px_tr[i], last_valid_px)
        p_lo = np.where(np.isfinite(px_lo[i]) & (px_lo[i] > 0.0), px_lo[i], last_valid_px)
        p_cl = np.where(np.isfinite(px_cl[i]) & (px_cl[i] > 0.0), px_cl[i], last_valid_px)

        if i == 0:
            dd_lag = 0.0
        else:
            if eq_arr[i - 1] > hwm:
                hwm = float(eq_arr[i - 1])
            dd_lag = max(0.0, 1.0 - float(eq_arr[i - 1]) / max(hwm, 1e-12))

        w_row, ov_row = w_base[i].copy(), w_ov[i]
        if np.any(ov_row > 0.0) and dd_lag < float(overlay_dd_cap):
            if mm_cap is not None:
                headroom = max(0.0, float(mm_cap) - float(np.sum(w_row * maint_arr)))
                ov_mm = float(np.sum(ov_row * maint_arr))
                w_row = w_row + (ov_row * (headroom / ov_mm) if (ov_mm > headroom and ov_mm > 1e-12) else ov_row)
            else:
                w_row = w_row + ov_row

        nan_mask = ~np.isfinite(px_tr[i])
        if np.any(nan_mask):
            w_row[nan_mask] = 0.0
        tot_w = float(np.sum(w_row))
        if tot_w > max_lev:
            w_row = w_row * (max_lev / tot_w)
        eff_w_arr[i] = w_row

        sp_tr, sp_lo, sp_cl = float(s_tr[i]), float(s_lo[i]), float(s_cl[i])
        cur_mv = shares * p_row
        eq_trade = cash + float(np.sum(cur_mv)) + s_sh * sp_tr

        mask = np.zeros(na, dtype=bool)
        need = False
        for j in range(na):
            tj = float(w_row[j])
            if tj <= 1e-9:
                if shares[j] > 0.0:
                    mask[j], need = True, True
            else:
                cw = float(cur_mv[j] / eq_trade) if eq_trade > 0.0 else 0.0
                if (cw > tj and (cw - tj) > b_dn) or (tj > cw and (tj - cw) > b_up) or shares[j] == 0.0:
                    mask[j], need = True, True

        if need:
            rebal_days += 1
            pos_eq = max(eq_trade, 0.0)
            buys: list[tuple[int, float]] = []
            for j in range(na):
                if not mask[j]:
                    continue
                dj = float(w_row[j]) * pos_eq - float(cur_mv[j])
                if dj < -1e-12:
                    sa = min(-dj, float(cur_mv[j]))
                    fee = sa * fee_arr[j]
                    cash += sa - fee
                    cum_fees += fee
                    shares[j] = 0.0 if (sa >= float(cur_mv[j]) - 1e-12 or p_row[j] <= 0.0) else max(0.0, shares[j] - sa / float(p_row[j]))
                elif dj > 1e-12 and p_row[j] > 0.0:
                    buys.append((j, dj))

            if buys:
                if max_lev <= 1.0 + 1e-12:
                    avail = cash + s_sh * sp_tr * (1.0 - cash_fee_r)
                    nc = sum(x * (1.0 + fee_arr[j]) for j, x in buys)
                    sc = min(1.0, max(0.0, avail) / nc) if nc > 0.0 else 1.0
                else:
                    sc = 1.0
                for j, dj in buys:
                    ba = dj * sc
                    if ba <= 1e-12:
                        continue
                    fee = ba * fee_arr[j]
                    cash -= ba + fee
                    cum_fees += fee
                    shares[j] += ba / float(p_row[j])

        risk_after = float(np.sum(shares * p_row))
        cash_target, cur_cash_etf = max(0.0, eq_trade - risk_after), s_sh * sp_tr
        if cash_target <= 1e-12 and s_sh > 0.0:
            fee_s = cur_cash_etf * cash_fee_r
            cash += cur_cash_etf - fee_s
            cum_fees += fee_s
            s_sh = 0.0
        elif cash < -1e-12 and s_sh > 0.0 and sp_tr > 0.0:
            sell_to_zero = -cash / max(1.0 - cash_fee_r, 1e-9)
            sell_to_tgt = max(0.0, cur_cash_etf - cash_target) if (need or abs(cash_target - cur_cash_etf) > 0.02 * max(eq_trade, 1e-9)) else 0.0
            sell_c = min(cur_cash_etf, max(sell_to_zero, sell_to_tgt))
            if sell_c > 1e-12:
                fee_s = sell_c * cash_fee_r
                cash += sell_c - fee_s
                cum_fees += fee_s
                s_sh = 0.0 if sell_c >= cur_cash_etf - 1e-12 else max(0.0, s_sh - sell_c / sp_tr)
        elif cash_target > 1e-12 and sp_tr > 0.0 and (need or (s_sh == 0.0 and cash_target > 0.02 * max(eq_trade, 1e-9)) or abs(cash_target - cur_cash_etf) > 0.02 * max(eq_trade, 1e-9)):
            dc = cash_target - cur_cash_etf
            if dc > 1e-12:
                bc = min(dc, max(0.0, cash / (1.0 + cash_fee_r)))
                if bc > 1e-12:
                    fee_s = bc * cash_fee_r
                    cash -= bc + fee_s
                    cum_fees += fee_s
                    s_sh += bc / sp_tr
            elif dc < -1e-12:
                sell_c = min(-dc, cur_cash_etf)
                if sell_c > 1e-12:
                    fee_s = sell_c * cash_fee_r
                    cash += sell_c - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0 if sell_c >= cur_cash_etf - 1e-12 else max(0.0, s_sh - sell_c / sp_tr)

        if abs(cash) < 1e-12:
            cash = 0.0
        borrowed = max(0.0, -cash)

        if borrowed > 0.0:
            mv_risk_lo = shares * p_lo
            eq_lo = cash + float(np.sum(mv_risk_lo)) + s_sh * sp_lo
            mm_req_lo = float(np.sum(mv_risk_lo * maint_arr)) + s_sh * sp_lo * 0.25
            ex_liq_pct = (eq_lo - mm_req_lo) / max(eq_lo, 1e-9)
            if ex_liq_pct < min_excess_liq_pct:
                min_excess_liq_pct = ex_liq_pct
            if eq_lo < mm_req_lo or eq_lo <= 0.0:
                mc_finra_days.append(day_strs[i])
                mc_finra_idx.append(i)
            interest = borrowed * (irx_rate[i] / 365.0) * gaps[i]
            cash -= interest
            cum_interest += interest

        mv_close = float(np.sum(shares * p_cl)) + s_sh * sp_cl
        eq_close = cash + mv_close
        eq_arr[i] = eq_close
        if eq_close > 0.0:
            gross_arr[i] = float(np.sum(shares * p_cl)) / eq_close
            borrowed_arr[i] = borrowed / eq_close

    return {
        "equity": pd.Series(eq_arr, index=cal, name="equity"),
        "equity_arr": eq_arr,
        "effective_weights": pd.DataFrame(eff_w_arr, index=cal, columns=assets),
        "rebal_per_year": round(rebal_days / max((cal[-1] - cal[0]).days / 365.25, 1e-9), 1),
        "avg_gross_expo": round(float(np.mean(gross_arr)), 3),
        "max_gross_expo": round(float(np.max(gross_arr)), 3),
        "max_borrowed_ratio": round(float(np.max(borrowed_arr)), 3),
        "cum_interest": round(cum_interest, 4),
        "cum_fees": round(cum_fees, 4),
        "mc_finra_total": len(mc_finra_days),
        "mc_finra_pre25": sum(1 for d in mc_finra_days if d <= "2024-12-31"),
        "mc_finra_holdout": sum(1 for d in mc_finra_days if d >= "2025-01-01"),
        "mc_finra_days": mc_finra_days[:25],
        "mc_finra_idx": mc_finra_idx,
        "min_finra_excess_liq_pct": round(min_excess_liq_pct * 100.0, 2),
    }


def compute_fast_trend_profile(close_s: pd.Series, vts_s: pd.Series, *, ext_thresh: float = 1.32, ratchet_dd: float = 0.08, use_sma200_anchor: bool = True) -> dict[str, np.ndarray]:
    """Causal multi-scale trend + V-reignition + parabolic profit-ratchet profile."""
    e21_s, e55_s, e100_s = close_s.ewm(span=21, adjust=False).mean(), close_s.ewm(span=55, adjust=False).mean(), close_s.ewm(span=100, adjust=False).mean()
    slow_ma = close_s.rolling(200).mean() if use_sma200_anchor else e100_s
    na = slow_ma.isna().to_numpy(dtype=bool)
    ret5, ret10, ret20, ret60 = (close_s.pct_change(k, fill_method=None).fillna(0.0).to_numpy(dtype=float) for k in (5, 10, 20, 60))
    hi20 = close_s.rolling(20).max().to_numpy(dtype=float)
    c_a, e21, e55, e100, s_ma = close_s.to_numpy(dtype=float), e21_s.to_numpy(dtype=float), e55_s.to_numpy(dtype=float), e100_s.to_numpy(dtype=float), slow_ma.to_numpy(dtype=float)
    vts_a = vts_s.reindex(close_s.index).ffill().fillna(1.0).to_numpy(dtype=float)

    strong_up = (~na) & (c_a > e55) & (e21 > e55)
    fast_reig = (~na) & (c_a > e21) & (ret20 > 0.025) & (vts_a < 1.00)
    sec_ok = (~na) & ((c_a > s_ma * 0.97) | strong_up)
    deep_bear = (~na) & (c_a < e55) & (e21 < e55) & (ret60 < -0.04)

    t_mult = np.where(na | deep_bear, 0.0, np.where(strong_up & sec_ok, 1.0, np.where(fast_reig, 0.70, np.where(c_a > e55, 0.30, 0.0))))
    ext = np.where(e100 > 0.0, c_a / np.where(e100 > 0.0, e100, 1.0), 1.0)
    dd20 = np.where(hi20 > 0.0, c_a / np.where(hi20 > 0.0, hi20, 1.0) - 1.0, 0.0)
    t_mult = np.where((ext > float(ext_thresh)) & ((c_a < e21) | (dd20 < -float(ratchet_dd))), t_mult * 0.40, t_mult)

    rv12, rv20 = compute_vol(close_s, "rv12").fillna(0.35).to_numpy(dtype=float), compute_vol(close_s, "rv20").fillna(0.35).to_numpy(dtype=float)
    score = np.where(t_mult > 0.0, ret20 / np.maximum(rv20, 0.12) + 0.85 * ret60 / np.maximum(rv20, 0.12), -1e9)
    return {"t_mult": t_mult, "rv12": rv12, "rv20": rv20, "ret5": ret5, "ret10": ret10, "ret20": ret20, "ret60": ret60, "score": score, "strong_up": strong_up, "deep_bear": deep_bear, "below21_55": (c_a < e21) & (e21 < e55), "above200": (~na) & (c_a > s_ma)}


def prepare_universe_from_raw(
    raw_us: dict[str, pd.DataFrame],
    btc_1d_raw: pd.DataFrame,
    btc_4h_raw: pd.DataFrame | None,
    dgs2_raw: pd.DataFrame,
    dgs10_raw: pd.DataFrame,
    *,
    sqqq_real_raw: pd.DataFrame | None = None,
    bitx_er: float = 0.0185,
) -> dict[str, Any]:
    """Construct unified zero-lookahead 2006-2026 market state from raw DataFrames."""
    core_1x = ["QQQ", "SOXX", "XLK", "SPY", "TLT", "GLD", "XLE", "DBC", "SHY"]
    cal = raw_us["QQQ"].index
    for sym in core_1x[1:] + ["QLD", "PSQ"]:
        cal = cal.intersection(raw_us[sym].index)
    cal = cal.sort_values()

    irx_c = raw_us["IRX"]["close"]
    soxl_s, _ = causal_splice_lev_etf(raw_us["SOXL"], raw_us["SOXX"], irx_c, leverage=3.0, cal=cal, ann_drag=0.0095)
    tqqq_s, _ = causal_splice_lev_etf(raw_us["TQQQ"], raw_us["QQQ"], irx_c, leverage=3.0, cal=cal, ann_drag=0.0088)
    tecl_s, _ = causal_splice_lev_etf(raw_us["TECL"], raw_us["XLK"], irx_c, leverage=3.0, cal=cal, ann_drag=0.0095)
    tmf_s, _ = causal_splice_lev_etf(raw_us["TMF"], raw_us["TLT"], irx_c, leverage=3.0, cal=cal, ann_drag=0.0095)
    ugl_s, _ = causal_splice_lev_etf(raw_us["UGL"], raw_us["GLD"], irx_c, leverage=2.0, cal=cal, ann_drag=0.0095)
    if sqqq_real_raw is not None:
        sqqq_s, sqqq_info = causal_splice_lev_etf(sqqq_real_raw, raw_us["QQQ"], irx_c, leverage=-3.0, cal=cal, ann_drag=0.0095)
        sqqq_info["source"] = "real_spliced"
    else:
        sqqq_s, sqqq_info = causal_splice_lev_etf(pd.DataFrame(columns=["tr_open", "tr_low", "tr_close"]), raw_us["QQQ"], irx_c, leverage=-3.0, cal=cal, ann_drag=0.0095)
        sqqq_info["source"] = "calibrated_from_QQQ_IRX"

    bil_c, shy_c = raw_us["BIL"].reindex(cal).ffill(), raw_us["SHY"].reindex(cal)
    cash_s = bil_c.copy()
    na_b = cash_s["tr_close"].isna()
    for col in cash_s.columns:
        cash_s.loc[na_b, col] = shy_c.loc[na_b, col]

    def _fred_df(df_f: pd.DataFrame, val_col: str) -> pd.Series:
        tmp = df_f.copy()
        vcol = val_col if val_col in tmp.columns else tmp.columns[1]
        tmp["day"] = pd.to_datetime(tmp[tmp.columns[0]])
        tmp["val"] = pd.to_numeric(tmp[vcol], errors="coerce")
        s = tmp.dropna(subset=["val"]).drop_duplicates("day", keep="last").set_index("day")["val"].sort_index()
        return s.reindex(cal.union(s.index).sort_values()).ffill().reindex(cal).shift(1)

    d2, d10 = _fred_df(dgs2_raw, "DGS2"), _fred_df(dgs10_raw, "DGS10")
    vts_s = (raw_us["VIX"]["close"] / raw_us["VIX3M"]["close"]).reindex(cal).ffill()

    btc_utc, btc_audit = load_btc_extended_utc(btc_1d_raw, btc_4h_raw, max_ext_date=BTC_DATA_END)
    btc_1x_df, btc_2x_df = align_btc_carriers_to_us_cal(btc_utc, irx_c, cal, ibit_fee=0.0025, bitx_er=bitx_er)
    vts_utc = vts_s.reindex(btc_utc.index).ffill().fillna(1.0)
    btc_prof_utc = compute_fast_trend_profile(btc_utc["close"], vts_utc, ext_thresh=1.55, ratchet_dd=0.14, use_sma200_anchor=False)
    btc_prof_us: dict[str, np.ndarray] = {}
    for k, arr in btc_prof_utc.items():
        ser = pd.Series(arr, index=btc_utc.index).reindex(cal)
        btc_prof_us[k] = ser.eq(True).to_numpy(dtype=bool) if arr.dtype == bool else ser.fillna(-1e9 if k == "score" else (0.65 if k.startswith("rv") else 0.0)).to_numpy(dtype=float)

    sig_end_dt = pd.Timestamp("2026-10-12") if (btc_4h_raw is not None) else pd.Timestamp("2026-08-12")
    btc_active = (cal >= BTC_ACTIVE_START) & (cal <= sig_end_dt) & btc_1x_df["tr_close"].notna().to_numpy(dtype=bool)

    asset_dfs: dict[str, pd.DataFrame] = {
        "SOXL": soxl_s, "TQQQ": tqqq_s, "TECL": tecl_s, "TMF": tmf_s, "UGL": ugl_s, "SQQQ": sqqq_s,
        "QQQ": raw_us["QQQ"].reindex(cal), "SOXX": raw_us["SOXX"].reindex(cal), "XLK": raw_us["XLK"].reindex(cal),
        "GLD": raw_us["GLD"].reindex(cal), "TLT": raw_us["TLT"].reindex(cal), "XLE": raw_us["XLE"].reindex(cal),
        "BTC_1x": btc_1x_df, "BTC_2x": btc_2x_df,
    }
    s_tr, q_tr, k_tr = asset_dfs["SOXX"]["tr_close"], asset_dfs["QQQ"]["tr_close"], asset_dfs["XLK"]["tr_close"]
    g_tr, t_tr, x_tr = asset_dfs["GLD"]["tr_close"], asset_dfs["TLT"]["tr_close"], asset_dfs["XLE"]["tr_close"]

    d2_105, d10_60, d10_20 = (d2 - d2.shift(105)) * 100.0, (d10 - d10.shift(60)) * 100.0, (d10 - d10.shift(20)) * 100.0
    rate_hike = (d2_105 > 55.0).fillna(False).to_numpy(dtype=bool)
    vts_a = vts_s.fillna(1.0).to_numpy(dtype=float)
    tmf_brake = ((d2_105 > 25.0).fillna(False) | (d10_60 > 30.0).fillna(False) | (d10_20 > 20.0).fillna(False) | ((t_tr.pct_change(10, fill_method=None) < -0.05) & (vts_s > 1.02)).fillna(False)).to_numpy(dtype=bool)
    rs_sq = s_tr / q_tr

    return {
        "cal": cal, "asset_dfs": asset_dfs, "cash_df": cash_s, "irx_close": irx_c,
        "d2": d2, "d10": d10, "vts_s": vts_s, "vts_a": vts_a,
        "rate_hike": rate_hike, "eq_brake": rate_hike | (vts_a > 1.05), "btc_brake": vts_a > 1.18, "tmf_brake": tmf_brake,
        "rs_strong": (rs_sq > rs_sq.rolling(60).mean()).fillna(False).to_numpy(dtype=bool),
        "us_profs": {
            "SOXX": compute_fast_trend_profile(s_tr, vts_s, ext_thresh=1.30, ratchet_dd=0.08, use_sma200_anchor=True),
            "QQQ": compute_fast_trend_profile(q_tr, vts_s, ext_thresh=1.24, ratchet_dd=0.07, use_sma200_anchor=True),
            "XLK": compute_fast_trend_profile(k_tr, vts_s, ext_thresh=1.26, ratchet_dd=0.07, use_sma200_anchor=True),
            "XLE": compute_fast_trend_profile(x_tr, vts_s, ext_thresh=1.28, ratchet_dd=0.08, use_sma200_anchor=True),
        },
        "btc_prof": btc_prof_us, "btc_active": btc_active,
        "gld_conv": {"rv": compute_vol(g_tr, "rv20").fillna(0.20).to_numpy(dtype=float), "v5": vote_target(g_tr).fillna(0.0).to_numpy(dtype=float), "crash": ((g_tr.pct_change(10, fill_method=None) < -0.05) & (vts_s > 1.02)).fillna(False).to_numpy(dtype=bool)},
        "tlt_conv": {"rv": compute_vol(t_tr, "rv20").fillna(0.18).to_numpy(dtype=float), "v5": vote_target(t_tr).fillna(0.0).to_numpy(dtype=float), "na": t_tr.rolling(200).mean().isna().to_numpy(dtype=bool)},
        "btc_audit": btc_audit, "sqqq_info": sqqq_info,
    }


def load_raw_datasets(data_dir: Path, public_etf_dir: Path = PUBLIC_ETF_DIR, btc_4h_path: Path = BTC_4H_PATH, cutoff: pd.Timestamp | None = None) -> dict[str, Any]:
    """Load local cached datasets and optionally truncate all raw inputs at `cutoff`."""
    syms = ["QQQ", "SOXX", "XLK", "SPY", "TLT", "GLD", "XLE", "DBC", "SHY", "BIL", "IRX", "VIX", "VIX3M", "SOXL", "SOXS", "TQQQ", "TECL", "TMF", "UGL", "PSQ", "QLD"]
    raw_us: dict[str, pd.DataFrame] = {}
    for sym in syms:
        df = load_tr_daily(data_dir / f"{sym}-1d-tr.feather")
        raw_us[sym] = df.loc[df.index <= cutoff] if cutoff is not None else df

    sqqq_real_raw: pd.DataFrame | None = None
    sq_tr, sq_pub = data_dir / "SQQQ-1d-tr.feather", public_etf_dir / "SQQQ-1d.feather"
    if sq_tr.exists():
        sqqq_real_raw = load_tr_daily(sq_tr)
    elif sq_pub.exists():
        sqqq_real_raw = _normalize_ny_df(pd.read_feather(sq_pub))
    if sqqq_real_raw is not None and cutoff is not None:
        sqqq_real_raw = sqqq_real_raw.loc[sqqq_real_raw.index <= cutoff]

    btc_1d_raw = pd.read_feather(public_etf_dir / "BTC-USD-1d.feather")
    if cutoff is not None:
        tc1 = "date" if "date" in btc_1d_raw.columns else next(c for c in ("timestamp", "datetime", "open_time") if c in btc_1d_raw.columns)
        btc_1d_raw = btc_1d_raw.loc[pd.to_datetime(btc_1d_raw[tc1], utc=True).dt.normalize().dt.tz_localize(None) <= cutoff].copy()

    btc_4h_raw: pd.DataFrame | None = None
    if btc_4h_path.exists():
        btc_4h_raw = pd.read_feather(btc_4h_path)
        if cutoff is not None:
            tc4 = "date" if "date" in btc_4h_raw.columns else next(c for c in ("timestamp", "datetime", "open_time") if c in btc_4h_raw.columns)
            btc_4h_raw = btc_4h_raw.loc[pd.to_datetime(btc_4h_raw[tc4], utc=True).dt.normalize().dt.tz_localize(None) <= cutoff].copy()

    dgs2_raw, dgs10_raw = pd.read_csv(data_dir / "DGS2.csv"), pd.read_csv(data_dir / "DGS10.csv")
    if cutoff is not None:
        dgs2_raw = dgs2_raw.loc[pd.to_datetime(dgs2_raw.iloc[:, 0]) <= cutoff].copy()
        dgs10_raw = dgs10_raw.loc[pd.to_datetime(dgs10_raw.iloc[:, 0]) <= cutoff].copy()
    return {"raw_us": raw_us, "sqqq_real_raw": sqqq_real_raw, "btc_1d_raw": btc_1d_raw, "btc_4h_raw": btc_4h_raw, "dgs2_raw": dgs2_raw, "dgs10_raw": dgs10_raw}


def build_track_a_weights(state: dict[str, Any], params: dict[str, Any], *, shift_one: bool = False) -> pd.DataFrame:
    """Build strictly causal 1.0x zero-borrowing Cross-Market Orthogonal Supercycle weights."""
    cal = state["cal"]
    n = len(cal)
    eq_br, btc_br, tmf_br, rs_strong, vts_a = state["eq_brake"], state["btc_brake"], state["tmf_brake"], state["rs_strong"], state["vts_a"]
    tv_soxl, tv_tech, tv_btc = float(params.get("tv_soxl", 0.95)), float(params.get("tv_tech", 0.65)), float(params.get("tv_btc", 0.90))
    cap_btc, btc_mode = float(params.get("cap_btc", 2.0)), str(params.get("btc_mode", "bitx_2x"))
    btc_lead_share, btc_trail_share = float(params.get("btc_lead_share", 0.60)), float(params.get("btc_trail_share", 0.35))
    btc_rv_gate, xle_cap, sqqq_w = float(params.get("btc_rv_gate", 0.85)), float(params.get("xle_cap", 0.55)), float(params.get("sqqq_w", 0.30))

    p_s, p_q, p_k, p_x, p_b = state["us_profs"]["SOXX"], state["us_profs"]["QQQ"], state["us_profs"]["XLK"], state["us_profs"]["XLE"], state["btc_prof"]
    tm_s, tm_q, tm_k, tm_x, tm_b = p_s["t_mult"], p_q["t_mult"], p_k["t_mult"], p_x["t_mult"], p_b["t_mult"]

    w_soxl_leg = np.clip(np.where(~eq_br, (tv_soxl / np.maximum(p_s["rv20"], 0.10)) * tm_s * np.where(rs_strong, 1.0, 0.60), 0.0), 0.0, 2.9) / 3.0
    w_tqqq_leg = np.clip(np.where(~eq_br, (tv_tech / np.maximum(p_q["rv12"], 0.08)) * tm_q, 0.0), 0.0, 3.0) / 3.0
    w_tecl_leg = np.clip(np.where(~eq_br, (tv_tech / np.maximum(p_k["rv12"], 0.08)) * tm_k, 0.0), 0.0, 3.0) / 3.0

    sc_s = np.where((~eq_br) & (tm_s > 0.0), p_s["score"], -1e9)
    sc_q = np.where((~eq_br) & (tm_q > 0.0), p_q["score"], -1e9)
    sc_k = np.where((~eq_br) & (tm_k > 0.0), p_k["score"], -1e9)
    tech_scores = np.vstack([sc_s, sc_q, sc_k])
    tech_ord = np.argsort(-tech_scores, axis=0)
    ar = np.arange(n)
    tech_share = np.zeros((3, n), dtype=float)
    tech_share[tech_ord[0], ar], tech_share[tech_ord[1], ar], tech_share[tech_ord[2], ar] = 0.58, 0.27, 0.15
    tech_share *= np.vstack([(w_soxl_leg > 1e-6).astype(float), (w_tqqq_leg > 1e-6).astype(float), (w_tecl_leg > 1e-6).astype(float)])
    ts_sum = tech_share.sum(axis=0)
    tech_share = np.where(ts_sum > 1e-9, tech_share / np.maximum(ts_sum, 1e-9), 0.0)

    w_soxl_t, w_tqqq_t, w_tecl_t = w_soxl_leg * tech_share[0], w_tqqq_leg * tech_share[1], w_tecl_leg * tech_share[2]
    tot_tech, sc_tech_max = w_soxl_t + w_tqqq_t + w_tecl_t, np.max(tech_scores, axis=0)

    btc_ok = state["btc_active"] & (~btc_br) & (tm_b > 0.0)
    if btc_mode == "none":
        des_btc_beta = np.zeros(n, dtype=float)
    elif btc_mode == "1x_only":
        des_btc_beta = np.where(btc_ok, np.clip((tv_btc / np.maximum(p_b["rv20"], 0.15)) * tm_b, 0.0, 1.0), 0.0)
    else:
        raw_b = np.where(p_b["rv20"] > btc_rv_gate, np.minimum(np.clip((tv_btc / np.maximum(p_b["rv20"], 0.15)) * tm_b, 0.0, cap_btc), 1.0), np.clip((tv_btc / np.maximum(p_b["rv20"], 0.15)) * tm_b, 0.0, cap_btc))
        des_btc_beta = np.where(btc_ok, raw_b, 0.0)

    sc_btc = np.where(btc_ok & (des_btc_beta > 1e-6), p_b["score"], -1e9)
    tech_on, btc_on = tot_tech > 1e-6, sc_btc > -1e8
    btc_budget = np.where(~btc_on, 0.0, np.where(~tech_on, 0.90, np.where(sc_btc > sc_tech_max, btc_lead_share, btc_trail_share)))
    tech_scale = np.where(tot_tech > (1.0 - btc_budget), (1.0 - btc_budget) / np.maximum(tot_tech, 1e-9), 1.0)
    w_soxl, w_tqqq, w_tecl = w_soxl_t * tech_scale, w_tqqq_t * tech_scale, w_tecl_t * tech_scale

    if btc_mode == "1x_only":
        w_btc1, w_btc2 = np.minimum(btc_budget, des_btc_beta), np.zeros(n, dtype=float)
    else:
        eff_beta = np.minimum(des_btc_beta, 2.0 * btc_budget)
        w_btc2 = np.clip(eff_beta - btc_budget, 0.0, btc_budget)
        w_btc1 = np.clip(eff_beta - 2.0 * w_btc2, 0.0, btc_budget - w_btc2)

    crisis_short = (sqqq_w > 0.0) & (~tech_on) & (~btc_on) & p_q["below21_55"] & (~p_q["above200"]) & (vts_a > 1.05) & (p_q["ret10"] < -0.045) & (p_q["ret5"] < 0.025)
    w_sqqq = np.where(crisis_short, sqqq_w, 0.0)
    w_soxl, w_tqqq, w_tecl, w_btc1, w_btc2 = (np.where(crisis_short, 0.0, x) for x in (w_soxl, w_tqqq, w_tecl, w_btc1, w_btc2))

    rem = np.maximum(0.0, 1.0 - (w_soxl + w_tqqq + w_tecl + w_btc1 + w_btc2 + w_sqqq))
    xle_des = np.clip((0.30 / np.maximum(p_x["rv20"], 0.12)) * tm_x, 0.0, 1.0)
    w_xle = np.where(crisis_short, 0.0, np.minimum(rem, np.minimum(xle_des, np.where((~tech_on) & (~btc_on), xle_cap, 0.20))))
    rem2 = np.maximum(0.0, rem - w_xle)

    gc, tc = state["gld_conv"], state["tlt_conv"]
    g_raw = np.clip(0.32 / np.maximum(gc["rv"], 0.08), 0.0, 1.4) * gc["v5"] / 2.0
    des_g = np.where(gc["crash"], 0.0, np.where(state["rate_hike"], np.minimum(g_raw, 0.30), g_raw))
    des_t = np.clip(np.where((~tmf_br) & (~tc["na"]), 0.45 / np.maximum(tc["rv"], 0.08), 0.0), 0.0, 1.8) * tc["v5"] / 3.0
    def_rem = np.minimum(rem2, 0.80)
    dsum = des_g + des_t
    dsc = np.where(dsum > def_rem, def_rem / np.maximum(dsum, 1e-9), 1.0)

    df = pd.DataFrame(
        {"SOXL": w_soxl, "TQQQ": w_tqqq, "TECL": w_tecl, "BTC_1x": w_btc1, "BTC_2x": w_btc2, "XLE": w_xle, "SQQQ": w_sqqq, "UGL": des_g * dsc, "TMF": des_t * dsc},
        index=cal,
    ).fillna(0.0)
    rs = df.sum(axis=1).to_numpy(dtype=float)
    over = rs > 1.0
    if np.any(over):
        df.loc[over] = df.loc[over].div(rs[over], axis=0)
    return df.shift(1).fillna(0.0) if shift_one else df


def build_calm_bull_overlay(state: dict[str, Any], base_df: pd.DataFrame, params: dict[str, Any], *, shift_one: bool = False) -> pd.DataFrame:
    """Strictly causal 1x Calm-Bull Overlay (+0.20x ~ +0.75x) active only in calm confirmed uptrends."""
    cal = state["cal"]
    p_q, p_s, p_b, vts_a = state["us_profs"]["QQQ"], state["us_profs"]["SOXX"], state["btc_prof"], state["vts_a"]
    ov_size = float(params.get("overlay_size", 0.50))
    gate = p_q["strong_up"] & p_q["above200"] & (p_s["strong_up"] | p_b["strong_up"]) & (vts_a < float(params.get("vts_gate", 0.92))) & (p_q["rv20"] < float(params.get("rv_q_gate", 0.24))) & (p_s["rv20"] < float(params.get("rv_s_gate", 0.38))) & (~state["eq_brake"])
    btc_ok = state["btc_active"] & p_b["strong_up"] & (p_b["rv20"] < 0.72) & bool(params.get("allow_btc_overlay", True))

    w_ov_q = np.where(gate, np.where(btc_ok, 0.45 * ov_size, 0.60 * ov_size), 0.0)
    w_ov_s = np.where(gate, np.where(btc_ok, 0.30 * ov_size, 0.40 * ov_size), 0.0)
    w_ov_b = np.where(gate & btc_ok, 0.25 * ov_size, 0.0)
    if "SQQQ" in base_df.columns:
        has_short = base_df["SQQQ"].to_numpy(dtype=float) > 1e-6
        w_ov_q, w_ov_s, w_ov_b = np.where(has_short, 0.0, w_ov_q), np.where(has_short, 0.0, w_ov_s), np.where(has_short, 0.0, w_ov_b)

    ov_df = pd.DataFrame({"QQQ": w_ov_q, "SOXX": w_ov_s, "BTC_1x": w_ov_b}, index=cal).fillna(0.0)
    return ov_df.shift(1).fillna(0.0) if shift_one else ov_df


def summarize_equity_windows(eq_s: pd.Series, rf_s: pd.Series, sim_info: dict[str, Any], windows: dict[str, tuple[str, str | None]], *, horizon_start: str = "2010-04-01") -> dict[str, Any]:
    """Compute comprehensive metrics, $1M Terminal Wealth, and Time-to-10x across windows."""
    out: dict[str, Any] = {}
    for wname, (st, ed) in windows.items():
        sub = eq_s.loc[st:] if ed is None else eq_s.loc[st:ed]
        if len(sub) < 5:
            out[wname] = None
            continue
        m = compute_comprehensive_risk_metrics(sub, rf_s)
        m["terminal_wealth_1m"] = round(1_000_000.0 * float(m["end_mult"]), 2)
        out[wname] = m
    h_sub = eq_s.loc[horizon_start:]
    out["horizon_10x"] = compute_rolling_10x_horizon_stats(h_sub) if len(h_sub) >= 30 else {}
    for k in ("mc_finra_total", "mc_finra_pre25", "mc_finra_holdout", "mc_finra_days", "min_finra_excess_liq_pct", "avg_gross_expo", "max_gross_expo", "max_borrowed_ratio", "cum_interest", "rebal_per_year"):
        if k in sim_info:
            out[k] = sim_info[k]
    out.setdefault("mc_finra_total", 0)
    out.setdefault("mc_finra_pre25", 0)
    out.setdefault("mc_finra_holdout", 0)
    return out


def analyze_nq_futures_efficiency(state: dict[str, Any], nq_path: Path = NQ_FUT_PATH) -> dict[str, Any]:
    """Inspect CME NQ=F (2000-2026-05-29) implied financing vs TQQQ swap drag & OKX perp funding."""
    if not nq_path.exists():
        return {"available": False}
    nq_raw = _normalize_ny_df(pd.read_feather(nq_path))
    cal = state["cal"]
    overlap = cal.intersection(nq_raw.index).sort_values()
    if len(overlap) < 252:
        return {"available": False}

    nq_c, q_c, t_c = nq_raw["close"].reindex(overlap), state["asset_dfs"]["QQQ"]["tr_close"].reindex(overlap), state["asset_dfs"]["TQQQ"]["tr_close"].reindex(overlap)
    irx_o = (state["irx_close"].reindex(cal).ffill().bfill().fillna(2.0).clip(lower=0.0).shift(1).bfill().fillna(2.0) / 100.0).reindex(overlap)
    gaps = pd.Series(overlap, index=overlap).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0)

    out_wins: dict[str, Any] = {}
    for lbl, st in [("2007_2026_05", "2007-01-01"), ("2010_04_2026_05", "2010-04-01"), ("2015_2026_05", "2015-01-02")]:
        sub_idx = overlap[overlap >= pd.Timestamp(st)]
        if len(sub_idx) < 50:
            continue
        r_nq, r_qqq, r_tqqq = nq_c.loc[sub_idx].pct_change(fill_method=None).fillna(0.0), q_c.loc[sub_idx].pct_change(fill_method=None).fillna(0.0), t_c.loc[sub_idx].pct_change(fill_method=None).fillna(0.0)
        r_rf = irx_o.loc[sub_idx] * (gaps.loc[sub_idx] / 365.0)
        yrs = max((sub_idx[-1] - sub_idx[0]).days / 365.25, 1e-6)
        nq3x_eq = (1.0 + np.clip(r_rf + 3.0 * r_nq, -0.95, 3.0)).cumprod()
        nq_cagr = (float((1.0 + r_nq).cumprod().iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
        q_cagr = (float((1.0 + r_qqq).cumprod().iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
        t_cagr = (float((1.0 + r_tqqq).cumprod().iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
        nq3x_cagr = (float(nq3x_eq.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
        avg_irx = float(irx_o.loc[sub_idx].mean() * 100.0)
        implied_fin = float((r_qqq - r_nq).mean() * 252.0 * 100.0)
        nq_spread_bps = round((implied_fin - avg_irx) * 100.0, 1)
        out_wins[lbl] = {
            "start": str(sub_idx[0].date()), "end": str(sub_idx[-1].date()),
            "qqq_1x_tr_cagr_pct": round(q_cagr, 2), "nq_1x_cagr_pct": round(nq_cagr, 2),
            "avg_irx_pct": round(avg_irx, 2), "nq_implied_financing_ann_pct": round(implied_fin, 2),
            "nq_spread_over_irx_bps": nq_spread_bps, "tqqq_3x_cagr_pct": round(t_cagr, 2),
            "nq_3x_hybrid_bil_cagr_pct": round(nq3x_cagr, 2), "nq3x_vs_tqqq_cagr_advantage_pp": round(nq3x_cagr - t_cagr, 2),
            "tqqq_measured_swap_fee_drag_bps": round(float(((3.0 * r_qqq - 2.0 * r_rf) - r_tqqq).mean() * 252.0 * 10000.0), 1),
            "nq_vs_okx_qqq_perp_520bp_savings_bps": round(520.0 - max(0.0, implied_fin * 100.0 - avg_irx * 100.0), 1),
            "okx_xau_perp_funding_bps": 960.0, "corr_nq_vs_qqq_daily": round(float(r_nq.corr(r_qqq)), 4),
        }
    return {"available": True, "nq_raw_start": str(nq_raw.index[0].date()), "nq_raw_end": str(nq_raw.index[-1].date()), "nq_raw_rows": int(len(nq_raw)), "windows": out_wins}


def run_track_c_survivorship_and_breadth(state: dict[str, Any], base_weights_t1: pd.DataFrame, constituents_dir: Path = CONSTITUENTS_DIR, breadth_path: Path = BREADTH_PATH) -> dict[str, Any]:
    """Track C: Prove 2026-frozen constituent survivorship trap & test causal breadth signal."""
    cal, qqq_df = state["cal"], state["asset_dfs"]["QQQ"]
    const_files = sorted(constituents_dir.glob("*.feather")) if constituents_dir.exists() else []
    close_cols: dict[str, pd.Series] = {}
    for p in const_files:
        try:
            norm = _normalize_ny_df(pd.read_feather(p))
            if len(norm) >= 60:
                close_cols[p.stem.split("-")[0]] = norm["tr_close"].reindex(cal)
        except Exception:
            continue

    trap_report: dict[str, Any] = {"label": "NON_CAUSAL_SURVIVORSHIP_BIASED_DO_NOT_TRADE", "is_causal": False, "survivorship_biased_trap": True, "files_found": len(const_files), "valid_loaded": len(close_cols)}
    if close_cols:
        px_mat = pd.DataFrame(close_cols, index=cal)
        has_const = px_mat.notna().any(axis=1)
        cal_ov_raw = cal[has_const]
        cal_ov = cal[(cal >= cal_ov_raw[0]) & (cal <= cal_ov_raw[-1])] if len(cal_ov_raw) > 0 else cal[:0]
        trap_report["survivor_coverage_counts"] = {
            "existed_2010_04_01": int(px_mat.loc[px_mat.index >= pd.Timestamp("2010-04-01")].iloc[0].notna().sum()),
            "existed_2015_01_02": int(px_mat.loc[px_mat.index >= pd.Timestamp("2015-01-02")].iloc[0].notna().sum()),
            "existed_2020_01_02": int(px_mat.loc[px_mat.index >= pd.Timestamp("2020-01-02")].iloc[0].notna().sum()),
            "existed_overlap_end": int(px_mat.loc[cal_ov[-1]].notna().sum()) if len(cal_ov) > 0 else 0,
            "overlap_start": str(cal_ov[0].date()) if len(cal_ov) > 0 else None,
            "overlap_end": str(cal_ov[-1].date()) if len(cal_ov) > 0 else None,
        }
        ret_mat = px_mat.pct_change(fill_method=None)
        mom_mat = px_mat.pct_change(60, fill_method=None)

        def _eval_trap_window(sub_cal: pd.DatetimeIndex, label_key: str) -> None:
            if len(sub_cal) < 60:
                return
            px_sub = px_mat.reindex(sub_cal)
            ret_sub = ret_mat.reindex(sub_cal).fillna(0.0).to_numpy(dtype=float)
            mom_sub = mom_mat.reindex(sub_cal).to_numpy(dtype=float)
            valid_sub = px_sub.notna().to_numpy(dtype=bool)
            months_sub = np.array([d.year * 12 + d.month for d in sub_cal])

            def _run_trap(top_k: int | None) -> pd.Series:
                nt, ns = ret_sub.shape
                eq, w, prev_m = np.ones(nt, dtype=float), np.zeros(ns, dtype=float), -1
                for i in range(nt):
                    if i > 0:
                        eq[i] = eq[i - 1] * (1.0 + float(np.sum(w * ret_sub[i])))
                    if months_sub[i] != prev_m:
                        prev_m = int(months_sub[i])
                        elig = valid_sub[i]
                        elig_n = int(np.sum(elig))
                        if top_k is None or elig_n == 0:
                            w = np.where(elig, 1.0 / max(elig_n, 1), 0.0)
                        else:
                            sc = np.where(elig & np.isfinite(mom_sub[i]), mom_sub[i], -1e9)
                            ok_idx = [int(k) for k in np.argsort(-sc)[:top_k] if sc[k] > -1e8]
                            if ok_idx:
                                w = np.zeros(ns, dtype=float)
                                for idx_k in ok_idx:
                                    w[idx_k] = 1.0 / len(ok_idx)
                            else:
                                w = np.where(elig, 1.0 / max(elig_n, 1), 0.0)
                return pd.Series(eq, index=sub_cal)

            eq_qqq, eq_ew, eq_t10, eq_t5 = qqq_df["tr_close"].reindex(sub_cal), _run_trap(None), _run_trap(10), _run_trap(5)
            m_q, m_ew, m_t10, m_t5 = (compute_comprehensive_risk_metrics(s) for s in (eq_qqq, eq_ew, eq_t10, eq_t5))
            trap_report[label_key] = {
                "window_start": str(sub_cal[0].date()),
                "window_end": str(sub_cal[-1].date()),
                "bars": int(len(sub_cal)),
                "QQQ_1x_Real_Causal": {"cagr_pct": m_q["cagr_pct"], "mdd_pct": m_q["mdd_pct"], "end_mult": m_q["end_mult"]},
                "Trap_2026Survivors_EqualWeight": {"cagr_pct": m_ew["cagr_pct"], "mdd_pct": m_ew["mdd_pct"], "end_mult": m_ew["end_mult"], "fake_inflation_pp": round(m_ew["cagr_pct"] - m_q["cagr_pct"], 2)},
                "Trap_2026Survivors_Top10Mom": {"cagr_pct": m_t10["cagr_pct"], "mdd_pct": m_t10["mdd_pct"], "end_mult": m_t10["end_mult"], "fake_inflation_pp": round(m_t10["cagr_pct"] - m_q["cagr_pct"], 2)},
                "Trap_2026Survivors_Top5Mom": {"cagr_pct": m_t5["cagr_pct"], "mdd_pct": m_t5["mdd_pct"], "end_mult": m_t5["end_mult"], "fake_inflation_pp": round(m_t5["cagr_pct"] - m_q["cagr_pct"], 2)},
            }

        _eval_trap_window(cal_ov, "NON_CAUSAL_SURVIVORSHIP_BIASED_DO_NOT_TRADE_OVERLAP")
        _eval_trap_window(cal[cal >= pd.Timestamp("2010-04-01")], "NON_CAUSAL_SURVIVORSHIP_BIASED_DO_NOT_TRADE_2010_2026")

    breadth_report: dict[str, Any] = {"available": False}
    if breadth_path.exists():
        bdf = pd.read_feather(breadth_path).copy()
        bdf.columns = [str(c).strip().lower() for c in bdf.columns]
        dt_b = pd.to_datetime(bdf["date" if "date" in bdf.columns else bdf.columns[0]])
        if dt_b.dt.tz is not None:
            dt_b = dt_b.dt.tz_convert(NY).dt.tz_localize(None)
        bdf["day"] = dt_b.dt.normalize()
        bdf = bdf.sort_values("day").drop_duplicates("day", keep="last").set_index("day").sort_index()
        b_cal = cal[(cal >= bdf.index[0]) & (cal <= bdf.index[-1])]
        if len(b_cal) >= 252:
            bdf_a = bdf.reindex(b_cal).ffill()
            ma50_col = next((c for c in bdf_a.columns if "above_ma50" in c), None)
            ma20_col = next((c for c in bdf_a.columns if "above_ma20" in c and "weighted" not in c), None)
            nl20_col = next((c for c in bdf_a.columns if "new_low_20" in c), None)
            nh20_col = next((c for c in bdf_a.columns if "new_high_20" in c), None)
            if ma50_col and ma20_col:
                ab50, ab20 = pd.to_numeric(bdf_a[ma50_col], errors="coerce").fillna(50.0), pd.to_numeric(bdf_a[ma20_col], errors="coerce").fillna(50.0)
                nl20 = pd.to_numeric(bdf_a[nl20_col], errors="coerce").fillna(0.0) if nl20_col else pd.Series(0.0, index=b_cal)
                nh20 = pd.to_numeric(bdf_a[nh20_col], errors="coerce").fillna(0.0) if nh20_col else pd.Series(0.0, index=b_cal)
                weak_t1 = ((ab50 < 35.0) & (nl20 > nh20)).shift(1, fill_value=False).to_numpy(dtype=bool)
                thrust_t1 = ((ab20 > 65.0) & (ab50 > 50.0)).shift(1, fill_value=False).to_numpy(dtype=bool)

                w_base_sub = base_weights_t1.reindex(b_cal).fillna(0.0).copy()
                w_br_sub = w_base_sub.copy()
                for c in [c for c in ("SOXL", "TQQQ", "TECL", "BTC_1x", "BTC_2x") if c in w_br_sub.columns]:
                    ac = w_br_sub[c].to_numpy(dtype=float)
                    w_br_sub[c] = np.where(weak_t1, ac * 0.60, np.where(thrust_t1, np.minimum(1.0, ac * 1.10), ac))
                rs_br = w_br_sub.sum(axis=1).to_numpy(dtype=float)
                over_br = rs_br > 1.0
                if np.any(over_br):
                    w_br_sub.loc[over_br] = w_br_sub.loc[over_br].div(rs_br[over_br], axis=0)

                sub_dfs = {a: state["asset_dfs"][a].reindex(b_cal) for a in w_base_sub.columns}
                cash_sub, irx_sub = state["cash_df"].reindex(b_cal), state["irx_close"].reindex(b_cal)
                eq_b = simulate_finra_portfolio(sub_dfs, cash_sub, w_base_sub, irx_close=irx_sub, max_gross_lev=1.0, fee_bps=10.0, exec_mode="open")["equity"]
                eq_w = simulate_finra_portfolio(sub_dfs, cash_sub, w_br_sub, irx_close=irx_sub, max_gross_lev=1.0, fee_bps=10.0, exec_mode="open")["equity"]
                rf_sub = cash_sub["tr_close"]
                breadth_report = {
                    "available": True, "start": str(b_cal[0].date()), "end": str(b_cal[-1].date()), "rows": int(len(b_cal)),
                    "base_no_breadth": {"full": compute_comprehensive_risk_metrics(eq_b, rf_sub), "train_2020_24": compute_comprehensive_risk_metrics(eq_b.loc[:"2024-12-31"], rf_sub), "holdout_2025_26": compute_comprehensive_risk_metrics(eq_b.loc["2025-01-01":], rf_sub)},
                    "with_causal_breadth_gate": {"full": compute_comprehensive_risk_metrics(eq_w, rf_sub), "train_2020_24": compute_comprehensive_risk_metrics(eq_w.loc[:"2024-12-31"], rf_sub), "holdout_2025_26": compute_comprehensive_risk_metrics(eq_w.loc["2025-01-01":], rf_sub)},
                }
    return {"survivorship_bias_proof": trap_report, "causal_breadth_ablation_2020_2026": breadth_report}


def _run_expanding_walk_forward(eq_series_list: list[pd.Series], labels: list[str], mc_idx_list: list[list[int]], cal: pd.DatetimeIndex, *, train_start: str, wf_first_year: int, mdd_cap: float) -> dict[str, Any]:
    """Strictly causal expanding-window OOS Walk-Forward selector (zero future MC peeking)."""
    wf_rets, picks = [], []
    i_start = int(cal.searchsorted(pd.Timestamp(train_start), side="left"))
    for yr in range(wf_first_year, 2027):
        tr_end = int(cal.searchsorted(pd.Timestamp(f"{yr - 1}-12-31"), side="right"))
        te_start, te_end = int(cal.searchsorted(pd.Timestamp(f"{yr}-01-01"), side="left")), int(cal.searchsorted(pd.Timestamp(f"{yr}-12-31"), side="right"))
        if te_end <= te_start or tr_end <= i_start + 50:
            continue
        best_i, best_cagr, fb_i, fb_cagr = 0, -999.0, 0, -999.0
        yrs_tr = max((cal[tr_end - 1] - cal[i_start]).days / 365.25, 0.5)
        for idx_c, eq_s in enumerate(eq_series_list):
            if any(i_start <= mci < tr_end for mci in mc_idx_list[idx_c]):
                continue
            arr = eq_s.to_numpy(dtype=float)[i_start:tr_end]
            norm = arr / max(float(arr[0]), 1e-12)
            cagr = (float(norm[-1]) ** (1.0 / yrs_tr) - 1.0) * 100.0
            mdd = float(np.max(1.0 - norm / np.maximum.accumulate(norm))) * 100.0
            if mdd <= mdd_cap and cagr > best_cagr:
                best_cagr, best_i = cagr, idx_c
            if mdd <= mdd_cap + 6.0 and cagr > fb_cagr:
                fb_cagr, fb_i = cagr, idx_c
        pick_i = best_i if best_cagr > -900.0 else fb_i
        pick_cagr = best_cagr if best_cagr > -900.0 else fb_cagr
        arr_p = eq_series_list[pick_i].to_numpy(dtype=float)
        wf_rets.append(pd.Series(arr_p[te_start:te_end] / arr_p[te_start - 1 : te_end - 1] - 1.0, index=cal[te_start:te_end]))
        picks.append({"year": yr, "picked": labels[pick_i], "train_cagr_pct": round(pick_cagr, 2)})
    if not wf_rets:
        return {"yearly_picks": [], "metrics": {}}
    wf_eq = (1.0 + pd.concat(wf_rets).sort_index()).cumprod()
    m_full = compute_comprehensive_risk_metrics(wf_eq)
    m_full["terminal_wealth_1m"] = round(1_000_000.0 * float(m_full["end_mult"]), 2)
    m_hold = compute_comprehensive_risk_metrics(wf_eq.loc["2025-01-01":]) if len(wf_eq.loc["2025-01-01":]) > 5 else None
    return {"oos_start": str(wf_eq.index[0].date()), "oos_end": str(wf_eq.index[-1].date()), "oos_full": m_full, "oos_holdout_2025_2026": m_hold, "horizon_10x": compute_rolling_10x_horizon_stats(wf_eq), "yearly_picks": picks}


def verify_zero_lookahead_prefix_truncation(
    data_dir: Path, track_a_params: dict[str, Any], track_a2_params: dict[str, Any], track_b_params: dict[str, Any],
    full_state: dict[str, Any], full_wa: pd.DataFrame, full_eq_a: pd.Series, full_wa2: pd.DataFrame, full_eq_a2: pd.Series, full_wb_eff: pd.DataFrame, full_eq_b: pd.Series,
    *, cutoffs: tuple[str, ...] = ("2017-06-30", "2020-12-31", "2024-06-30"),
) -> dict[str, Any]:
    """Assert truncated input runs match full runs bit-for-bit (atol=1e-12) up to T_cut."""
    checks, all_passed = [], True
    for cut_str in cutoffs:
        raw_t = load_raw_datasets(data_dir, cutoff=pd.Timestamp(cut_str))
        st_t = prepare_universe_from_raw(raw_t["raw_us"], raw_t["btc_1d_raw"], raw_t["btc_4h_raw"], raw_t["dgs2_raw"], raw_t["dgs10_raw"], sqqq_real_raw=raw_t["sqqq_real_raw"])
        cal_t = st_t["cal"]
        n_t = len(cal_t)
        assert full_state["cal"][:n_t].equals(cal_t), f"Calendar mismatch at {cut_str}"
        wa_t = build_track_a_weights(st_t, track_a_params, shift_one=True)
        sim_a_t = simulate_finra_portfolio({c: st_t["asset_dfs"][c] for c in wa_t.columns}, st_t["cash_df"], wa_t, irx_close=st_t["irx_close"], max_gross_lev=1.0, band_down_pp=0.08, band_up_pp=0.14, fee_bps=10.0, btc_fee_bps=10.0, exec_mode="open")
        wa2_t = build_track_a_weights(st_t, track_a2_params, shift_one=True)
        sim_a2_t = simulate_finra_portfolio({c: st_t["asset_dfs"][c] for c in wa2_t.columns}, st_t["cash_df"], wa2_t, irx_close=st_t["irx_close"], max_gross_lev=1.0, band_down_pp=0.08, band_up_pp=0.14, fee_bps=10.0, btc_fee_bps=10.0, exec_mode="open")
        ov_t = build_calm_bull_overlay(st_t, wa_t, track_b_params, shift_one=True)
        sub_b_cols = list(dict.fromkeys(list(wa_t.columns) + list(ov_t.columns)))
        sim_b_t = simulate_finra_portfolio({c: st_t["asset_dfs"][c] for c in sub_b_cols}, st_t["cash_df"], wa_t, irx_close=st_t["irx_close"], margin_spread=0.0125, max_gross_lev=float(track_b_params.get("max_gross_lev", 1.75)), band_down_pp=0.08, band_up_pp=0.14, fee_bps=10.0, btc_fee_bps=10.0, exec_mode="open", overlay_df=ov_t, overlay_dd_cap=float(track_b_params.get("overlay_dd_cap", 0.08)), mm_cap=track_b_params.get("mm_cap"))
        diff_wa = float(np.max(np.abs(wa_t.to_numpy() - full_wa.iloc[:n_t].to_numpy())))
        diff_eqa = float(np.max(np.abs(sim_a_t["equity"].to_numpy() - full_eq_a.iloc[:n_t].to_numpy())))
        diff_wa2 = float(np.max(np.abs(wa2_t.to_numpy() - full_wa2.iloc[:n_t].to_numpy())))
        diff_eqa2 = float(np.max(np.abs(sim_a2_t["equity"].to_numpy() - full_eq_a2.iloc[:n_t].to_numpy())))
        diff_wb = float(np.max(np.abs(sim_b_t["effective_weights"].to_numpy() - full_wb_eff.iloc[:n_t].to_numpy())))
        diff_eqb = float(np.max(np.abs(sim_b_t["equity"].to_numpy() - full_eq_b.iloc[:n_t].to_numpy())))
        passed = max(diff_wa, diff_eqa, diff_wa2, diff_eqa2, diff_wb, diff_eqb) <= 1e-12
        if not passed:
            all_passed = False
        checks.append({"cutoff": cut_str, "bars": n_t, "max_diff_track_a_weights": diff_wa, "max_diff_track_a_equity": diff_eqa, "max_diff_a2_bitx2x_weights": diff_wa2, "max_diff_a2_bitx2x_equity": diff_eqa2, "max_diff_track_b_eff_weights": diff_wb, "max_diff_track_b_equity": diff_eqb, "passed_atol_1e_12": passed})
    return {"all_passed": all_passed, "atol": 1e-12, "cutoffs": checks}


def _build_windows() -> dict[str, tuple[str, str | None]]:
    return {"overlap_2015_2026": ("2015-01-02", None), "real_2010_2026": ("2010-04-01", None), "full_2007_2026_incl_gfc": ("2007-01-01", None), "pre25_2015_2024": ("2015-01-02", "2024-12-31"), "pre25_2010_2024": ("2010-04-01", "2024-12-31"), "holdout_2025_2026": ("2025-01-01", None)}


def _eval_track_a(state: dict[str, Any], params: dict[str, Any], label: str, windows: dict[str, tuple[str, str | None]], *, exec_mode: str = "close", fee_bps: float = 5.0, btc_fee_bps: float = 10.0) -> tuple[dict[str, Any], pd.Series, pd.DataFrame]:
    w_df = build_track_a_weights(state, params, shift_one=(exec_mode == "open"))
    sim = simulate_finra_portfolio({c: state["asset_dfs"][c] for c in w_df.columns}, state["cash_df"], w_df, irx_close=state["irx_close"], max_gross_lev=1.0, band_down_pp=0.08, band_up_pp=0.14, fee_bps=fee_bps, btc_fee_bps=btc_fee_bps, exec_mode=exec_mode)
    m_15 = summarize_equity_windows(sim["equity"], state["cash_df"]["tr_close"], sim, windows, horizon_start="2015-01-02")
    m_10 = compute_rolling_10x_horizon_stats(sim["equity"].loc["2010-04-01":])
    return {"label": label, "params": params, "exec_mode": exec_mode, "fee_bps": fee_bps, "btc_fee_bps": btc_fee_bps, "windows": m_15, "horizon_10x_2015_2021": m_15["horizon_10x"], "horizon_10x_2010_2021": m_10}, sim["equity"], w_df


def _eval_track_b(state: dict[str, Any], base_params: dict[str, Any], b_params: dict[str, Any], label: str, windows: dict[str, tuple[str, str | None]], *, exec_mode: str = "close", fee_bps: float = 5.0, btc_fee_bps: float = 10.0) -> tuple[dict[str, Any], pd.Series, pd.DataFrame, list[int]]:
    sh = exec_mode == "open"
    w_base = build_track_a_weights(state, base_params, shift_one=sh)
    ov_df = build_calm_bull_overlay(state, w_base, b_params, shift_one=sh)
    cols = list(dict.fromkeys(list(w_base.columns) + list(ov_df.columns)))
    sim = simulate_finra_portfolio({c: state["asset_dfs"][c] for c in cols}, state["cash_df"], w_base, irx_close=state["irx_close"], margin_spread=0.0125, max_gross_lev=float(b_params.get("max_gross_lev", 1.75)), band_down_pp=0.08, band_up_pp=0.14, fee_bps=fee_bps, btc_fee_bps=btc_fee_bps, exec_mode=exec_mode, overlay_df=ov_df, overlay_dd_cap=float(b_params.get("overlay_dd_cap", 0.08)), mm_cap=b_params.get("mm_cap"))
    m_15 = summarize_equity_windows(sim["equity"], state["cash_df"]["tr_close"], sim, windows, horizon_start="2015-01-02")
    m_10 = compute_rolling_10x_horizon_stats(sim["equity"].loc["2010-04-01":])
    return {"label": label, "base_params": base_params, "overlay_params": b_params, "exec_mode": exec_mode, "fee_bps": fee_bps, "btc_fee_bps": btc_fee_bps, "windows": m_15, "horizon_10x_2015_2021": m_15["horizon_10x"], "horizon_10x_2010_2021": m_10}, sim["equity"], sim["effective_weights"], sim["mc_finra_idx"]


def run_study(data_dir: Path = DEFAULT_DATA_DIR, out_path: Path = DEFAULT_OUT_PATH, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    raw = load_raw_datasets(data_dir)
    state = prepare_universe_from_raw(raw["raw_us"], raw["btc_1d_raw"], raw["btc_4h_raw"], raw["dgs2_raw"], raw["dgs10_raw"], sqqq_real_raw=raw["sqqq_real_raw"], bitx_er=0.0185)
    cal, rf_s, windows = state["cal"], state["cash_df"]["tr_close"], _build_windows()

    prev_fund = E.LONG_FUNDING_PER_DAY
    okx_eq = run_okx_benchmark(raw["raw_us"]["QQQ"], raw["raw_us"]["GLD"])["equity"].reindex(cal).ffill().dropna()
    E.LONG_FUNDING_PER_DAY = prev_fund

    fam5_w = build_fortress_core_weights(cal, state["asset_dfs"]["SOXX"]["tr_close"], state["asset_dfs"]["QQQ"]["tr_close"], state["asset_dfs"]["XLK"]["tr_close"], state["asset_dfs"]["GLD"]["tr_close"], state["asset_dfs"]["TLT"]["tr_close"], state["d2"], state["d10"], state["vts_s"], fortress=False, shift_one=False)
    fam5_sim = simulate_finra_portfolio({c: state["asset_dfs"][c] for c in fam5_w.columns}, state["cash_df"], fam5_w, irx_close=state["irx_close"], max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0, exec_mode="close")
    fam5_open = simulate_finra_portfolio({c: state["asset_dfs"][c] for c in fam5_w.columns}, state["cash_df"], fam5_w.shift(1).fillna(0.0), irx_close=state["irx_close"], max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=10.0, exec_mode="open")

    def _bl_pack(eq_s: pd.Series, sim_d: dict[str, Any]) -> dict[str, Any]:
        res = summarize_equity_windows(eq_s, rf_s, sim_d, windows, horizon_start="2010-04-01")
        res["horizon_10x_2015_2021"] = compute_rolling_10x_horizon_stats(eq_s.loc["2015-01-02":])
        return res

    baselines = {
        "OKX_Live_Basket_Sim": _bl_pack(okx_eq, {"mc_finra_total": 0}),
        "QQQ_1x_BH": _bl_pack(state["asset_dfs"]["QQQ"]["tr_close"], {"mc_finra_total": 0}),
        "SOXL_3x_BH": _bl_pack(state["asset_dfs"]["SOXL"]["tr_close"], {"mc_finra_total": 0}),
        "BTC_1x_BH_2015_2026_10": summarize_equity_windows(state["asset_dfs"]["BTC_1x"]["tr_close"].dropna().loc["2015-01-02":], rf_s, {"mc_finra_total": 0}, {"overlap_2015_2026_10": ("2015-01-02", "2026-10-14")}, horizon_start="2015-01-02"),
        "Fam5_Ultra_Close5bp": _bl_pack(fam5_sim["equity"], fam5_sim),
        "Fam5_Ultra_T1Open10bp": _bl_pack(fam5_open["equity"], fam5_open),
    }

    a_specs: list[tuple[str, dict[str, Any]]] = []
    for tv_s, tv_t, sqw in ((0.85, 0.58, 0.0), (0.95, 0.65, 0.30), (1.05, 0.70, 0.30)):
        a_specs.append((f"A0_PureETF_s{tv_s}_t{tv_t}_sq{sqw}", {"btc_mode": "none", "tv_soxl": tv_s, "tv_tech": tv_t, "tv_btc": 0.0, "cap_btc": 0.0, "btc_lead_share": 0.0, "btc_trail_share": 0.0, "btc_rv_gate": 0.85, "xle_cap": 0.55, "sqqq_w": sqw}))
    for tv_s, tv_t, tv_b, ls, ts, sqw in ((0.85, 0.58, 0.65, 0.50, 0.30, 0.25), (0.95, 0.65, 0.75, 0.55, 0.35, 0.30), (1.05, 0.72, 0.85, 0.60, 0.35, 0.30), (0.95, 0.65, 0.85, 0.65, 0.40, 0.25)):
        a_specs.append((f"A1_SpotBTC1x_s{tv_s}_b{tv_b}_L{ls}_sq{sqw}", {"btc_mode": "1x_only", "tv_soxl": tv_s, "tv_tech": tv_t, "tv_btc": tv_b, "cap_btc": 1.0, "btc_lead_share": ls, "btc_trail_share": ts, "btc_rv_gate": 1.0, "xle_cap": 0.55, "sqqq_w": sqw}))
    for tv_s, tv_t in ((0.88, 0.60), (0.98, 0.68), (1.08, 0.74)):
        for tv_b, cap_b, rvg in ((0.80, 1.8, 0.80), (0.95, 2.0, 0.85), (1.10, 2.0, 0.90)):
            for ls, ts in ((0.55, 0.30), (0.65, 0.35), (0.72, 0.40)):
                for sqw in (0.25, 0.35):
                    a_specs.append((f"A2_BITX2x_s{tv_s}_b{tv_b}_c{cap_b}_rv{rvg}_L{ls}_T{ts}_sq{sqw}", {"btc_mode": "bitx_2x", "tv_soxl": tv_s, "tv_tech": tv_t, "tv_btc": tv_b, "cap_btc": cap_b, "btc_lead_share": ls, "btc_trail_share": ts, "btc_rv_gate": rvg, "xle_cap": 0.55, "sqqq_w": sqw}))

    a_recs, a_eqs, a_labels, a_mcs = [], [], [], []
    for lbl, p in a_specs:
        rec, eq_s, _ = _eval_track_a(state, p, lbl, windows, exec_mode="close", fee_bps=5.0, btc_fee_bps=10.0)
        a_recs.append(rec)
        a_eqs.append(eq_s)
        a_labels.append(lbl)
        a_mcs.append([])

    def _pick_pre25(recs: list[dict[str, Any]], mdd_cap_pre: float) -> dict[str, Any]:
        elig = [r for r in recs if r["windows"]["pre25_2015_2024"]["mdd_pct"] <= mdd_cap_pre and r["windows"]["pre25_2010_2024"]["mdd_pct"] <= mdd_cap_pre and r["windows"]["mc_finra_pre25"] == 0]
        pool = elig if elig else recs
        return max(pool, key=lambda r: 0.65 * r["windows"]["pre25_2015_2024"]["cagr_pct"] + 0.35 * r["windows"]["pre25_2010_2024"]["cagr_pct"])

    a0_best = _pick_pre25([r for r in a_recs if r["label"].startswith("A0_")], 45.0)
    a1_best = _pick_pre25([r for r in a_recs if r["label"].startswith("A1_")], 45.0)
    a2_best = _pick_pre25([r for r in a_recs if r["label"].startswith("A2_")], 45.0)
    a_champ_close = _pick_pre25(a_recs, 45.0)
    a_champ_p = a_champ_close["params"]

    a_champ_open5, _, _ = _eval_track_a(state, a_champ_p, a_champ_close["label"] + "_T1Open5bp", windows, exec_mode="open", fee_bps=5.0, btc_fee_bps=10.0)
    a_champ_open10, eq_a_open10, w_a_open10 = _eval_track_a(state, a_champ_p, a_champ_close["label"] + "_T1Open10bp", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
    a0_open10, _, _ = _eval_track_a(state, a0_best["params"], a0_best["label"] + "_T1Open10bp", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
    a1_open10, _, _ = _eval_track_a(state, a1_best["params"], a1_best["label"] + "_T1Open10bp", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
    a2_open10, eq_a2_open10, w_a2_open10 = _eval_track_a(state, a2_best["params"], a2_best["label"] + "_T1Open10bp", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)

    # BITX 3.5% drag sensitivity check on A2_BITX2x (actual 2x BTC carrier)
    state_stress = prepare_universe_from_raw(raw["raw_us"], raw["btc_1d_raw"], raw["btc_4h_raw"], raw["dgs2_raw"], raw["dgs10_raw"], sqqq_real_raw=raw["sqqq_real_raw"], bitx_er=0.035)
    a_stress_open10, _, _ = _eval_track_a(state_stress, a2_best["params"], a2_best["label"] + "_BITX350bpDrag_T1Open10bp", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)

    wf_a_2016 = _run_expanding_walk_forward(a_eqs, a_labels, a_mcs, cal, train_start="2015-01-02", wf_first_year=2016, mdd_cap=45.0)
    wf_a_2014 = _run_expanding_walk_forward(a_eqs, a_labels, a_mcs, cal, train_start="2010-04-01", wf_first_year=2014, mdd_cap=45.0)

    a_perturb: list[dict[str, Any]] = []
    for p_key in ("tv_soxl", "tv_tech", "tv_btc", "btc_lead_share"):
        base_v = float(a_champ_p[p_key])
        if base_v <= 0.0:
            continue
        for mtag, mult in (("minus15", 0.85), ("plus15", 1.15)):
            pp = dict(a_champ_p)
            nv = base_v * mult
            pp[p_key] = round(min(0.85, max(0.30, nv)) if p_key == "btc_lead_share" else nv, 4)
            pr, _, _ = _eval_track_a(state, pp, f"perturb_{p_key}_{mtag}", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
            a_perturb.append({"param": p_key, "variant": mtag, "val": pp[p_key], "overlap_2015_2026_cagr": pr["windows"]["overlap_2015_2026"]["cagr_pct"], "overlap_2015_2026_mdd": pr["windows"]["overlap_2015_2026"]["mdd_pct"], "holdout_2025_2026_cagr": pr["windows"]["holdout_2025_2026"]["cagr_pct"], "median_10x_yrs": pr["horizon_10x_2015_2021"]["median_yrs"]})

    nq_report = analyze_nq_futures_efficiency(state)
    finra_stress_audit: list[dict[str, Any]] = []
    ungated_ov = pd.DataFrame({"QQQ": 0.45, "SOXX": 0.30}, index=cal).shift(1).fillna(0.0)
    cols_u = list(dict.fromkeys(list(w_a_open10.columns) + ["QQQ", "SOXX"]))
    sim_ung = simulate_finra_portfolio({c: state["asset_dfs"][c] for c in cols_u}, state["cash_df"], w_a_open10, irx_close=state["irx_close"], margin_spread=0.0125, max_gross_lev=1.75, band_down_pp=0.08, band_up_pp=0.14, fee_bps=10.0, btc_fee_bps=10.0, exec_mode="open", overlay_df=ungated_ov, overlay_dd_cap=1.0, mm_cap=None)
    m_ung = summarize_equity_windows(sim_ung["equity"], rf_s, sim_ung, windows, horizon_start="2015-01-02")
    finra_stress_audit.append({"name": "Ungated_Naive_1.75x_NoCalmGate", "mc_finra_total": sim_ung["mc_finra_total"], "mc_finra_sample_days": sim_ung["mc_finra_days"][:10], "min_finra_excess_liq_pct": sim_ung["min_finra_excess_liq_pct"], "real_2010_2026_cagr": m_ung["real_2010_2026"]["cagr_pct"], "real_2010_2026_mdd": m_ung["real_2010_2026"]["mdd_pct"]})

    b_cross_recs, b_cross_eqs, b_cross_labels, b_cross_mcs, b_pure_recs = [], [], [], [], []
    for ov_sz in (0.20, 0.30, 0.50, 0.75):
        for vts_g in (0.90, 0.92):
            for rv_qg, rv_sg in ((0.22, 0.36), (0.26, 0.42)):
                for mm_c in (0.76, 0.80, 0.84, None):
                    bp = {"overlay_size": ov_sz, "vts_gate": vts_g, "rv_q_gate": rv_qg, "rv_s_gate": rv_sg, "overlay_dd_cap": 0.08, "max_gross_lev": 1.0 + ov_sz, "mm_cap": mm_c, "allow_btc_overlay": True}
                    mm_tag = f"mm{int(mm_c * 100)}" if mm_c is not None else "mmNone"
                    lbl_c = f"B_Cross_ov{ov_sz}_vts{vts_g}_rv{rv_qg}_{mm_tag}"
                    rec_c, eq_c, _, mc_c = _eval_track_b(state, a_champ_p, bp, lbl_c, windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
                    b_cross_recs.append(rec_c)
                    b_cross_eqs.append(eq_c)
                    b_cross_labels.append(lbl_c)
                    b_cross_mcs.append(mc_c)

                    bp_pure = dict(bp, allow_btc_overlay=False)
                    rec_p, _, _, _ = _eval_track_b(state, a0_best["params"], bp_pure, f"B_PureETF_ov{ov_sz}_vts{vts_g}_rv{rv_qg}_{mm_tag}", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
                    b_pure_recs.append(rec_p)

    for ov_sz in (0.20, 0.30, 0.50, 0.75):
        for mm_c in (0.78, 0.82, None):
            bp_s = {"overlay_size": ov_sz, "vts_gate": 0.92, "rv_q_gate": 0.24, "rv_s_gate": 0.38, "overlay_dd_cap": 0.08, "max_gross_lev": 1.0 + ov_sz, "mm_cap": mm_c, "allow_btc_overlay": True}
            rs, _, _, _ = _eval_track_b(state, a_champ_p, bp_s, f"Audit_ov{ov_sz}_mm{mm_c}", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
            ws = rs["windows"]
            finra_stress_audit.append({"name": f"CalmBull_ov{ov_sz}_mmCap{mm_c}_T1Open10bp", "mc_finra_total": ws["mc_finra_total"], "mc_finra_sample_days": ws["mc_finra_days"][:10], "min_finra_excess_liq_pct": ws["min_finra_excess_liq_pct"], "overlap_2015_2026_cagr": ws["overlap_2015_2026"]["cagr_pct"], "real_2010_2026_cagr": ws["real_2010_2026"]["cagr_pct"], "full_2007_2026_mdd": ws["full_2007_2026_incl_gfc"]["mdd_pct"], "cum_interest": ws["cum_interest"]})

    def _pick_b_pre25(recs: list[dict[str, Any]], mdd_cap_pre: float) -> dict[str, Any]:
        zero_pre = [r for r in recs if r["windows"]["mc_finra_pre25"] == 0]
        if not zero_pre:
            raise RuntimeError("No Track B candidate achieved mc_finra_pre25 == 0")
        elig = [r for r in zero_pre if r["windows"]["pre25_2015_2024"]["mdd_pct"] <= mdd_cap_pre and r["windows"]["pre25_2010_2024"]["mdd_pct"] <= mdd_cap_pre]
        pool = elig if elig else zero_pre
        return max(pool, key=lambda r: 0.65 * r["windows"]["pre25_2015_2024"]["cagr_pct"] + 0.35 * r["windows"]["pre25_2010_2024"]["cagr_pct"])

    b_cross_open10 = _pick_b_pre25(b_cross_recs, 45.0)
    b_pure_open10 = _pick_b_pre25(b_pure_recs, 45.0)
    b_cross_p, b_pure_p = b_cross_open10["overlay_params"], b_pure_open10["overlay_params"]

    b_cross_open10, eq_b_open10, wb_eff_open10, _ = _eval_track_b(state, a_champ_p, b_cross_p, b_cross_open10["label"], windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
    b_cross_open5, _, _, _ = _eval_track_b(state, a_champ_p, b_cross_p, b_cross_open10["label"] + "_5bp", windows, exec_mode="open", fee_bps=5.0, btc_fee_bps=10.0)
    b_cross_close5, _, _, _ = _eval_track_b(state, a_champ_p, b_cross_p, b_cross_open10["label"] + "_Close5bp", windows, exec_mode="close", fee_bps=5.0, btc_fee_bps=10.0)
    b_pure_close5, _, _, _ = _eval_track_b(state, a0_best["params"], b_pure_p, b_pure_open10["label"] + "_Close5bp", windows, exec_mode="close", fee_bps=5.0, btc_fee_bps=10.0)

    wf_b_2016 = _run_expanding_walk_forward(b_cross_eqs, b_cross_labels, b_cross_mcs, cal, train_start="2015-01-02", wf_first_year=2016, mdd_cap=45.0)

    b_perturb: list[dict[str, Any]] = []
    for p_key in ("overlay_size", "vts_gate", "rv_q_gate"):
        base_v = float(b_cross_p[p_key])
        for mtag, mult in (("minus15", 0.85), ("plus15", 1.15)):
            bp_p = dict(b_cross_p)
            bp_p[p_key] = round(base_v * mult, 4)
            bp_p["max_gross_lev"] = 1.0 + float(bp_p["overlay_size"])
            pr_b, _, _, _ = _eval_track_b(state, a_champ_p, bp_p, f"perturb_{p_key}_{mtag}", windows, exec_mode="open", fee_bps=10.0, btc_fee_bps=10.0)
            b_perturb.append({"param": p_key, "variant": mtag, "val": bp_p[p_key], "mc_finra_total": pr_b["windows"]["mc_finra_total"], "overlap_2015_2026_cagr": pr_b["windows"]["overlap_2015_2026"]["cagr_pct"], "overlap_2015_2026_mdd": pr_b["windows"]["overlap_2015_2026"]["mdd_pct"], "holdout_2025_2026_cagr": pr_b["windows"]["holdout_2025_2026"]["cagr_pct"], "median_10x_yrs": pr_b["horizon_10x_2015_2021"]["median_yrs"]})

    track_c = run_track_c_survivorship_and_breadth(state, w_a_open10)
    trunc_verify = verify_zero_lookahead_prefix_truncation(data_dir, a_champ_p, a2_best["params"], b_cross_p, state, w_a_open10, eq_a_open10, w_a2_open10, eq_a2_open10, wb_eff_open10, eq_b_open10)

    summary = _clean_json({
        "asof": str(cal[-1].date()),
        "data_audit": {"cal_start": str(cal[0].date()), "cal_end": str(cal[-1].date()), "total_us_trading_days": int(len(cal)), "btc_audit": state["btc_audit"], "sqqq_info": state["sqqq_info"]},
        "baselines": baselines,
        "track_a_cross_market": {
            "sub_families_close5bp": {"A0_PureETF_FastSuper": a0_best, "A1_SpotBTC1x": a1_best, "A2_BITX2x_Supercycle": a2_best},
            "champion_close5bp": a_champ_close, "champion_t1_open_5bp": a_champ_open5, "champion_t1_open_10bp": a_champ_open10,
            "bitx_350bp_drag_stress_t1_open_10bp": a_stress_open10,
            "a0_pure_etf_t1_open_10bp": a0_open10, "a1_spot_btc_t1_open_10bp": a1_open10, "a2_bitx2x_t1_open_10bp": a2_open10,
            "walk_forward_oos": {"wf_2016_2026_cross_market": wf_a_2016, "wf_2014_2026_full": wf_a_2014},
            "perturbation_pm15_t1_open_10bp": a_perturb,
        },
        "track_b_finra_margin_and_nq": {
            "nq_futures_efficiency": nq_report, "finra_4210_stress_audit": finra_stress_audit,
            "pure_etf_overlay_close5bp": b_pure_close5, "pure_etf_overlay_t1_open_10bp": b_pure_open10,
            "champion_cross_market_overlay_close5bp": b_cross_close5, "champion_cross_market_overlay_t1_open_5bp": b_cross_open5,
            "champion_cross_market_overlay_t1_open_10bp": b_cross_open10,
            "walk_forward_oos": {"wf_2016_2026_finra_safe": wf_b_2016},
            "perturbation_pm15_t1_open_10bp": b_perturb,
        },
        "track_c_survivorship_and_breadth": track_c,
        "verification": {"zero_lookahead_prefix_truncation": trunc_verify, "runtime_seconds": round(time.time() - t0, 2)},
    })
    if save_json:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _fmt_win_row(tag: str, win_d: dict[str, Any] | None, h10: dict[str, Any] | None) -> str:
    if not win_d:
        return f"{tag:34s} | N/A"
    cagr, mdd, uw, tw = win_d["cagr_pct"], win_d["mdd_pct"], win_d["max_underwater_cal_days"], win_d["terminal_wealth_1m"]
    med, p25, fast = (h10.get("median_yrs") if h10 else None), (h10.get("p25_yrs") if h10 else None), (h10.get("fastest_yrs") if h10 else None)
    med_s = f"{med:.2f}y" if med is not None else "N/A"
    p25_s = f"{p25:.2f}y" if p25 is not None else "N/A"
    fast_s = f"{fast:.2f}y" if fast is not None else "N/A"
    return f"{tag:34s} | CAGR={cagr:6.2f}% | $1M->${tw:12,.0f} | MDD={mdd:5.2f}% | UW={uw:4d}d | 10x={med_s}/{p25_s}/{fast_s}"


def print_report(summary: dict[str, Any]) -> None:
    ver = summary["verification"]
    asof, rt, zl = summary["asof"], ver["runtime_seconds"], ver["zero_lookahead_prefix_truncation"]["all_passed"]
    print(f"Hyper-Compound Engine | Asof={asof} | Zero-Lookahead(1e-12)={zl} | Runtime={rt}s")
    for name in ("OKX_Live_Basket_Sim", "QQQ_1x_BH", "SOXL_3x_BH", "Fam5_Ultra_Close5bp", "Fam5_Ultra_T1Open10bp"):
        b = summary["baselines"][name]
        print(" ", _fmt_win_row(name + "[10+]", b["real_2010_2026"], b["horizon_10x"]))
        if b.get("overlap_2015_2026"):
            print(" ", _fmt_win_row(name + "[15+]", b["overlap_2015_2026"], b.get("horizon_10x_2015_2021")))
    ta = summary["track_a_cross_market"]
    for k, r in [("A0_PureETF_Close5bp", ta["sub_families_close5bp"]["A0_PureETF_FastSuper"]), ("A1_SpotBTC1x_Close5bp", ta["sub_families_close5bp"]["A1_SpotBTC1x"]), ("A2_BITX2x_Close5bp", ta["sub_families_close5bp"]["A2_BITX2x_Supercycle"]), ("A2_BITX2x_T1Open10bp", ta["a2_bitx2x_t1_open_10bp"]), ("A2_BITX350bp_T1Open10bp", ta["bitx_350bp_drag_stress_t1_open_10bp"]), ("TrackA_Champ_Close5bp", ta["champion_close5bp"]), ("TrackA_Champ_T1Open10bp", ta["champion_t1_open_10bp"])]:
        ws = r["windows"]
        print(" ", _fmt_win_row(k + "[15+]", ws["overlap_2015_2026"], r["horizon_10x_2015_2021"]))
        print(" ", _fmt_win_row(k + "[10+]", ws["real_2010_2026"], r["horizon_10x_2010_2021"]))
        hc, hm, pc, gm = ws["holdout_2025_2026"]["cagr_pct"], ws["holdout_2025_2026"]["mdd_pct"], ws["pre25_2015_2024"]["cagr_pct"], ws["full_2007_2026_incl_gfc"]["mdd_pct"]
        print(f"    Holdout 25-26: CAGR={hc:.2f}% MDD={hm:.2f}% | Pre25(15-24)={pc:.2f}% | 07+MDD={gm:.2f}%")
    tb = summary["track_b_finra_margin_and_nq"]
    for k, r in [("TrackB_PureETF_T1Open10bp", tb["pure_etf_overlay_t1_open_10bp"]), ("TrackB_Cross_Close5bp", tb["champion_cross_market_overlay_close5bp"]), ("TrackB_Cross_T1Open10bp", tb["champion_cross_market_overlay_t1_open_10bp"])]:
        ws = r["windows"]
        mc, liq, gm = ws["mc_finra_total"], ws["min_finra_excess_liq_pct"], ws["full_2007_2026_incl_gfc"]["mdd_pct"]
        print(" ", _fmt_win_row(k + "[15+]", ws["overlap_2015_2026"], r["horizon_10x_2015_2021"]), f"| MC_FINRA={mc} MinLiq={liq:.1f}%")
        print(" ", _fmt_win_row(k + "[10+]", ws["real_2010_2026"], r["horizon_10x_2010_2021"]), f"| 07+MDD={gm:.2f}%")


def main() -> int:
    p = argparse.ArgumentParser(description="Run First-Principles Hyper-Compound Engine (Tracks A, B, C).")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out-path", default=str(DEFAULT_OUT_PATH))
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()
    res = run_study(Path(args.data_dir), Path(args.out_path), save_json=not args.no_save)
    print_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
