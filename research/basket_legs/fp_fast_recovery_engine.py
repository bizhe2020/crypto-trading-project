"""First-Principles Fast-Recovery 1.0x Zero-Margin Multi-Regime ETF Engine (v2)."""
from __future__ import annotations

import argparse
import json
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
    compute_rolling_dd_multiplier,
)
from research.basket_legs.mdd30_optimizer import (  # noqa: E402
    compute_vol,
    fast_period_metrics,
    load_fred_t1,
)
from research.basket_legs.qqq_shy_param_search import (  # noqa: E402
    _sma200_hysteresis_off,
    load_dgs2_t1,
)
from research.basket_legs.soxl_max_return_study import splice_inverse_or_lev_etf  # noqa: E402
from research.basket_legs.soxl_mechanism_study import simulate_asymmetric_band_etf  # noqa: E402
from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
    run_okx_benchmark,
)
from strategy.trend_vote import vote_target  # noqa: E402


DEFAULT_OUT_JSON = DEFAULT_DATA_DIR / "fp_fast_recovery.json"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


def _fast_uw_cal_days(arr: np.ndarray, days_int: np.ndarray) -> int:
    if len(arr) < 2:
        return 0
    peaks = np.maximum.accumulate(arr)
    in_dd = (arr / peaks - 1.0) < -1e-9
    max_d = 0
    st_i = 0
    active = False
    for i in range(len(arr)):
        if in_dd[i]:
            if not active:
                active = True
                st_i = max(0, i - 1)
        elif active:
            active = False
            d = int(days_int[i] - days_int[st_i])
            if d > max_d:
                max_d = d
    if active:
        d = int(days_int[-1] - days_int[st_i])
        if d > max_d:
            max_d = d
    return max_d


def _top_underwater_episodes(eq_s: pd.Series, top_n: int = 5) -> list[dict[str, Any]]:
    if len(eq_s) < 2:
        return []
    s = eq_s.astype(float) / float(eq_s.iloc[0])
    dd = (s / s.cummax() - 1.0).to_numpy(dtype=float)
    episodes: list[dict[str, Any]] = []
    in_dd = False
    st_i = 0
    for idx_i in range(len(dd)):
        if dd[idx_i] < -1e-9:
            if not in_dd:
                in_dd = True
                st_i = max(0, idx_i - 1)
        elif in_dd:
            in_dd = False
            sub_dd = dd[st_i : idx_i + 1]
            tr_i = st_i + int(np.argmin(sub_dd))
            episodes.append(
                {
                    "peak_date": str(s.index[st_i].date()),
                    "trough_date": str(s.index[tr_i].date()),
                    "recovery_date": str(s.index[idx_i].date()),
                    "cal_days": int((s.index[idx_i] - s.index[st_i]).days),
                    "trading_days": int(idx_i - st_i),
                    "depth_pct": round(float(-np.min(sub_dd)) * 100.0, 2),
                    "open": False,
                }
            )
    if in_dd:
        sub_dd = dd[st_i:]
        tr_i = st_i + int(np.argmin(sub_dd))
        episodes.append(
            {
                "peak_date": str(s.index[st_i].date()),
                "trough_date": str(s.index[tr_i].date()),
                "recovery_date": str(s.index[-1].date()),
                "cal_days": int((s.index[-1] - s.index[st_i]).days),
                "trading_days": int(len(dd) - 1 - st_i),
                "depth_pct": round(float(-np.min(sub_dd)) * 100.0, 2),
                "open": True,
            }
        )
    episodes.sort(key=lambda x: (-x["cal_days"], -x["depth_pct"]))
    return episodes[:top_n]


def causal_splice_etf(
    real_df: pd.DataFrame,
    base_df: pd.DataFrame,
    irx_close: pd.Series,
    *,
    leverage: float,
    cal: pd.DatetimeIndex,
    er_drag: float,
) -> pd.DataFrame:
    """Strictly causal pre-inception splice using fixed er_drag; post-inception 100% real bars."""
    base_c = base_df["tr_close"].reindex(cal)
    base_o = base_df["tr_open"].reindex(cal)
    base_ratio = np.where(base_df["close"] > 0.0, base_df["tr_close"] / base_df["close"], 1.0)
    base_h = (base_df["high"] * base_ratio).reindex(cal)
    base_l = base_df["tr_low"].reindex(cal)
    irx_d = (irx_close.reindex(cal).ffill().fillna(2.0).clip(lower=0.0) / 100.0) / 252.0

    real_r = real_df.reindex(cal)
    first_valid = real_r["tr_close"].first_valid_index()
    if first_valid is None:
        raise ValueError("ETF has no overlapping valid dates in calendar")
    split_pos = int(cal.get_loc(first_valid))

    r_base = (base_c / base_c.shift(1) - 1.0).fillna(0.0).to_numpy(dtype=float)
    r_irx = irx_d.to_numpy(dtype=float)
    tr_close = real_r["tr_close"].to_numpy(dtype=float).copy()
    tr_open = real_r["tr_open"].to_numpy(dtype=float).copy()
    tr_low = real_r["tr_low"].to_numpy(dtype=float).copy()

    cur_c = float(real_r["tr_close"].iloc[split_pos])
    bo_ratio = (base_o / base_c).fillna(1.0).to_numpy(dtype=float)
    bl_ratio = (base_l / base_c).fillna(1.0).to_numpy(dtype=float)
    bh_ratio = (base_h / base_c).fillna(1.0).to_numpy(dtype=float)

    for i in range(split_pos - 1, -1, -1):
        if leverage > 0.0:
            r_step = leverage * r_base[i + 1] - (leverage - 1.0) * r_irx[i + 1] - er_drag / 252.0
        else:
            cash_mult = abs(leverage) - 1.0
            r_step = leverage * r_base[i + 1] + cash_mult * r_irx[i + 1] - er_drag / 252.0
        r_step = float(np.clip(r_step, -0.90, 2.0))
        cur_c = cur_c / (1.0 + r_step)
        tr_close[i] = cur_c
        tr_open[i] = cur_c * float(np.clip(1.0 + leverage * (bo_ratio[i] - 1.0), 0.15, 3.0))
        low_src = bl_ratio[i] if leverage > 0.0 else bh_ratio[i]
        tr_low[i] = cur_c * float(np.clip(1.0 + leverage * (low_src - 1.0), 0.08, 1.0))

    return pd.DataFrame(
        {
            "open": tr_open,
            "high": tr_close,
            "low": tr_low,
            "close": tr_close,
            "adjclose": tr_close,
            "tr_open": tr_open,
            "tr_low": tr_low,
            "tr_close": tr_close,
        },
        index=cal,
    )


def _load_fred_raw(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df["day"] = pd.to_datetime(df[df.columns[0]])
    df["val"] = pd.to_numeric(df[df.columns[1]], errors="coerce")
    return df.dropna(subset=["val"]).drop_duplicates("day", keep="last").set_index("day")["val"].sort_index()


def _align_fred_t1(raw_s: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    union_idx = index.union(raw_s.index).sort_values()
    return raw_s.reindex(union_idx).ffill().reindex(index).shift(1)


def _load_optional_breadth_sensor() -> dict[str, Any]:
    candidates = (
        ROOT / "data" / "public" / "breadth" / "qqq_constituent_breadth-1d.feather",
        ROOT / "data" / "public" / "etf" / "qqq_constituent_breadth-1d.feather",
    )
    found = next((p for p in candidates if p.exists()), None)
    if found is None:
        return {"available": False}
    df = pd.read_feather(found).copy()
    if "date" in df.columns:
        df["day"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        df = df.sort_values("date").drop_duplicates("day", keep="last").set_index("day")
    else:
        df.index = pd.to_datetime(df.index).normalize()
    df = df.loc[df.index <= pd.Timestamp("2026-08-14")]
    return {
        "available": True,
        "path": str(found.relative_to(ROOT)),
        "start": str(df.index[0].date()) if len(df) else None,
        "end": str(df.index[-1].date()) if len(df) else None,
        "rows": int(len(df)),
        "note": "Excluded from core 2010-2026-12-04 engine because breadth cache stops before 2026-12-04 holdout end.",
    }


def _build_causal_features(
    dfs_1x: dict[str, pd.DataFrame],
    vix_df: pd.DataFrame,
    vix3m_df: pd.DataFrame,
    dgs2_raw: pd.Series,
    dgs10_raw: pd.Series,
) -> dict[str, Any]:
    """Precompute strictly causal daily features on full 1x history (2006+ warmup)."""
    full_idx = dfs_1x["QQQ"].index
    for k in ("SOXX", "XLK", "SPY", "XLE", "DBC", "GLD", "TLT"):
        full_idx = full_idx.intersection(dfs_1x[k].index)
    full_idx = full_idx.sort_values()

    vts_full = (vix_df["close"] / vix3m_df["close"]).reindex(full_idx).ffill().fillna(1.0)
    d2_full = _align_fred_t1(dgs2_raw, full_idx)
    d10_full = _align_fred_t1(dgs10_raw, full_idx)

    d2_105 = (d2_full - d2_full.shift(105)) * 100.0
    d10_60 = (d10_full - d10_full.shift(60)) * 100.0
    d10_20 = (d10_full - d10_full.shift(20)) * 100.0

    rate_hike = (d2_105 > 55.0).fillna(False).to_numpy(dtype=bool)
    br_base = (rate_hike | (vts_full > 1.05).fillna(False).to_numpy(dtype=bool))
    trb_base = ((d2_105 > 25.0).fillna(False) | (d10_60 > 30.0).fillna(False)).to_numpy(dtype=bool)
    trb_detox = trb_base | (d10_20 > 20.0).fillna(False).to_numpy(dtype=bool)

    assets_feat: dict[str, dict[str, Any]] = {}
    for sym in ("SOXX", "QQQ", "XLK", "GLD", "TLT", "XLE"):
        c = dfs_1x[sym]["tr_close"].reindex(full_idx)
        r1 = (c / c.shift(1) - 1.0).fillna(0.0)
        rv10 = (r1.rolling(10).std(ddof=1) * np.sqrt(252.0)).fillna(0.0)
        rv12 = compute_vol(c, "rv12").to_numpy(dtype=float)
        rv20 = compute_vol(c, "rv20").to_numpy(dtype=float)
        ema8 = c.ewm(span=8, adjust=False).mean()
        ema20 = c.ewm(span=20, adjust=False).mean()
        ema100 = c.ewm(span=100, adjust=False).mean()
        sma50 = c.rolling(50).mean()
        sma100 = c.rolling(100).mean()
        sma200 = c.rolling(200).mean()

        above_raw = (c > sma200).astype(int)
        cross126 = above_raw.diff().abs().rolling(126).sum().fillna(0.0)
        den126 = c.diff().abs().rolling(126).sum().replace(0.0, np.nan)
        er126 = ((c - c.shift(126)).abs() / den126).fillna(0.3)
        near_hi126 = (c >= 0.96 * c.rolling(126).max()).fillna(False)

        assets_feat[sym] = {
            "series": c,
            "close": c.to_numpy(dtype=float),
            "ret3": (c / c.shift(3) - 1.0).fillna(0.0).to_numpy(dtype=float),
            "ret5": (c / c.shift(5) - 1.0).fillna(0.0).to_numpy(dtype=float),
            "ret10": (c / c.shift(10) - 1.0).fillna(0.0).to_numpy(dtype=float),
            "ret20": (c / c.shift(20) - 1.0).fillna(0.0).to_numpy(dtype=float),
            "ret60": (c / c.shift(60) - 1.0).fillna(0.0).to_numpy(dtype=float),
            "ret126": (c / c.shift(126) - 1.0).fillna(0.0).to_numpy(dtype=float),
            "rv10": rv10.to_numpy(dtype=float),
            "rv12": rv12,
            "rv20": rv20,
            "ema8": ema8.to_numpy(dtype=float),
            "ema20": ema20.to_numpy(dtype=float),
            "ema100": ema100.to_numpy(dtype=float),
            "hi21": c.rolling(21).max().to_numpy(dtype=float),
            "sma50": sma50.to_numpy(dtype=float),
            "sma100": sma100.to_numpy(dtype=float),
            "sma200_na": sma200.isna().to_numpy(dtype=bool),
            "sma200_off": _sma200_hysteresis_off(c, 0.03),
            "v5": vote_target(c).to_numpy(dtype=float),
            "cross126": cross126.to_numpy(dtype=float),
            "er126": er126.to_numpy(dtype=float),
            "near_hi126": near_hi126.to_numpy(dtype=bool),
            "valid100": (c.expanding().count() >= 100).to_numpy(dtype=bool),
        }

    rs_sq = assets_feat["SOXX"]["series"] / assets_feat["QQQ"]["series"]
    rs_s = (rs_sq > rs_sq.rolling(60).mean()).fillna(False).to_numpy(dtype=bool)

    return {
        "full_idx": full_idx,
        "vts_series": vts_full,
        "vts": vts_full.to_numpy(dtype=float),
        "d2_full": d2_full,
        "d10_full": d10_full,
        "rate_hike": rate_hike,
        "br_base": br_base,
        "trb_base": trb_base,
        "trb_detox": trb_detox,
        "rs_s": rs_s,
        "assets": assets_feat,
    }


def _compute_core_leg(
    af: dict[str, Any],
    *,
    vk: str,
    tv: float,
    cap: float,
    is_soxx: bool,
    rs_w: np.ndarray,
    br: np.ndarray,
    vts: np.ndarray,
    use_detox: bool,
    use_peak_brake: bool,
    use_fast_vbot: bool,
    ext_th: float,
    ext_trim: float,
    vbot_mult: float,
    vts_re: float,
    saw_mult: float,
    eq_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rv = af[vk]
    na = af["sma200_na"]
    off = af["sma200_off"]
    c = af["close"]
    sma50 = af["sma50"]
    sma100 = af["sma100"]
    ema20 = af["ema20"]
    ema100 = af["ema100"]

    raw = np.clip(np.where((~na) & (rv > 0.0), tv / np.where(rv > 0.0, rv, 1.0), 0.0), 0.0, cap)

    if use_detox:
        sawtooth = (af["cross126"] >= 4.0) & (af["er126"] < 0.16) & (~af["near_hi126"])
        below_50 = np.where(np.isnan(sma50), False, c < sma50)
        s50_lt_100 = np.where(np.isnan(sma50) | np.isnan(sma100), False, sma50 < sma100)
        deep_bear = off & below_50 & s50_lt_100 & (af["ret126"] < -0.10)
    else:
        sawtooth = np.zeros(len(c), dtype=bool)
        deep_bear = np.zeros(len(c), dtype=bool)

    if use_fast_vbot:
        ab50 = np.where(np.isnan(sma50), False, c > sma50)
        s20g50 = np.where(np.isnan(sma50), False, ema20 > sma50)
        rv_cool1 = af["rv10"] <= 1.10 * np.maximum(af["rv20"], 1e-6)
        rv_cool2 = af["rv10"] <= 1.15 * np.maximum(af["rv20"], 1e-6)
        early_th = off & (~deep_bear) & ab50 & (c > ema20) & (af["ret20"] > 0.03) & rv_cool1 & (vts < vts_re)
        vbot = off & (~deep_bear) & ab50 & s20g50 & rv_cool2 & (vts < vts_re)
        off_mult = np.where(deep_bear, 0.0, np.where(vbot, vbot_mult, np.where(early_th, 0.80, 0.50)))
    else:
        vbot = np.zeros(len(c), dtype=bool)
        off_mult = np.where(deep_bear, 0.0, 0.50)

    raw = np.where(off, raw * off_mult, raw)
    if use_detox:
        raw = np.where(sawtooth, raw * saw_mult, raw)

    if use_peak_brake:
        e100_safe = np.maximum(ema100, 1e-12)
        hi21 = np.where(np.isnan(af["hi21"]), c, af["hi21"])
        ext_ratio = np.maximum(c / e100_safe, hi21 / e100_safe)
        parabolic_crack = (~off) & af["valid100"] & (ext_ratio > ext_th) & (c < ema20) & (af["ret5"] < -0.015)
        b50 = np.where(np.isnan(sma50), False, c < sma50)
        e20_lt_50 = np.where(np.isnan(sma50), False, ema20 < sma50)
        trend_crack = (~off) & af["valid100"] & b50 & e20_lt_50 & (af["ret20"] < -0.02)
        peak_mult = np.where(parabolic_crack, ext_trim, np.where(trend_crack, 0.50, 1.0))
        raw = raw * peak_mult

    if is_soxx:
        raw = np.where(rs_w, raw * 0.50, raw)
        raw = np.where(off & rs_w, 0.0, raw)

    leg_w = np.clip(np.where(br, 0.0, raw) * eq_scale / 3.0, 0.0, 1.0)
    return leg_w, off, deep_bear, vbot


def build_fast_recovery_weights(
    params: dict[str, Any],
    feat: dict[str, Any],
    *,
    target_idx: pd.DatetimeIndex,
    shift_one: bool = True,
) -> pd.DataFrame:
    """Strictly causal weight builder anchored exact on Fam5_Ultra when extensions are False."""
    idx = feat["full_idx"]
    vts = feat["vts"]
    rh = feat["rate_hike"]
    br = feat["br_base"]
    rs_s = feat["rs_s"]
    rs_w = ~rs_s
    af_all = feat["assets"]

    use_detox = bool(params.get("use_detox", True))
    use_peak = bool(params.get("use_peak_brake", True))
    use_vbot = bool(params.get("use_fast_vbot", True))
    use_infl = bool(params.get("use_inflation", True))
    use_short = bool(params.get("use_short", False))

    eq_scale = float(params.get("eq_scale", 1.0))
    ext_th = float(params.get("ext_th", 1.16))
    ext_trim = float(params.get("ext_trim", 0.35))
    vbot_mult = float(params.get("vbot_mult", 0.95))
    vts_re = float(params.get("vts_re", 0.96))
    saw_mult = float(params.get("saw_mult", 0.45))

    ws_f, s_off, _, _ = _compute_core_leg(
        af_all["SOXX"],
        vk="rv20",
        tv=0.92,
        cap=2.8,
        is_soxx=True,
        rs_w=rs_w,
        br=br,
        vts=vts,
        use_detox=use_detox,
        use_peak_brake=use_peak,
        use_fast_vbot=use_vbot,
        ext_th=ext_th,
        ext_trim=ext_trim,
        vbot_mult=vbot_mult,
        vts_re=vts_re,
        saw_mult=saw_mult,
        eq_scale=eq_scale,
    )
    wq_f, _, q_deep_bear, q_vbot = _compute_core_leg(
        af_all["QQQ"],
        vk="rv12",
        tv=0.60,
        cap=3.0,
        is_soxx=False,
        rs_w=rs_w,
        br=br,
        vts=vts,
        use_detox=use_detox,
        use_peak_brake=use_peak,
        use_fast_vbot=use_vbot,
        ext_th=ext_th,
        ext_trim=ext_trim,
        vbot_mult=vbot_mult,
        vts_re=vts_re,
        saw_mult=saw_mult,
        eq_scale=eq_scale,
    )
    wk_f, _, _, _ = _compute_core_leg(
        af_all["XLK"],
        vk="rv12",
        tv=0.60,
        cap=3.0,
        is_soxx=False,
        rs_w=rs_w,
        br=br,
        vts=vts,
        use_detox=use_detox,
        use_peak_brake=use_peak,
        use_fast_vbot=use_vbot,
        ext_th=ext_th,
        ext_trim=ext_trim,
        vbot_mult=vbot_mult,
        vts_re=vts_re,
        saw_mult=saw_mult,
        eq_scale=eq_scale,
    )

    if use_vbot:
        cm = np.where(s_off & rs_w & (~q_vbot), 0.60, 1.0)
    else:
        cm = np.where(s_off & rs_w, 0.60, 1.0)
    wq_f = wq_f * cm
    wk_f = wk_f * cm

    fs = np.where(rs_s, 0.55, 0.25)
    fk = 0.25
    ft = np.where(rs_s, 0.20, 0.50)
    ws, wk, wt = ws_f * fs, wk_f * fk, wq_f * ft
    teq = ws + wk + wt
    dv = np.where(teq > 1.0, teq, 1.0)
    ws, wk, wt = ws / dv, wk / dv, wt / dv
    rem = np.maximum(0.0, 1.0 - (ws + wk + wt))

    g_af = af_all["GLD"]
    g_rv = g_af["rv20"]
    des_g = np.clip(np.where(g_rv > 0.0, 0.30 / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 2.0) * g_af["v5"] / 2.0

    t_af = af_all["TLT"]
    t_rv = t_af["rv20"]
    t_na = t_af["sma200_na"]
    trb = feat["trb_detox"] if use_detox else feat["trb_base"]

    if use_detox:
        g_b50 = np.where(np.isnan(g_af["sma50"]), False, g_af["close"] < g_af["sma50"])
        des_g = np.where(rh & g_b50, des_g * 0.25, des_g)
        g_crash = (g_af["ret10"] < -0.05) & (vts > 1.02)
        des_g = np.where(g_crash, 0.0, des_g)
        t_crash = (t_af["ret10"] < -0.05) & (vts > 1.02)
        trb = trb | t_crash

    des_t = np.clip(np.where((~trb) & (~t_na) & (t_rv > 0.0), 0.45 / np.where(t_rv > 0.0, t_rv, 1.0), 0.0), 0.0, 2.4) * t_af["v5"] / 3.0
    dsum = des_g + des_t
    sc = np.where(dsum > rem, rem / np.where(dsum > 0.0, dsum, 1.0), 1.0)
    w_ugl = des_g * sc
    w_tmf = des_t * sc

    cols: dict[str, np.ndarray] = {
        "SOXL": ws,
        "TQQQ": wt,
        "TECL": wk,
        "UGL": w_ugl,
        "TMF": w_tmf,
    }
    rem_idle = np.maximum(0.0, rem - w_ugl - w_tmf)

    if use_infl:
        x_af = af_all["XLE"]
        x_ab50 = np.where(np.isnan(x_af["sma50"]), False, x_af["close"] > x_af["sma50"])
        x_e20_50 = np.where(np.isnan(x_af["sma50"]), False, x_af["ema20"] > x_af["sma50"])
        x_bull = (rh | trb) & x_ab50 & x_e20_50 & (x_af["ret60"] > 0.03) & (x_af["ret60"] > g_af["ret60"])
        x_rv = np.maximum(x_af["rv20"], 0.12)
        des_x = np.clip(np.where(x_bull & (x_af["rv20"] > 0.0), 0.35 / x_rv, 0.0), 0.0, 0.70)
        w_xle = np.minimum(des_x, rem_idle)
        cols["XLE"] = w_xle
        rem_idle = np.maximum(0.0, rem_idle - w_xle)

    if use_short:
        q_af = af_all["QQQ"]
        q_wf = q_deep_bear & (vts > 1.06) & (q_af["close"] < q_af["ema8"]) & (q_af["ret10"] < -0.05) & (q_af["ret3"] < 0.04)
        cols["PSQ"] = np.where(q_wf, np.minimum(0.35, rem_idle), 0.0)

    df = pd.DataFrame(cols, index=idx)
    out = df.shift(1) if shift_one else df
    return out.reindex(target_idx).fillna(0.0)


def simulate_fast_recovery(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    base_w_df: pd.DataFrame,
    *,
    closed_loop: bool = True,
    soft_dd: float = 0.08,
    hard_dd: float = 0.20,
    m_floor: float = 0.35,
    release_floor: float = 1.00,
    vts_series: pd.Series | None = None,
    band_down: float = 0.11,
    band_up: float = 0.14,
    fee_bps: float = 10.0,
    exec_mode: str = "open",
) -> dict[str, Any]:
    """Strictly causal 1.0x zero-margin simulator with asymmetric DD compression & fast turn-up release."""
    if exec_mode not in {"open", "close"}:
        raise ValueError("exec_mode must be open or close")
    cal = base_w_df.index
    assets = list(base_w_df.columns)
    na = len(assets)
    nd = len(cal)
    f_tr = "tr_open" if exec_mode == "open" else "tr_close"

    px_tr = np.column_stack([asset_dfs[a][f_tr].reindex(cal).to_numpy(dtype=float) for a in assets])
    px_cl = np.column_stack([asset_dfs[a]["tr_close"].reindex(cal).to_numpy(dtype=float) for a in assets])
    s_tr = cash_df[f_tr].reindex(cal).to_numpy(dtype=float)
    s_cl = cash_df["tr_close"].reindex(cal).to_numpy(dtype=float)
    w_raw = np.clip(np.nan_to_num(base_w_df.to_numpy(dtype=float), nan=0.0), 0.0, 1.0)
    rs = w_raw.sum(axis=1)
    over = rs > 1.0
    if np.any(over):
        w_raw[over] /= rs[over, None]

    vts_arr = vts_series.reindex(cal).ffill().fillna(1.0).to_numpy(dtype=float) if vts_series is not None else np.ones(nd, dtype=float)
    eq_idx = [j for j, a in enumerate(assets) if a in {"SOXL", "TECL", "TQQQ"}]

    fee_r = float(fee_bps) * 1e-4
    cash = 1.0
    shares = np.zeros(na, dtype=float)
    s_sh = 0.0
    eq_hist = np.ones(nd, dtype=float)
    eff_w = np.zeros((nd, na), dtype=float)
    peak_eq = 1.0
    eq_ema5 = 1.0
    eq_ema20 = 1.0
    a5 = 2.0 / 6.0
    a20 = 2.0 / 21.0
    rebal_days = 0
    cum_fees = 0.0
    gross_sum = 0.0

    for i in range(nd):
        tw = w_raw[i].copy()
        cl_m = 1.0
        if closed_loop and i > 0:
            lag_eq = eq_hist[i - 1]
            if lag_eq > peak_eq:
                peak_eq = lag_eq
            eq_ema5 = a5 * lag_eq + (1.0 - a5) * eq_ema5
            eq_ema20 = a20 * lag_eq + (1.0 - a20) * eq_ema20
            dd_lag = max(0.0, 1.0 - lag_eq / max(peak_eq, 1e-12))
            vts_lag = vts_arr[i - 1] if exec_mode == "open" else vts_arr[i]

            m_dd = compute_rolling_dd_multiplier(dd_lag, soft_dd=soft_dd, hard_dd=hard_dd, m_floor=m_floor)
            eq_upslope = (lag_eq >= eq_ema5 * 0.998) and (eq_ema5 >= eq_ema20 * 0.995) and (vts_lag < 0.96)
            if dd_lag > 0.015 and eq_upslope:
                cl_m = max(m_dd, release_floor)
            else:
                cl_m = m_dd

            eq_sum = 0.0
            for j in eq_idx:
                eq_sum += tw[j]
            if eq_sum > 1e-9 and abs(cl_m - 1.0) > 1e-9:
                new_eq_sum = min(1.0, eq_sum * cl_m)
                scale_eq = new_eq_sum / eq_sum
                for j in eq_idx:
                    tw[j] *= scale_eq

        st = float(np.sum(tw))
        if st > 1.0:
            tw /= st
        eff_w[i] = tw

        p_row = px_tr[i]
        sp = float(s_tr[i])
        cur_mv = shares * p_row
        eq_now = cash + float(np.sum(cur_mv)) + s_sh * sp

        b_dn_eff = min(band_down, 0.05) if cl_m < 0.88 else band_down
        mask = np.zeros(na, dtype=bool)
        need = False
        for j in range(na):
            tj = float(tw[j])
            if tj <= 1e-9:
                if shares[j] > 0.0:
                    mask[j] = True
                    need = True
            else:
                cw = float(cur_mv[j] / eq_now) if eq_now > 0.0 else 0.0
                if (shares[j] == 0.0 and tj > 0.06) or (cw - tj > b_dn_eff) or (tj - cw > band_up):
                    mask[j] = True
                    need = True

        if need:
            rebal_days += 1
            buys: list[tuple[int, float]] = []
            for j in range(na):
                if not mask[j]:
                    continue
                dj = float(tw[j]) * max(eq_now, 0.0) - float(cur_mv[j])
                if dj < -1e-12:
                    sa = min(-dj, float(cur_mv[j]))
                    fee = sa * fee_r
                    cash += sa - fee
                    cum_fees += fee
                    if sa >= float(cur_mv[j]) - 1e-12 or p_row[j] <= 0.0:
                        shares[j] = 0.0
                    else:
                        shares[j] = max(0.0, shares[j] - sa / float(p_row[j]))
                elif dj > 1e-12 and p_row[j] > 0.0:
                    buys.append((j, dj))

            if buys:
                tb = sum(x for _, x in buys)
                av = cash + s_sh * sp * (1.0 - fee_r)
                nc = tb * (1.0 + fee_r)
                sc = min(1.0, max(0.0, av) / nc) if nc > 0.0 else 1.0
                if cash < tb * sc * (1.0 + fee_r) and s_sh > 0.0 and sp > 0.0:
                    sf = tb * sc * (1.0 + fee_r) - cash
                    ss = min(s_sh * sp, sf / max(1.0 - fee_r, 1e-9))
                    fee_s = ss * fee_r
                    cash += ss - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0 if ss >= s_sh * sp - 1e-12 else max(0.0, s_sh - ss / sp)
                for j, dj in buys:
                    ba = dj * sc
                    if ba <= 1e-12:
                        continue
                    fee = ba * fee_r
                    cash -= ba + fee
                    cum_fees += fee
                    shares[j] += ba / float(p_row[j])

        cur_s = s_sh * sp
        cash_target = max(0.0, cash + cur_s)
        if cash_target <= 1e-12 and s_sh > 0.0:
            fee_s = cur_s * fee_r
            cash += cur_s - fee_s
            cum_fees += fee_s
            s_sh = 0.0
        elif cash < -1e-12 and s_sh > 0.0 and sp > 0.0:
            ss = min(cur_s, -cash / max(1.0 - fee_r, 1e-9))
            if ss > 1e-12:
                fee_s = ss * fee_r
                cash += ss - fee_s
                cum_fees += fee_s
                s_sh = 0.0 if ss >= cur_s - 1e-12 else max(0.0, s_sh - ss / sp)
        elif cash_target > 1e-12 and sp > 0.0 and (
            need
            or (s_sh == 0.0 and cash_target > 0.02 * max(eq_now, 1e-9))
            or abs(cash_target - cur_s) > 0.02 * max(eq_now, 1e-9)
        ):
            ds = cash_target - cur_s
            if ds > 1e-12:
                bs = min(ds, max(0.0, cash / (1.0 + fee_r)))
                if bs > 1e-12:
                    fee_s = bs * fee_r
                    cash -= bs + fee_s
                    cum_fees += fee_s
                    s_sh += bs / sp
            elif ds < -1e-12:
                ss = min(-ds, cur_s)
                if ss > 1e-12:
                    fee_s = ss * fee_r
                    cash += ss - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0 if ss >= cur_s - 1e-12 else max(0.0, s_sh - ss / sp)

        if abs(cash) < 1e-12:
            cash = 0.0
        assert cash >= -1e-9, "1.0x zero-margin account cannot have negative cash"

        mv_risk_cl = float(np.sum(shares * px_cl[i]))
        eq_cl = cash + mv_risk_cl + s_sh * float(s_cl[i])
        eq_hist[i] = eq_cl
        if eq_cl > 0.0:
            gross_sum += mv_risk_cl / eq_cl

    yrs = max((cal[-1] - cal[0]).days / 365.25, 1e-9)
    return {
        "equity": pd.Series(eq_hist, index=cal, name="equity"),
        "equity_arr": eq_hist,
        "effective_weights": pd.DataFrame(eff_w, index=cal, columns=assets),
        "rebal_per_year": round(rebal_days / yrs, 1),
        "avg_risk_expo": round(gross_sum / max(nd, 1), 3),
        "cum_fees": round(cum_fees, 4),
    }


def _build_cash_series(bil_df: pd.DataFrame, shy_df: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    bil_c = bil_df.reindex(cal)
    shy_c = shy_df.reindex(cal)
    out = bil_c.copy()
    na_b = out["tr_close"].isna()
    for col in out.columns:
        out.loc[na_b, col] = shy_c.loc[na_b, col]
    return out


def _eval_equity_suite(
    eq_10: pd.Series,
    eq_07: pd.Series | None,
    rf_10: pd.Series,
    rf_07: pd.Series | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "pre25_2010_2024": compute_comprehensive_risk_metrics(eq_10.loc[:"2024-12-31"], rf_10),
        "holdout_2025_2026": compute_comprehensive_risk_metrics(eq_10.loc["2025-01-01":], rf_10),
        "full_2010_2026": compute_comprehensive_risk_metrics(eq_10, rf_10),
        "modern_2022_2026": compute_comprehensive_risk_metrics(eq_10.loc["2022-01-01":], rf_10),
        "horizon_10x_2010": compute_rolling_10x_horizon_stats(eq_10),
        "top5_underwater_2010": _top_underwater_episodes(eq_10, 5),
    }
    if eq_07 is not None and rf_07 is not None:
        out["full_2007_2026_incl_gfc"] = compute_comprehensive_risk_metrics(eq_07, rf_07)
        out["gfc_2007_2009"] = compute_comprehensive_risk_metrics(eq_07.loc[:"2009-12-31"], rf_07)
    return out


def _build_param_grid(use_short: bool) -> list[dict[str, Any]]:
    dd_tiers = [
        ("T1_Div10", 0.035, 0.10, 0.15, 0.90),
        ("T2_Tight", 0.055, 0.14, 0.25, 0.95),
        ("T3_Bal", 0.080, 0.20, 0.35, 1.00),
        ("T4_Growth", 0.110, 0.26, 0.45, 1.00),
        ("T5_NoDD", 1.000, 1.00, 1.00, 1.00),
    ]
    grid: list[dict[str, Any]] = []
    for eq_sc in (0.55, 0.70, 0.85, 1.00):
        for ext_th in (1.12, 1.16, 1.22):
            for tname, sdd, hdd, mf, rf in dd_tiers:
                for b_dn, b_up in ((0.08, 0.12), (0.11, 0.14)):
                    grid.append(
                        {
                            "use_detox": True,
                            "use_peak_brake": True,
                            "use_fast_vbot": True,
                            "use_inflation": True,
                            "use_short": use_short,
                            "eq_scale": eq_sc,
                            "ext_th": ext_th,
                            "ext_trim": 0.35,
                            "vbot_mult": 0.95,
                            "vts_re": 0.96,
                            "saw_mult": 0.45,
                            "dd_tier": tname,
                            "closed_loop": tname != "T5_NoDD",
                            "soft_dd": sdd,
                            "hard_dd": hdd,
                            "m_floor": mf,
                            "release_floor": rf,
                            "band_down": b_dn,
                            "band_up": b_up,
                        }
                    )
    return grid


def _score_balanced_raw(cagr: float, mdd: float, uw: int) -> tuple[int, float]:
    cal = cagr / max(mdd, 1.0)
    if cagr >= 45.0 and mdd <= 36.0 and uw <= 280:
        return (3, cagr + 12.0 * cal - 0.04 * uw)
    if cagr >= 44.64 and mdd <= 40.0 and uw <= 420:
        return (2, 25.0 * cal + 0.8 * cagr - 0.06 * uw)
    if cagr >= 38.0 and mdd <= 42.0:
        return (1, 30.0 * cal + 0.5 * cagr - 0.08 * uw)
    return (0, 20.0 * cal + cagr - 0.05 * uw)


def _score_div10_raw(cagr: float, mdd: float, uw: int) -> tuple[int, float]:
    cal = cagr / max(mdd, 1.0)
    if uw <= 160 and cagr >= 22.0 and mdd <= 26.0:
        return (3, cagr + 8.0 * cal - 0.05 * uw)
    if uw <= 200 and cagr >= 22.0 and mdd <= 30.0:
        return (2, cagr + 8.0 * cal - 0.10 * uw)
    if uw <= 260 and cagr >= 20.0:
        return (1, cagr + 6.0 * cal - 0.12 * uw)
    return (0, -float(uw) + 0.25 * cagr)


def _run_variant(
    name: str,
    p: dict[str, Any],
    feat: dict[str, Any],
    dfs_10: dict[str, pd.DataFrame],
    cash_10: pd.DataFrame,
    rf_10: pd.Series,
    dfs_20y: dict[str, pd.DataFrame],
    cash_20y: pd.DataFrame,
    rf_20y: pd.Series,
    cal_10: pd.DatetimeIndex,
    cal_20y: pd.DatetimeIndex,
    *,
    exec_mode: str,
    fee_bps: float,
) -> dict[str, Any]:
    shift_one = exec_mode == "open"
    vts_10 = feat["vts_series"].reindex(cal_10)
    vts_20 = feat["vts_series"].reindex(cal_20y)
    if name in {"A0_Fam5_Ultra", "A0b_Fam5_Fortress"}:
        fort = name == "A0b_Fam5_Fortress"
        idx = feat["full_idx"]
        af = feat["assets"]
        w_full = build_fortress_core_weights(
            idx,
            af["SOXX"]["series"],
            af["QQQ"]["series"],
            af["XLK"]["series"],
            af["GLD"]["series"],
            af["TLT"]["series"],
            feat["d2_full"],
            feat["d10_full"],
            feat["vts_series"],
            fortress=fort,
            shift_one=False,
        )
        w10 = (w_full.shift(1) if shift_one else w_full).reindex(cal_10).fillna(0.0)
        w20 = (w_full.shift(1) if shift_one else w_full).reindex(cal_20y).fillna(0.0)
        s10 = simulate_asymmetric_band_etf(
            {c: dfs_10[c] for c in w10.columns},
            cash_10,
            w10,
            max_gross_lev=1.0,
            band_down_pp=0.12,
            band_up_pp=0.15,
            fee_bps=fee_bps,
            margin_rate=0.0,
            exec_mode=exec_mode,
        )
        s20 = simulate_asymmetric_band_etf(
            {c: dfs_20y[c] for c in w20.columns},
            cash_20y,
            w20,
            max_gross_lev=1.0,
            band_down_pp=0.12,
            band_up_pp=0.15,
            fee_bps=fee_bps,
            margin_rate=0.0,
            exec_mode=exec_mode,
        )
        suite = _eval_equity_suite(s10["equity"], s20["equity"], rf_10, rf_20y)
        suite["rebal_per_year"] = s10["rebal_per_year"]
        suite["avg_risk_expo"] = s10.get("avg_risk_expo", round(float(w10.sum(axis=1).mean()), 4))
        suite["cum_fees"] = s10["cum_fees"]
        return {"suite": suite, "sim_10": s10, "w_10": w10}

    w10 = build_fast_recovery_weights(p, feat, target_idx=cal_10, shift_one=shift_one)
    w20 = build_fast_recovery_weights(p, feat, target_idx=cal_20y, shift_one=shift_one)
    kw = dict(
        closed_loop=bool(p.get("closed_loop", False)),
        soft_dd=float(p.get("soft_dd", 0.08)),
        hard_dd=float(p.get("hard_dd", 0.20)),
        m_floor=float(p.get("m_floor", 0.35)),
        release_floor=float(p.get("release_floor", 1.00)),
        band_down=float(p.get("band_down", 0.11)),
        band_up=float(p.get("band_up", 0.14)),
        fee_bps=fee_bps,
        exec_mode=exec_mode,
    )
    s10 = simulate_fast_recovery({c: dfs_10[c] for c in w10.columns}, cash_10, w10, vts_series=vts_10, **kw)
    s20 = simulate_fast_recovery({c: dfs_20y[c] for c in w20.columns}, cash_20y, w20, vts_series=vts_20, **kw)
    suite = _eval_equity_suite(s10["equity"], s20["equity"], rf_10, rf_20y)
    suite["rebal_per_year"] = s10["rebal_per_year"]
    suite["avg_risk_expo"] = s10["avg_risk_expo"]
    suite["cum_fees"] = s10["cum_fees"]
    return {"suite": suite, "sim_10": s10, "w_10": w10}


def _run_prefix_truncation_check(
    label: str,
    params: dict[str, Any],
    dfs_1x_raw: dict[str, pd.DataFrame],
    vix_raw: pd.DataFrame,
    vix3m_raw: pd.DataFrame,
    dgs2_raw: pd.Series,
    dgs10_raw: pd.Series,
    dfs_10_full: dict[str, pd.DataFrame],
    cash_10_full: pd.DataFrame,
    cal_10_full: pd.DatetimeIndex,
    full_w_open: pd.DataFrame,
    full_sim_open: dict[str, Any],
) -> dict[str, Any]:
    cutoffs = ["2014-06-30", "2019-06-28", "2024-06-28"]
    rows: list[dict[str, Any]] = []
    all_passed = True
    for c_str in cutoffs:
        cut_ts = pd.Timestamp(c_str)
        dfs_cut = {k: v.loc[v.index <= cut_ts] for k, v in dfs_1x_raw.items()}
        feat_cut = _build_causal_features(
            dfs_cut,
            vix_raw.loc[vix_raw.index <= cut_ts],
            vix3m_raw.loc[vix3m_raw.index <= cut_ts],
            dgs2_raw.loc[dgs2_raw.index <= cut_ts],
            dgs10_raw.loc[dgs10_raw.index <= cut_ts],
        )
        cal_cut = cal_10_full[cal_10_full <= cut_ts]
        w_cut = build_fast_recovery_weights(params, feat_cut, target_idx=cal_cut, shift_one=True)
        sim_cut = simulate_fast_recovery(
            {c: dfs_10_full[c].loc[:cut_ts] for c in w_cut.columns},
            cash_10_full.loc[:cut_ts],
            w_cut,
            closed_loop=bool(params["closed_loop"]),
            soft_dd=float(params["soft_dd"]),
            hard_dd=float(params["hard_dd"]),
            m_floor=float(params["m_floor"]),
            release_floor=float(params["release_floor"]),
            vts_series=feat_cut["vts_series"].reindex(cal_cut),
            band_down=float(params["band_down"]),
            band_up=float(params["band_up"]),
            fee_bps=10.0,
            exec_mode="open",
        )
        w_ref = full_w_open.loc[cal_cut, w_cut.columns]
        ew_ref = full_sim_open["effective_weights"].loc[cal_cut, w_cut.columns]
        eq_ref = full_sim_open["equity"].loc[cal_cut]
        max_w_diff = float(np.max(np.abs(w_cut.to_numpy() - w_ref.to_numpy())))
        max_ew_diff = float(np.max(np.abs(sim_cut["effective_weights"].to_numpy() - ew_ref.to_numpy())))
        max_eq_diff = float(np.max(np.abs(sim_cut["equity"].to_numpy() - eq_ref.to_numpy())))
        passed = (max_w_diff <= 1e-12) and (max_ew_diff <= 1e-12) and (max_eq_diff <= 1e-12)
        if not passed:
            all_passed = False
        rows.append(
            {
                "cutoff": c_str,
                "max_open_w_diff": max_w_diff,
                "max_eff_w_diff": max_ew_diff,
                "max_equity_diff": max_eq_diff,
                "passed": passed,
            }
        )
    return {"label": label, "atol": 1e-12, "all_passed": all_passed, "cutoffs": rows}


def _eval_wf(
    eq_arr_list: list[np.ndarray],
    grid_records: list[dict[str, Any]],
    wf_bounds: dict[int, tuple[int, int, int, int, int]],
    cal_10: pd.DatetimeIndex,
    days_10: np.ndarray,
    rf_10: pd.Series,
    score_fn: Any,
) -> dict[str, Any]:
    wf_rets: list[pd.Series] = []
    wf_picks: list[dict[str, Any]] = []
    for yr in range(2014, 2027):
        tr0, tr1, tr_days, te0, te1 = wf_bounds[yr]
        best_i = 0
        best_key = (-1, -1e9)
        d_tr = days_10[tr0:tr1]
        for rec in grid_records:
            gi = rec["idx"]
            arr = eq_arr_list[gi]
            m_tr = fast_period_metrics(arr, tr0, tr1, tr_days, with_sharpe=False)
            cagr_tr = float(m_tr["cagr_pct"] or -999.0)
            mdd_tr = float(m_tr["mdd_pct"] or 999.0)
            uw_tr = _fast_uw_cal_days(arr[tr0:tr1], d_tr)
            cand_key = score_fn(cagr_tr, mdd_tr, uw_tr)
            if cand_key > best_key:
                best_key = cand_key
                best_i = gi
        if te1 > te0:
            arr_b = eq_arr_list[best_i]
            yr_r = arr_b[te0:te1] / arr_b[te0 - 1 : te1 - 1] - 1.0
            wf_rets.append(pd.Series(yr_r, index=cal_10[te0:te1]))
            wf_picks.append({"year": yr, "grid_idx": best_i, "dd_tier": grid_records[best_i]["params"]["dd_tier"], "eq_scale": grid_records[best_i]["params"]["eq_scale"], "ext_th": grid_records[best_i]["params"]["ext_th"], "train_score": round(best_key[1], 2)})
    wf_eq = (1.0 + pd.concat(wf_rets).sort_index()).cumprod()
    return {
        "wf_2014_2026": compute_comprehensive_risk_metrics(wf_eq, rf_10.reindex(wf_eq.index)),
        "wf_2025_2026_holdout": compute_comprehensive_risk_metrics(wf_eq.loc["2025-01-01":], rf_10.reindex(wf_eq.loc["2025-01-01":].index)),
        "wf_horizon_10x": compute_rolling_10x_horizon_stats(wf_eq),
        "yearly_picks": wf_picks,
    }


def _perturb_suite(
    base_params: dict[str, Any],
    feat: dict[str, Any],
    dfs_10: dict[str, pd.DataFrame],
    cash_10: pd.DataFrame,
    rf_10: pd.Series,
    cal_10: pd.DatetimeIndex,
) -> list[dict[str, Any]]:
    specs = [
        ("eq_scale", "raw", 0.30, 1.25),
        ("ext_th", "excess1", 1.04, 1.40),
        ("soft_dd", "raw", 0.015, 0.99),
        ("hard_dd", "raw", 0.050, 0.99),
        ("m_floor", "raw", 0.050, 0.99),
        ("vbot_mult", "raw", 0.50, 1.20),
        ("vts_re", "excess1_neg", 0.85, 1.02),
        ("band_down", "raw", 0.03, 0.25),
        ("band_up", "raw", 0.03, 0.25),
    ]
    rows: list[dict[str, Any]] = []
    vts_10 = feat["vts_series"].reindex(cal_10)
    for k, mode, lo, hi in specs:
        bv = float(base_params[k])
        for mult in (0.85, 1.15):
            pt = dict(base_params)
            if mode == "excess1":
                nv = 1.0 + (bv - 1.0) * mult
            elif mode == "excess1_neg":
                nv = 1.0 - (1.0 - bv) * mult
            else:
                nv = bv * mult
            nv = float(np.clip(nv, lo, hi))
            if k == "soft_dd" and nv >= float(pt["hard_dd"]):
                nv = float(pt["hard_dd"]) * 0.85
            if k == "hard_dd" and nv <= float(pt["soft_dd"]):
                nv = float(pt["soft_dd"]) * 1.15
            pt[k] = round(nv, 4)
            w_p = build_fast_recovery_weights(pt, feat, target_idx=cal_10, shift_one=True)
            s_p = simulate_fast_recovery(
                {c: dfs_10[c] for c in w_p.columns},
                cash_10,
                w_p,
                closed_loop=bool(pt["closed_loop"]),
                soft_dd=float(pt["soft_dd"]),
                hard_dd=float(pt["hard_dd"]),
                m_floor=float(pt["m_floor"]),
                release_floor=float(pt["release_floor"]),
                vts_series=vts_10,
                band_down=float(pt["band_down"]),
                band_up=float(pt["band_up"]),
                fee_bps=10.0,
                exec_mode="open",
            )
            m_full = compute_comprehensive_risk_metrics(s_p["equity"], rf_10)
            m_pre = compute_comprehensive_risk_metrics(s_p["equity"].loc[:"2024-12-31"], rf_10)
            m_h = compute_comprehensive_risk_metrics(s_p["equity"].loc["2025-01-01":], rf_10)
            rows.append(
                {
                    "param": k,
                    "delta": "-15%" if mult < 1.0 else "+15%",
                    "base_val": bv,
                    "val": pt[k],
                    "full_cagr": m_full["cagr_pct"],
                    "full_mdd": m_full["mdd_pct"],
                    "full_uw": m_full["max_underwater_cal_days"],
                    "pre25_cagr": m_pre["cagr_pct"],
                    "holdout_cagr": m_h["cagr_pct"],
                }
            )
    return rows


def run_study(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    syms_1x = ["QQQ", "SOXX", "XLK", "SPY", "XLE", "DBC", "GLD", "TLT", "SHY", "BIL"]
    dfs_1x = {s: load_tr_daily(data_dir / f"{s}-1d-tr.feather") for s in syms_1x}
    irx_df = load_tr_daily(data_dir / "IRX-1d-tr.feather")
    vix_df = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_df = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    dgs2_raw = _load_fred_raw(data_dir / "DGS2.csv")
    dgs10_raw = _load_fred_raw(data_dir / "DGS10.csv")

    lev_specs = [
        ("SOXL", "SOXX", 3.0, 0.025),
        ("TECL", "XLK", 3.0, 0.024),
        ("TQQQ", "QQQ", 3.0, 0.025),
        ("TMF", "TLT", 3.0, 0.022),
        ("UGL", "GLD", 2.0, 0.020),
        ("PSQ", "QQQ", -1.0, 0.010),
    ]
    dfs_lev_raw = {sym: load_tr_daily(data_dir / f"{sym}-1d-tr.feather") for sym, _, _, _ in lev_specs}

    cal_10 = dfs_1x["QQQ"].index
    for s in syms_1x:
        cal_10 = cal_10.intersection(dfs_1x[s].index)
    for sym, _, _, _ in lev_specs:
        cal_10 = cal_10.intersection(dfs_lev_raw[sym].index)
    cal_10 = cal_10[cal_10 >= pd.Timestamp("2010-04-01")].sort_values()

    cal_20y = dfs_1x["QQQ"].index
    for s in ("SOXX", "XLK", "SPY", "XLE", "DBC", "GLD", "TLT", "SHY"):
        cal_20y = cal_20y.intersection(dfs_1x[s].index)
    cal_20y = cal_20y.intersection(dfs_lev_raw["PSQ"].index)
    cal_20y = cal_20y[cal_20y >= pd.Timestamp("2007-01-01")].sort_values()

    dfs_10 = {s: dfs_1x[s].reindex(cal_10) for s in syms_1x}
    for sym, _, _, _ in lev_specs:
        dfs_10[sym] = dfs_lev_raw[sym].reindex(cal_10)
    cash_10 = _build_cash_series(dfs_1x["BIL"], dfs_1x["SHY"], cal_10)
    rf_10 = cash_10["tr_close"]

    dfs_20y = {s: dfs_1x[s].reindex(cal_20y) for s in syms_1x if s != "BIL"}
    splice_diag: dict[str, Any] = {}
    for sym, base_sym, lev_v, er_v in lev_specs:
        dfs_20y[sym] = causal_splice_etf(dfs_lev_raw[sym], dfs_1x[base_sym], irx_df["close"], leverage=lev_v, cal=cal_20y, er_drag=er_v)
        _, s_info = splice_inverse_or_lev_etf(dfs_lev_raw[sym], dfs_1x[base_sym], irx_df["close"], leverage=lev_v, cal=cal_20y, default_er=er_v)
        splice_diag[sym] = s_info
    cash_20y = _build_cash_series(dfs_1x["BIL"], dfs_1x["SHY"], cal_20y)
    rf_20y = cash_20y["tr_close"]

    feat = _build_causal_features(dfs_1x, vix_df, vix3m_df, dgs2_raw, dgs10_raw)
    d2_ref = load_dgs2_t1(data_dir / "DGS2.csv", feat["full_idx"]).dropna()
    d10_ref = load_fred_t1(data_dir / "DGS10.csv", feat["full_idx"]).dropna()
    assert np.allclose(feat["d2_full"].loc[d2_ref.index], d2_ref, atol=1e-12)
    assert np.allclose(feat["d10_full"].loc[d10_ref.index], d10_ref, atol=1e-12)

    w_a0_ref = build_fortress_core_weights(
        feat["full_idx"],
        feat["assets"]["SOXX"]["series"],
        feat["assets"]["QQQ"]["series"],
        feat["assets"]["XLK"]["series"],
        feat["assets"]["GLD"]["series"],
        feat["assets"]["TLT"]["series"],
        feat["d2_full"],
        feat["d10_full"],
        feat["vts_series"],
        fortress=False,
        shift_one=False,
    ).shift(1).reindex(cal_10).fillna(0.0)
    w_a0_ours = build_fast_recovery_weights(
        {"use_detox": False, "use_peak_brake": False, "use_fast_vbot": False, "use_inflation": False, "use_short": False, "eq_scale": 1.0},
        feat,
        target_idx=cal_10,
        shift_one=True,
    )
    a0_parity_diff = float(np.max(np.abs(w_a0_ref.to_numpy() - w_a0_ours.to_numpy())))
    assert a0_parity_diff <= 1e-12, f"A0 Fam5_Ultra parity diff {a0_parity_diff}"

    orig_funding = E.LONG_FUNDING_PER_DAY
    try:
        okx_res = run_okx_benchmark(dfs_1x["QQQ"], dfs_1x["GLD"])
    finally:
        E.LONG_FUNDING_PER_DAY = orig_funding
    okx_10 = okx_res["equity"].reindex(cal_10).ffill().dropna()
    okx_07 = okx_res["equity"].reindex(cal_20y).ffill().dropna()

    r_f5_c = _run_variant("A0_Fam5_Ultra", {}, feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode="close", fee_bps=5.0)
    r_f5_o = _run_variant("A0_Fam5_Ultra", {}, feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode="open", fee_bps=10.0)
    r_ft_c = _run_variant("A0b_Fam5_Fortress", {}, feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode="close", fee_bps=5.0)
    r_ft_o = _run_variant("A0b_Fam5_Fortress", {}, feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode="open", fee_bps=10.0)

    baselines = {
        "OKX_Live_Basket_Sim": _eval_equity_suite(okx_10, okx_07, rf_10, rf_20y),
        "QQQ_1x_BH": _eval_equity_suite(dfs_10["QQQ"]["tr_close"], dfs_20y["QQQ"]["tr_close"], rf_10, rf_20y),
        "SOXL_3x_BH": _eval_equity_suite(dfs_10["SOXL"]["tr_close"], dfs_20y["SOXL"]["tr_close"], rf_10, rf_20y),
        "Fam5_Ultra_Close5bp": r_f5_c["suite"],
        "Fam5_Ultra_Open10bp": r_f5_o["suite"],
        "Fam5_Fortress_Close5bp": r_ft_c["suite"],
        "Fam5_Fortress_Open10bp": r_ft_o["suite"],
    }

    p_base_openloop = {"use_detox": True, "use_peak_brake": True, "use_fast_vbot": True, "use_inflation": True, "use_short": False, "eq_scale": 1.0, "ext_th": 1.16, "ext_trim": 0.35, "vbot_mult": 0.95, "vts_re": 0.96, "saw_mult": 0.45, "closed_loop": False, "band_down": 0.11, "band_up": 0.14}
    r_a4_o = _run_variant("A4", p_base_openloop, feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode="open", fee_bps=10.0)
    r_a4b_o = _run_variant("A4b", dict(p_base_openloop, use_short=True), feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode="open", fee_bps=10.0)
    m4_pre = r_a4_o["suite"]["pre25_2010_2024"]
    m4b_pre = r_a4b_o["suite"]["pre25_2010_2024"]
    best_use_short = (
        m4b_pre["cagr_pct"] > m4_pre["cagr_pct"]
        and m4b_pre["max_underwater_cal_days"] <= m4_pre["max_underwater_cal_days"]
        and m4b_pre["calmar"] > m4_pre["calmar"]
    )

    grid = _build_param_grid(best_use_short)
    i_pre_end = int(cal_10.searchsorted(pd.Timestamp("2024-12-31"), side="right"))
    days_10 = (cal_10.to_numpy().astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(int)
    vts_10 = feat["vts_series"].reindex(cal_10)

    w_cache: dict[tuple[float, float], pd.DataFrame] = {}
    grid_records: list[dict[str, Any]] = []
    eq_arr_list: list[np.ndarray] = []

    for gi, p in enumerate(grid):
        key_w = (float(p["eq_scale"]), float(p["ext_th"]))
        if key_w not in w_cache:
            w_cache[key_w] = build_fast_recovery_weights(p, feat, target_idx=cal_10, shift_one=True)
        w_o = w_cache[key_w]
        sim_o = simulate_fast_recovery(
            {c: dfs_10[c] for c in w_o.columns},
            cash_10,
            w_o,
            closed_loop=bool(p["closed_loop"]),
            soft_dd=float(p["soft_dd"]),
            hard_dd=float(p["hard_dd"]),
            m_floor=float(p["m_floor"]),
            release_floor=float(p["release_floor"]),
            vts_series=vts_10,
            band_down=float(p["band_down"]),
            band_up=float(p["band_up"]),
            fee_bps=10.0,
            exec_mode="open",
        )
        arr_o = sim_o["equity_arr"]
        eq_arr_list.append(arr_o)
        m_pre = compute_comprehensive_risk_metrics(sim_o["equity"].iloc[:i_pre_end], rf_10.iloc[:i_pre_end])
        m_full = compute_comprehensive_risk_metrics(sim_o["equity"], rf_10)
        m_hold = compute_comprehensive_risk_metrics(sim_o["equity"].iloc[i_pre_end:], rf_10.iloc[i_pre_end:])
        sb = _score_balanced_raw(m_pre["cagr_pct"], m_pre["mdd_pct"], m_pre["max_underwater_cal_days"])
        sd = _score_div10_raw(m_pre["cagr_pct"], m_pre["mdd_pct"], m_pre["max_underwater_cal_days"])
        grid_records.append(
            {
                "idx": gi,
                "params": p,
                "pre25": m_pre,
                "holdout_diag": m_hold,
                "full_diag": m_full,
                "bal_key": [sb[0], round(sb[1], 3)],
                "div10_key": [sd[0], round(sd[1], 3)],
            }
        )

    bal_rec = max(grid_records, key=lambda r: tuple(r["bal_key"]))
    div10_rec = max(grid_records, key=lambda r: tuple(r["div10_key"]))
    bal_params = dict(bal_rec["params"])
    div10_params = dict(div10_rec["params"])

    pareto_buckets: list[dict[str, Any]] = []
    for uw_cap in (120, 160, 220, 300, 9999):
        sub = [r for r in grid_records if r["pre25"]["max_underwater_cal_days"] <= uw_cap]
        if sub:
            best_r = max(sub, key=lambda r: (r["pre25"]["cagr_pct"], r["pre25"]["calmar"]))
            pareto_buckets.append(
                {
                    "pre25_uw_cap": uw_cap,
                    "params": best_r["params"],
                    "pre25": best_r["pre25"],
                    "holdout": best_r["holdout_diag"],
                    "full": best_r["full_diag"],
                }
            )

    wf_bounds: dict[int, tuple[int, int, int, int, int]] = {}
    for yr in range(2014, 2027):
        tr1 = int(cal_10.searchsorted(pd.Timestamp(f"{yr - 1}-12-31"), side="right"))
        tr_days = max((cal_10[tr1 - 1] - cal_10[0]).days, 1)
        te0 = int(cal_10.searchsorted(pd.Timestamp(f"{yr}-01-01"), side="left"))
        te1 = int(cal_10.searchsorted(pd.Timestamp(f"{yr}-12-31"), side="right"))
        wf_bounds[yr] = (0, tr1, tr_days, te0, te1)

    wf_summary = {
        "wf_balanced": _eval_wf(eq_arr_list, grid_records, wf_bounds, cal_10, days_10, rf_10, _score_balanced_raw),
        "wf_ultra_short_uw": _eval_wf(eq_arr_list, grid_records, wf_bounds, cal_10, days_10, rf_10, _score_div10_raw),
    }

    b_dn_c = float(bal_params["band_down"])
    b_up_c = float(bal_params["band_up"])
    ab_specs: list[tuple[str, dict[str, Any]]] = [
        ("A0_Fam5_Ultra", {}),
        ("A0b_Fam5_Fortress", {}),
        ("A1_Detox_SoftSawtooth", {"use_detox": True, "use_peak_brake": False, "use_fast_vbot": False, "use_inflation": False, "use_short": False, "eq_scale": 1.0, "saw_mult": 0.45, "closed_loop": False, "band_down": b_dn_c, "band_up": b_up_c}),
        ("A2_Plus_ParabolicTrim", {"use_detox": True, "use_peak_brake": True, "use_fast_vbot": False, "use_inflation": False, "use_short": False, "eq_scale": 1.0, "ext_th": bal_params["ext_th"], "ext_trim": 0.35, "saw_mult": 0.45, "closed_loop": False, "band_down": b_dn_c, "band_up": b_up_c}),
        ("A3_Plus_ConfirmedVBot", {"use_detox": True, "use_peak_brake": True, "use_fast_vbot": True, "use_inflation": False, "use_short": False, "eq_scale": 1.0, "ext_th": bal_params["ext_th"], "ext_trim": 0.35, "vbot_mult": 0.95, "vts_re": 0.96, "saw_mult": 0.45, "closed_loop": False, "band_down": b_dn_c, "band_up": b_up_c}),
        ("A4_Plus_Inflation_XLE", {"use_detox": True, "use_peak_brake": True, "use_fast_vbot": True, "use_inflation": True, "use_short": False, "eq_scale": 1.0, "ext_th": bal_params["ext_th"], "ext_trim": 0.35, "vbot_mult": 0.95, "vts_re": 0.96, "saw_mult": 0.45, "closed_loop": False, "band_down": b_dn_c, "band_up": b_up_c}),
        ("A4b_Short_PSQ_Counterexample", {"use_detox": True, "use_peak_brake": True, "use_fast_vbot": True, "use_inflation": True, "use_short": True, "eq_scale": 1.0, "ext_th": bal_params["ext_th"], "ext_trim": 0.35, "vbot_mult": 0.95, "vts_re": 0.96, "saw_mult": 0.45, "closed_loop": False, "band_down": b_dn_c, "band_up": b_up_c}),
        ("A5_Balanced_Champion", bal_params),
        ("A6_Ultra_Short_UW_Div10", div10_params),
    ]

    ablations: list[dict[str, Any]] = []
    saved_runs: dict[str, dict[str, Any]] = {}
    for vname, vp in ab_specs:
        ro = _run_variant(vname, vp, feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode="open", fee_bps=10.0)
        rc = _run_variant(vname, vp, feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode="close", fee_bps=5.0)
        saved_runs[vname] = ro
        ablations.append({"variant": vname, "params": vp, "t1_open_10bp": ro["suite"], "close_5bp": rc["suite"]})

    def _exec_audit(vname: str, vp: dict[str, Any]) -> dict[str, Any]:
        out_ea: dict[str, Any] = {}
        for lbl, em, fb in [("close_5bp", "close", 5.0), ("t1_open_5bp", "open", 5.0), ("t1_open_10bp", "open", 10.0), ("t1_open_15bp", "open", 15.0)]:
            out_ea[lbl] = _run_variant(vname, vp, feat, dfs_10, cash_10, rf_10, dfs_20y, cash_20y, rf_20y, cal_10, cal_20y, exec_mode=em, fee_bps=fb)["suite"]
        return out_ea

    bal_exec_audit = _exec_audit("A5_Balanced_Champion", bal_params)
    div10_exec_audit = _exec_audit("A6_Ultra_Short_UW_Div10", div10_params)
    perturb_bal = _perturb_suite(bal_params, feat, dfs_10, cash_10, rf_10, cal_10)
    perturb_div10 = _perturb_suite(div10_params, feat, dfs_10, cash_10, rf_10, cal_10)

    chk_bal = _run_prefix_truncation_check(
        "A5_Balanced_Champion",
        bal_params,
        dfs_1x,
        vix_df,
        vix3m_df,
        dgs2_raw,
        dgs10_raw,
        dfs_10,
        cash_10,
        cal_10,
        saved_runs["A5_Balanced_Champion"]["w_10"],
        saved_runs["A5_Balanced_Champion"]["sim_10"],
    )
    chk_div10 = _run_prefix_truncation_check(
        "A6_Ultra_Short_UW_Div10",
        div10_params,
        dfs_1x,
        vix_df,
        vix3m_df,
        dgs2_raw,
        dgs10_raw,
        dfs_10,
        cash_10,
        cal_10,
        saved_runs["A6_Ultra_Short_UW_Div10"]["w_10"],
        saved_runs["A6_Ultra_Short_UW_Div10"]["sim_10"],
    )
    assert chk_bal["all_passed"] and chk_div10["all_passed"], "Prefix-truncation causality check failed"

    summary = _sanitize_json(
        {
            "runtime_seconds": round(time.time() - t0, 2),
            "asof": str(cal_10[-1].date()),
            "real_start": str(cal_10[0].date()),
            "gfc_start": str(cal_20y[0].date()),
            "available_assets": sorted(dfs_10.keys()),
            "a0_fam5_parity_max_diff": a0_parity_diff,
            "pre25_psq_short_accepted": best_use_short,
            "splice_calibration_diag": splice_diag,
            "optional_breadth_sensor": _load_optional_breadth_sensor(),
            "grid_count": len(grid),
            "selected_balanced_pre25": bal_params,
            "selected_ultra_short_uw_pre25": div10_params,
            "pre25_pareto_frontier": pareto_buckets,
            "baselines": baselines,
            "ablations": ablations,
            "balanced_execution_audit": bal_exec_audit,
            "ultra_short_uw_execution_audit": div10_exec_audit,
            "walk_forward_oos_2014_2026": wf_summary,
            "perturbation_pm15_balanced": perturb_bal,
            "perturbation_pm15_div10": perturb_div10,
            "causality_prefix_truncation_check": {
                "all_passed": chk_bal["all_passed"] and chk_div10["all_passed"],
                "atol": 1e-12,
                "balanced": chk_bal,
                "ultra_short_uw": chk_div10,
            },
        }
    )
    if save_json:
        out_path = DEFAULT_OUT_JSON if data_dir == DEFAULT_DATA_DIR else (data_dir / "fp_fast_recovery.json")
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _fmt_m(m: dict[str, Any]) -> str:
    cagr = m["cagr_pct"]
    mdd = m["mdd_pct"]
    uw = m["max_underwater_cal_days"]
    cal = m["calmar"]
    return f"CAGR={cagr:5.2f}% MDD={mdd:5.2f}% UW={uw:4d}d Cal={cal:4.2f}"


def print_report(summary: dict[str, Any]) -> None:
    r_start = summary["real_start"]
    asof = summary["asof"]
    g_cnt = summary["grid_count"]
    rt_s = summary["runtime_seconds"]
    psq_acc = summary["pre25_psq_short_accepted"]
    print(f"Real Range: {r_start} -> {asof} | Grid={g_cnt} | PSQ_Accepted={psq_acc} | Runtime={rt_s}s")
    print("Balanced Pre25 Params:", json.dumps(summary["selected_balanced_pre25"]))
    print("Div10 Pre25 Params:", json.dumps(summary["selected_ultra_short_uw_pre25"]))

    print("\n=== BASELINES (2010-2026 Real ETFs) ===")
    for name, b in summary["baselines"].items():
        full_s = _fmt_m(b["full_2010_2026"])
        pre_s = _fmt_m(b["pre25_2010_2024"])
        hold_s = _fmt_m(b["holdout_2025_2026"])
        h10 = b["horizon_10x_2010"]["median_yrs"]
        print(f"  {name:24s} | Full: {full_s} | Pre25: {pre_s} | Hold: {hold_s} | 10x={h10}y")

    print("\n=== MECHANISM ABLATION LADDER (T+1 Open + 10bp vs Close + 5bp) ===")
    for ab in summary["ablations"]:
        vn = ab["variant"]
        to = ab["t1_open_10bp"]
        tc = ab["close_5bp"]
        o_full = _fmt_m(to["full_2010_2026"])
        o_pre = _fmt_m(to["pre25_2010_2024"])
        o_hold = _fmt_m(to["holdout_2025_2026"])
        c_full = _fmt_m(tc["full_2010_2026"])
        h10_o = to["horizon_10x_2010"]["median_yrs"]
        gfc_mdd = to["full_2007_2026_incl_gfc"]["mdd_pct"]
        r_yr = to["rebal_per_year"]
        pad = ""
        print(f"  {vn:28s} | Open10bp Full [{o_full}] Pre25 [{o_pre}] Hold [{o_hold}] GFC_MDD={gfc_mdd:5.2f}% 10x={h10_o}y")
        print(f"  {pad:28s} | Close5bp Full [{c_full}] | Rebal/yr={r_yr}")

    print("\n=== PRE-2025 CAUSAL PARETO FRONTIER (T+1 Open + 10bp) ===")
    for row in summary["pre25_pareto_frontier"]:
        cap_v = row["pre25_uw_cap"]
        p_s = _fmt_m(row["pre25"])
        h_s = _fmt_m(row["holdout"])
        f_s = _fmt_m(row["full"])
        eq_sc = row["params"]["eq_scale"]
        tier = row["params"]["dd_tier"]
        print(f"  UW<={cap_v:4d}d ({tier}, eq={eq_sc}) | Pre25: {p_s} | Hold: {h_s} | Full: {f_s}")

    wf = summary["walk_forward_oos_2014_2026"]
    print("\n=== EXPANDING WALK-FORWARD OOS (2014-2026, T+1 Open 10bp) ===")
    for k in ("wf_balanced", "wf_ultra_short_uw"):
        w = wf[k]
        w_f = _fmt_m(w["wf_2014_2026"])
        w_h = _fmt_m(w["wf_2025_2026_holdout"])
        w_med = w["wf_horizon_10x"]["median_yrs"]
        print(f"  {k:20s} | 2014+ WF: {w_f} | Hold25: {w_h} | 10x={w_med}y")

    cc = summary["causality_prefix_truncation_check"]
    atol_v = cc["atol"]
    all_p = cc["all_passed"]
    print(f"\n=== CAUSALITY PREFIX-TRUNCATION CHECK (atol={atol_v}): PASS={all_p} ===")


def main() -> int:
    p = argparse.ArgumentParser(description="First-principles fast-recovery 1.0x multi-regime ETF engine v2.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()
    summary = run_study(Path(args.data_dir), save_json=not args.no_save)
    print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
