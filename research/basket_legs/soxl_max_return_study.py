"""SOXL 机制极限收益优化研究：在回撤不增加的前提下最大化长期复利收益。

核心对照基线（100% 真实 ETF 2010-04-01 ~ 2026-12-04，$10,000 起步，5bp 盘尾执行）：
  * Base_Strict (M2 SOXL 严控版):   CAGR 38.9% | MDD 42.8% | $10k → $2.39M (10x 目标 ≈ $23.92M / 59.4% CAGR)
  * Base_Balanced (M2 SOXL 均衡版): CAGR 43.3% | MDD 46.7% | $10k → $4.05M (10x 目标 ≈ $40.52M / 64.5% CAGR)

测试 4 类无融资现金账户（max_gross_lev = 1.0x，0 融资息）机制突破路线：
  * Fam 1 (PureSOXL_Unlock3x_Asym): 强趋势解锁 100% SOXL (3x) + 快降慢升波动与非对称死区
  * Fam 2 (PureSOXL_3D_Gold_TMF):   SOXL + 双逆周期凸性防线 (UGL 黄金 + 利率刹车门控 TMF 长债) + BIL
  * Fam 3 (PureSOXL_BullBear_SOXS): 在 Fam 2 基础上叠加极端芯片崩盘战术空头 SOXS（严控仅崩盘窗口启用，不长期损耗）
  * Fam 4 (SOXL_TechRelay_3D):      当 SOXX 跑输或跌破均线时，权益仓不闲置在 1.4% 现金，而是动量接力给强趋势科技/纳指 3x ETF (TECL / TQQQ) + UGL/TMF/PSQ 防线
"""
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

from research.basket_legs.broker_beat_email_study import (  # noqa: E402
    _f,
    _run_wf,
    build_broker_weights,
    splice_leveraged_etf,
)
from research.basket_legs.mdd30_optimizer import (  # noqa: E402
    _build_macro_brakes,
    compute_vol,
    load_fred_t1,
    precompute_sim_prices,
    simulate_multi_asset_etf,
    top_drawdown_episodes,
)
from research.basket_legs.qqq_shy_param_search import (  # noqa: E402
    _sma200_hysteresis_off,
    load_dgs2_t1,
)
from research.basket_legs.soxl_mechanism_study import (  # noqa: E402
    eval_soxl_splits,
    precompute_soxl_bounds,
    simulate_asymmetric_band_etf,
)
from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
    period_metrics,
)
from strategy.trend_vote import vote_target  # noqa: E402


def splice_inverse_or_lev_etf(
    real_df: pd.DataFrame,
    base_df: pd.DataFrame,
    irx_daily: pd.Series,
    *,
    leverage: float,
    cal: pd.DatetimeIndex,
    default_er: float = 0.0095,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """支持正向杠杆与反向杠杆 (-3x SOXS/SQQQ) 的上市前实测拖拽校准拼接，上市日之后 100% 保留真 K 线。"""
    if leverage > 0.0:
        return splice_leveraged_etf(real_df, base_df, irx_daily, leverage=leverage, cal=cal, default_er=default_er)

    base_c = base_df["tr_close"].reindex(cal)
    base_o = base_df["tr_open"].reindex(cal)
    base_h = base_df["high"].reindex(cal) * (base_c / base_df["close"].reindex(cal))
    base_l = base_df["tr_low"].reindex(cal)
    irx_d = (irx_daily.reindex(cal).ffill().fillna(2.0).clip(lower=0.0) / 100.0) / 252.0

    real_r = real_df.reindex(cal)
    first_valid = real_r["tr_close"].first_valid_index()
    assert first_valid is not None, "inverse ETF has no overlapping valid dates"
    split_pos = int(cal.get_loc(first_valid))

    r_base = base_c.pct_change().fillna(0.0).to_numpy(dtype=float)
    r_irx = irx_d.to_numpy(dtype=float)
    r_real = real_r["tr_close"].pct_change().fillna(0.0).to_numpy(dtype=float)

    sl = slice(split_pos + 1, len(cal))
    # 反向杠杆 ETF (-3x): 持有现金抵押品，理论日收益 ≈ -3 * r_base + (+2) * r_irx - drag
    cash_mult = abs(leverage) - 1.0
    raw_theo = leverage * r_base[sl] + cash_mult * r_irx[sl]
    daily_diff = raw_theo - r_real[sl]
    ann_drag = float(np.mean(daily_diff) * 252.0)
    track_vol = float(np.std(daily_diff, ddof=1) * np.sqrt(252.0))
    use_drag = ann_drag if abs(ann_drag) < 0.08 else default_er

    tr_close = real_r["tr_close"].to_numpy(dtype=float).copy()
    tr_open = real_r["tr_open"].to_numpy(dtype=float).copy()
    tr_low = real_r["tr_low"].to_numpy(dtype=float).copy()
    cur_c = float(real_r["tr_close"].iloc[split_pos])
    bo_ratio = (base_o / base_c).fillna(1.0).to_numpy(dtype=float)
    bh_ratio = (base_h / base_c).fillna(1.0).to_numpy(dtype=float)

    for i in range(split_pos - 1, -1, -1):
        r_step = np.clip(leverage * r_base[i + 1] + cash_mult * r_irx[i + 1] - use_drag / 252.0, -0.90, 2.0)
        cur_c = cur_c / (1.0 + r_step)
        tr_close[i] = cur_c
        tr_open[i] = cur_c * float(np.clip(1.0 + leverage * (bo_ratio[i] - 1.0), 0.15, 3.0))
        tr_low[i] = cur_c * float(np.clip(1.0 + leverage * (bh_ratio[i] - 1.0), 0.08, 1.0))

    cum_real = float(tr_close[-1] / tr_close[split_pos])
    yrs_real = max((cal[-1] - first_valid).days / 365.25, 1.0)
    real_cagr = (cum_real ** (1.0 / yrs_real) - 1.0) * 100.0
    spliced_df = pd.DataFrame(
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
    info = {
        "real_start": str(first_valid.date()),
        "real_bars": len(cal) - split_pos,
        "spliced_pre_bars": split_pos,
        "real_cagr_pct": round(real_cagr, 2),
        "measured_ann_drag_pct": round(ann_drag * 100.0, 2),
        "daily_tracking_err_ann_pct": round(track_vol * 100.0, 2),
    }
    return spliced_df, info


def _compute_defensive_convexity(
    rem: np.ndarray,
    *,
    def_mode: str,
    tmf_tv: float,
    pre: dict[str, Any],
    idx: pd.DatetimeIndex,
    base_cols: dict[str, np.ndarray],
) -> pd.DataFrame:
    """在空仓或低杠杆剩余空间内，配置黄金 UGL/GLD 与利率门控长债 TMF，不触发加息熊踩雷。"""
    cols = dict(base_cols)
    g_rv = pre["vols"]["GLD"]["rv20"]
    wg1x = np.clip(np.where(g_rv > 0.0, 0.16 / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 1.0) * pre["gld_sig"]["v5"]

    if def_mode == "GLD_0.16":
        cols["GLD"] = np.minimum(wg1x, rem)
        return pd.DataFrame(cols, index=idx)

    w_ugl = np.minimum(wg1x / 2.0, rem)
    cols["UGL"] = w_ugl
    rem2 = np.maximum(0.0, rem - w_ugl)

    if def_mode in {"UGL_TMF_any", "UGL_TMF_bear"}:
        t_rv = pre["vols"]["TLT"]["rv20"]
        t_ok = (~pre["tlt_rate_brake"]) & (~pre["tlt_sma_na"])
        if def_mode == "UGL_TMF_bear":
            t_ok = t_ok & pre["defensive_tmf_gate"]
        w_tmf_raw = np.where(t_ok & (t_rv > 0.0), float(tmf_tv) / np.where(t_rv > 0.0, t_rv, 1.0), 0.0)
        w_tmf = np.minimum(np.clip(w_tmf_raw, 0.0, 1.0) * pre["tlt_sig"]["v5"] / 3.0, rem2)
        cols["TMF"] = w_tmf
    elif def_mode != "UGL_only":
        raise ValueError(f"unknown def_mode: {def_mode}")
    return pd.DataFrame(cols, index=idx)


def _compute_co_convexity(
    rem: np.ndarray,
    *,
    gold_tv: float,
    gold_cap: float,
    tmf_tv: float,
    tmf_cap: float,
    co_share: bool,
    pre: dict[str, Any],
    idx: pd.DatetimeIndex,
    base_cols: dict[str, np.ndarray],
    gold_etf: str = "UGL",
    use_tmf: bool = True,
) -> pd.DataFrame:
    """解除 1x 防守上限并通过共担比例将剩余现金在黄金 UGL/GLD 与利率门控长债 TMF 间平衡配置。"""
    cols = dict(base_cols)
    g_rv = pre["vols"]["GLD"]["rv20"]
    g_safe = np.where(g_rv > 0.0, g_rv, 1.0)
    if gold_etf == "NONE":
        des_g = np.zeros_like(rem)
    elif gold_etf == "GLD":
        des_g = np.clip(np.where(g_rv > 0.0, float(gold_tv) / g_safe, 0.0), 0.0, 1.0) * pre["gld_sig"]["v5"]
    else:
        des_g = np.clip(np.where(g_rv > 0.0, float(gold_tv) / g_safe, 0.0), 0.0, float(gold_cap)) * pre["gld_sig"]["v5"] / 2.0

    if use_tmf:
        t_rv = pre["vols"]["TLT"]["rv20"]
        t_safe = np.where(t_rv > 0.0, t_rv, 1.0)
        t_ok = (~pre["tlt_rate_brake"]) & (~pre["tlt_sma_na"])
        des_t = np.clip(np.where(t_ok & (t_rv > 0.0), float(tmf_tv) / t_safe, 0.0), 0.0, float(tmf_cap)) * pre["tlt_sig"]["v5"] / 3.0
    else:
        des_t = np.zeros_like(rem)

    if co_share:
        dsum = des_g + des_t
        scale = np.where(dsum > rem, rem / np.where(dsum > 0.0, dsum, 1.0), 1.0)
        w_g = des_g * scale
        w_t = des_t * scale
    else:
        w_g = np.minimum(des_g, rem)
        w_t = np.minimum(des_t, np.maximum(0.0, rem - w_g))

    if gold_etf != "NONE":
        cols[gold_etf] = w_g
    if use_tmf:
        cols["TMF"] = w_t
    return pd.DataFrame(cols, index=idx)


def build_max_return_weights(
    fam: str,
    params: dict[str, Any],
    pre: dict[str, Any],
    *,
    shift_one: bool = False,
) -> pd.DataFrame:
    """构造 4 类高收益控制回撤策略家族的严格无前视每日权重矩阵（总权重 <= 1.0）。"""
    idx = pre["index"]
    n = len(idx)

    if fam in {"Base_Strict", "Base_Balanced"}:
        br = pre["brakes"]["vts105"]
        rv = pre["vols"]["SOXX"]["rv20"]
        tv = 0.65 if fam == "Base_Strict" else 0.75
        wq = np.clip(np.where((~pre["soxx_sma_na"]) & (rv > 0.0), tv / np.where(rv > 0.0, rv, 1.0), 0.0), 0.0, 2.5)
        wq = np.where(pre["soxx_off"], wq * 0.50, wq)
        rs_w = ~pre["rs_above"]["60"]
        wq = np.where(rs_w, wq * 0.50, wq)
        if fam == "Base_Strict":
            wq = np.where(pre["soxx_off"] & rs_w, 0.0, np.where(pre["soxx_b50"] & rs_w, wq * 0.50, wq))
        wq = np.where(br, 0.0, wq)
        w_s = np.clip(wq / 3.0, 0.0, 1.0)
        rem = np.maximum(0.0, 1.0 - w_s)
        g_rv = pre["vols"]["GLD"]["rv20"]
        wg1x = np.clip(np.where(g_rv > 0.0, 0.14 / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 1.0) * pre["gld_sig"]["v5"]
        df = pd.DataFrame({"SOXL": w_s, "UGL": np.minimum(wg1x / 2.0, rem)}, index=idx)

    elif fam in {"Fam1_Unlock3x", "Fam2_3D_TMF", "Fam3_BullBear_SOXS"}:
        br = pre["brakes"][params["mac"]]
        rv = pre["vols"]["SOXX"][params["vk"]]
        lcap = float(params.get("lev_cap", 3.0))
        wq = np.clip(np.where((~pre["soxx_sma_na"]) & (rv > 0.0), float(params["tv"]) / np.where(rv > 0.0, rv, 1.0), 0.0), 0.0, lcap)
        rs_w = ~pre["rs_above"][str(params["rs_win"])]
        wq = np.where(pre["soxx_off"], wq * 0.50, wq)
        wq = np.where(rs_w, wq * float(params.get("rs_mult", 0.50)), wq)
        db = params["dbl_bear"]
        if db == "zero":
            wq = np.where(pre["soxx_off"] & rs_w, 0.0, wq)
        elif db == "zero_or_b50":
            wq = np.where(pre["soxx_off"] & rs_w, 0.0, np.where(pre["soxx_b50"] & rs_w, wq * 0.50, wq))
        wq = np.where(br, 0.0, wq)
        w_s = np.clip(wq / 3.0, 0.0, 1.0)

        base_cols: dict[str, np.ndarray] = {"SOXL": w_s}
        used = w_s.copy()
        if fam == "Fam3_BullBear_SOXS":
            crash_gate = (
                (~pre["soxx_sma_na"])
                & (w_s <= 1e-12)
                & pre["soxx_off"]
                & pre["soxx_b50"]
                & (pre["vix_ts_arr"] > float(params["vts_crash"]))
                & (pre["soxx_ret20"] < -0.08)
            )
            w_soxs = np.where(crash_gate, float(params["w_soxs"]), 0.0)
            base_cols["SOXS"] = w_soxs
            used = used + w_soxs

        rem = np.maximum(0.0, 1.0 - used)
        df = _compute_defensive_convexity(
            rem, def_mode=params["def_mode"], tmf_tv=float(params.get("tmf_tv", 0.25)), pre=pre, idx=idx, base_cols=base_cols
        )

    elif fam == "Fam4_TechRelay":
        br = pre["brakes"][params["mac"]]
        vk_s = params["vk"]
        vk_q = params.get("vk_q", "rv12")
        tv_s = float(params["tv_soxl"])
        tv_t = float(params["tv_tech"])
        cap_s = float(params.get("cap_s", 2.7))

        # SOXX 驱动 SOXL（受 RS 相对强弱与 SMA200 控制）
        rv_s = pre["vols"]["SOXX"][vk_s]
        raw_s = np.clip(np.where((~pre["soxx_sma_na"]) & (rv_s > 0.0), tv_s / np.where(rv_s > 0.0, rv_s, 1.0), 0.0), 0.0, cap_s)
        rs_w = ~pre["rs_above"]["60"]
        raw_s = np.where(pre["soxx_off"], raw_s * 0.50, raw_s)
        raw_s = np.where(rs_w, raw_s * float(params.get("rs_mult", 0.50)), raw_s)
        if params.get("dbl_bear_s", True):
            raw_s = np.where(pre["soxx_off"] & rs_w, 0.0, raw_s)
        w_soxl_f = np.clip(np.where(br, 0.0, raw_s) / 3.0, 0.0, 1.0)

        def _leg_q_or_xlk(sym_u: str, vk_u: str) -> np.ndarray:
            rv_u = pre["vols"][sym_u][vk_u]
            na_u = pre[f"{sym_u.lower()}_sma_na"]
            off_u = pre[f"{sym_u.lower()}_off"]
            raw = np.clip(np.where((~na_u) & (rv_u > 0.0), tv_t / np.where(rv_u > 0.0, rv_u, 1.0), 0.0), 0.0, 3.0)
            raw = np.where(off_u, raw * 0.50, raw)
            return np.clip(np.where(br, 0.0, raw) / 3.0, 0.0, 1.0)

        w_tqqq_f = _leg_q_or_xlk("QQQ", vk_q)
        use_tecl = params["universe"] == "SOXL_TECL_TQQQ"
        w_tecl_f = _leg_q_or_xlk("XLK", vk_q) if use_tecl else np.zeros(n, dtype=float)

        # Causal risk-adjusted momentum score: (20d + 60d return) / rv20; ineligible if sma_off!
        sc_s = np.where(pre["soxx_off"] | br | pre["soxx_sma_na"], -1e9, pre["mom"]["SOXX"])
        sc_q = np.where(pre["qqq_off"] | br | pre["qqq_sma_na"], -1e9, pre["mom"]["QQQ"])
        sc_k = np.where(pre["xlk_off"] | br | pre["xlk_sma_na"], -1e9, pre["mom"]["XLK"]) if use_tecl else np.full(n, -1e9)

        scores = np.vstack([sc_s, sc_q, sc_k])  # (3, n)
        order = np.argsort(-scores, axis=0)
        top1 = order[0]
        top1_sc = scores[top1, np.arange(n)]

        alloc = params["alloc"]
        w_eq = np.zeros((3, n), dtype=float)
        full_mat = np.vstack([w_soxl_f, w_tqqq_f, w_tecl_f])
        ar = np.arange(n)

        if alloc == "top1_100":
            valid1 = top1_sc > -1e8
            w_eq[top1[valid1], ar[valid1]] = full_mat[top1[valid1], ar[valid1]]
        elif alloc == "rs_70_30":
            fs = np.where(~rs_w, 0.70, 0.30)
            w_eq[0] = w_soxl_f * fs
            w_eq[1] = w_tqqq_f * (1.0 - fs)
        elif alloc == "rs_50_50":
            w_eq[0] = 0.50 * w_soxl_f
            w_eq[1] = 0.50 * w_tqqq_f
        elif alloc == "soxl_first_relay":
            soxl_king = (sc_s > -1e8) & (sc_s >= sc_q) & (sc_s >= sc_k)
            w_eq[0, soxl_king] = w_soxl_f[soxl_king]
            other = ~soxl_king
            alt = np.where(sc_k > sc_q, 2, 1)
            alt_ok = other & (scores[alt, ar] > -1e8)
            w_eq[alt[alt_ok], ar[alt_ok]] = full_mat[alt[alt_ok], ar[alt_ok]]
        else:
            raise ValueError(f"unknown alloc: {alloc}")

        w_soxl_fin, w_tqqq_fin, w_tecl_fin = w_eq[0], w_eq[1], w_eq[2]
        tot_eq = w_soxl_fin + w_tqqq_fin + w_tecl_fin
        over = tot_eq > 1.0
        if np.any(over):
            w_soxl_fin[over] /= tot_eq[over]
            w_tqqq_fin[over] /= tot_eq[over]
            w_tecl_fin[over] /= tot_eq[over]

        base_cols = {"SOXL": w_soxl_fin, "TQQQ": w_tqqq_fin}
        if use_tecl:
            base_cols["TECL"] = w_tecl_fin

        used = w_soxl_fin + w_tqqq_fin + w_tecl_fin
        d_mode = params["def_mode"]
        if d_mode == "UGL_TMF_PSQ":
            psq_trig = (~pre["qqq_sma_na"]) & pre["qqq_off"] & br
            w_psq = np.where(psq_trig, 0.35, 0.0)
            w_soxl_fin = np.where(psq_trig, 0.0, w_soxl_fin)
            w_tqqq_fin = np.where(psq_trig, 0.0, w_tqqq_fin)
            base_cols["SOXL"] = w_soxl_fin
            base_cols["TQQQ"] = w_tqqq_fin
            if use_tecl:
                w_tecl_fin = np.where(psq_trig, 0.0, w_tecl_fin)
                base_cols["TECL"] = w_tecl_fin
            base_cols["PSQ"] = w_psq
            used = w_soxl_fin + w_tqqq_fin + w_tecl_fin + w_psq
            d_eff = "UGL_TMF_any"
        else:
            d_eff = d_mode

        rem = np.maximum(0.0, 1.0 - used)
        df = _compute_defensive_convexity(
            rem, def_mode=d_eff, tmf_tv=float(params.get("tmf_tv", 0.25)), pre=pre, idx=idx, base_cols=base_cols
        )
    elif fam == "Fam5_CoConvexityRelay":
        br = pre["brakes"][params.get("mac", "vts105")]
        vk_s = params.get("vk", "rv20")
        vk_q = params.get("vk_q", "rv12")
        tv_s = float(params["tv_soxl"])
        tv_t = float(params["tv_tech"])
        cap_s = float(params.get("cap_s", 2.8))
        alloc = params["alloc"]
        canary = bool(params.get("canary", False))

        rv_s = pre["vols"]["SOXX"][vk_s]
        raw_s = np.clip(np.where((~pre["soxx_sma_na"]) & (rv_s > 0.0), tv_s / np.where(rv_s > 0.0, rv_s, 1.0), 0.0), 0.0, cap_s)
        rs_w = ~pre["rs_above"]["60"]
        raw_s = np.where(pre["soxx_off"], raw_s * 0.50, raw_s)
        raw_s = np.where(rs_w, raw_s * 0.50, raw_s)
        raw_s = np.where(pre["soxx_off"] & rs_w, 0.0, raw_s)
        w_soxl_f = np.clip(np.where(br, 0.0, raw_s) / 3.0, 0.0, 1.0)

        def _leg_tech(sym_u: str) -> np.ndarray:
            rv_u = pre["vols"][sym_u][vk_q]
            na_u = pre[f"{sym_u.lower()}_sma_na"]
            off_u = pre[f"{sym_u.lower()}_off"]
            raw = np.clip(np.where((~na_u) & (rv_u > 0.0), tv_t / np.where(rv_u > 0.0, rv_u, 1.0), 0.0), 0.0, 3.0)
            raw = np.where(off_u, raw * 0.50, raw)
            if canary:
                raw = np.where(pre["soxx_off"] & rs_w, raw * 0.60, raw)
            return np.clip(np.where(br, 0.0, raw) / 3.0, 0.0, 1.0)

        w_tqqq_f = _leg_tech("QQQ")
        use_tecl = alloc == "rs_3way"
        w_tecl_f = _leg_tech("XLK") if use_tecl else np.zeros(n, dtype=float)

        if alloc == "rs_50_50":
            w_soxl_fin = 0.50 * w_soxl_f
            w_tqqq_fin = 0.50 * w_tqqq_f
            w_tecl_fin = np.zeros(n, dtype=float)
        elif alloc == "rs_70_30":
            fs = np.where(~rs_w, 0.70, 0.30)
            w_soxl_fin = fs * w_soxl_f
            w_tqqq_fin = (1.0 - fs) * w_tqqq_f
            w_tecl_fin = np.zeros(n, dtype=float)
        elif alloc == "rs_3way":
            fs = np.where(~rs_w, 0.55, 0.25)
            fk = 0.25
            ft = np.where(~rs_w, 0.20, 0.50)
            w_soxl_fin = fs * w_soxl_f
            w_tecl_fin = fk * w_tecl_f
            w_tqqq_fin = ft * w_tqqq_f
        else:
            raise ValueError(f"unknown Fam5 alloc: {alloc}")

        tot_eq = w_soxl_fin + w_tqqq_fin + w_tecl_fin
        over = tot_eq > 1.0
        s_div = np.where(over, tot_eq, 1.0)
        w_soxl_fin = np.where(over, w_soxl_fin / s_div, w_soxl_fin)
        w_tqqq_fin = np.where(over, w_tqqq_fin / s_div, w_tqqq_fin)
        w_tecl_fin = np.where(over, w_tecl_fin / s_div, w_tecl_fin)

        base_cols = {"SOXL": w_soxl_fin, "TQQQ": w_tqqq_fin}
        if use_tecl:
            base_cols["TECL"] = w_tecl_fin
        used = w_soxl_fin + w_tqqq_fin + w_tecl_fin
        rem = np.maximum(0.0, 1.0 - used)
        df = _compute_co_convexity(
            rem,
            gold_tv=float(params.get("gold_tv", 0.30)),
            gold_cap=float(params.get("gold_cap", 2.0)),
            tmf_tv=float(params.get("tmf_tv", 0.45)),
            tmf_cap=float(params.get("tmf_cap", 2.4)),
            co_share=bool(params.get("co_share", True)),
            pre=pre,
            idx=idx,
            base_cols=base_cols,
            gold_etf=str(params.get("gold_etf", "UGL")),
            use_tmf=bool(params.get("use_tmf", True)),
        )
    else:
        raise ValueError(f"unknown fam: {fam}")

    if shift_one:
        return df.shift(1).fillna(0.0)
    return df.fillna(0.0)


def _fmt_label(fam: str, params: dict[str, Any]) -> str:
    b_tag = f"b{int(params['band_down_pp']*100)}/{int(params['band_up_pp']*100)}" if abs(params["band_down_pp"] - params["band_up_pp"]) > 1e-6 else f"b{int(params['band_up_pp']*100)}"
    if fam in {"Base_Strict", "Base_Balanced"}:
        return fam
    if fam in {"Fam1_Unlock3x", "Fam2_3D_TMF", "Fam3_BullBear_SOXS"}:
        sx = f"_SOXS{params['w_soxs']}(v{params['vts_crash']})" if fam == "Fam3_BullBear_SOXS" else ""
        tm = f"_tmf{params['tmf_tv']}" if fam == "Fam2_3D_TMF" else ""
        return f"{fam[:4]}:SOXL({params.get('lev_cap',3.0)}x)_{params['vk']}@{params['tv']:.2f}_rs{params['rs_win']}*{params.get('rs_mult',0.5)}_db({params['dbl_bear']})_{params['mac']}_{params['def_mode']}{tm}{sx}_{b_tag}"
    if fam == "Fam4_TechRelay":
        return f"Fam4:{params['universe']}_{params['alloc']}_c{params.get('cap_s',2.7)}_s{params['tv_soxl']:.2f}_t{params['tv_tech']:.2f}_{params['vk']}_{params.get('vk_q','rv12')}_{params['mac']}_{params['def_mode']}_{b_tag}"
    if fam == "Fam5_CoConvexityRelay":
        cn = "_canary" if params.get("canary") else ""
        return f"Fam5:{params['alloc']}_c{params.get('cap_s',2.8)}_s{params['tv_soxl']:.2f}_t{params['tv_tech']:.2f}_{params.get('vk_q','rv12')}{cn}_G{params.get('gold_tv',0.30)}/{params.get('gold_cap',2.0)}_T{params.get('tmf_tv',0.45)}/{params.get('tmf_cap',2.4)}_{b_tag}"
    return f"{fam}:{params}"


def run_study(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    qqq = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    soxx = load_tr_daily(data_dir / "SOXX-1d-tr.feather")
    xlk = load_tr_daily(data_dir / "XLK-1d-tr.feather")
    spy = load_tr_daily(data_dir / "SPY-1d-tr.feather")
    tlt = load_tr_daily(data_dir / "TLT-1d-tr.feather")
    gld = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    shy = load_tr_daily(data_dir / "SHY-1d-tr.feather")
    bil = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    irx = load_tr_daily(data_dir / "IRX-1d-tr.feather")
    vix = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")

    soxl_raw = load_tr_daily(data_dir / "SOXL-1d-tr.feather")
    soxs_raw = load_tr_daily(data_dir / "SOXS-1d-tr.feather")
    tqqq_raw = load_tr_daily(data_dir / "TQQQ-1d-tr.feather")
    tecl_raw = load_tr_daily(data_dir / "TECL-1d-tr.feather")
    tmf_raw = load_tr_daily(data_dir / "TMF-1d-tr.feather")
    ugl_raw = load_tr_daily(data_dir / "UGL-1d-tr.feather")
    psq_raw = load_tr_daily(data_dir / "PSQ-1d-tr.feather")
    qld_raw = load_tr_daily(data_dir / "QLD-1d-tr.feather")

    cal_20y = (
        qqq.index.intersection(soxx.index).intersection(xlk.index)
        .intersection(spy.index).intersection(tlt.index).intersection(gld.index)
        .intersection(shy.index).intersection(qld_raw.index).intersection(psq_raw.index)
        .sort_values()
    )

    soxl_s, soxl_info = splice_inverse_or_lev_etf(soxl_raw, soxx, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    soxs_s, soxs_info = splice_inverse_or_lev_etf(soxs_raw, soxx, irx["close"], leverage=-3.0, cal=cal_20y, default_er=0.010)
    tqqq_s, tqqq_info = splice_inverse_or_lev_etf(tqqq_raw, qqq, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0088)
    tecl_s, tecl_info = splice_inverse_or_lev_etf(tecl_raw, xlk, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    tmf_s, tmf_info = splice_inverse_or_lev_etf(tmf_raw, tlt, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    ugl_s, ugl_info = splice_inverse_or_lev_etf(ugl_raw, gld, irx["close"], leverage=2.0, cal=cal_20y, default_er=0.0095)

    dfs = {
        "SOXL": soxl_s.reindex(cal_20y),
        "SOXS": soxs_s.reindex(cal_20y),
        "TQQQ": tqqq_s.reindex(cal_20y),
        "TECL": tecl_s.reindex(cal_20y),
        "TMF": tmf_s.reindex(cal_20y),
        "UGL": ugl_s.reindex(cal_20y),
        "GLD": gld.reindex(cal_20y),
        "PSQ": psq_raw.reindex(cal_20y),
        "QQQ": qqq.reindex(cal_20y),
    }
    bil_c = bil.reindex(cal_20y)

    full_idx = qqq.index.intersection(soxx.index).intersection(xlk.index).intersection(tlt.index).intersection(gld.index).sort_values()
    qqq_f = qqq["tr_close"].reindex(full_idx)
    soxx_f = soxx["tr_close"].reindex(full_idx)
    xlk_f = xlk["tr_close"].reindex(full_idx)
    tlt_f = tlt["tr_close"].reindex(full_idx)
    gld_f = gld["tr_close"].reindex(full_idx)
    vts_f = (vix["close"] / vix3m["close"]).reindex(full_idx).ffill()
    dgs2_f = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_f = load_fred_t1(data_dir / "DGS10.csv", full_idx)

    brakes = _build_macro_brakes(full_idx, dgs2_f, dgs10_f, vts_f)
    brakes["vts100"] = brakes["dgs105>55_or+vixTS>1.00"]
    brakes["vts105"] = brakes["dgs105>55_or"] | (vts_f > 1.05).fillna(False)

    # Strict T-1 rate brake for TMF: forbid TMF when DGS2 105d > +25bp or DGS10 60d > +30bp
    d2_105 = ((dgs2_f - dgs2_f.shift(105)) * 100.0 > 25.0).fillna(False)
    d10_60 = ((dgs10_f - dgs10_f.shift(60)) * 100.0 > 30.0).fillna(False)
    tlt_rate_brake = d2_105 | d10_60

    soxx_rv10 = soxx_f.pct_change().rolling(10).std(ddof=1) * np.sqrt(252.0)
    soxx_rv20 = compute_vol(soxx_f, "rv20")
    soxx_rv_asym = np.maximum(soxx_rv10.fillna(0.0), soxx_rv20.fillna(0.0))

    qqq_rv20 = compute_vol(qqq_f, "rv20")
    xlk_rv20 = compute_vol(xlk_f, "rv20")
    tlt_rv20 = compute_vol(tlt_f, "rv20")
    gld_rv20 = compute_vol(gld_f, "rv20")

    def _mom_score(ser: pd.Series, rv_ser: pd.Series) -> np.ndarray:
        r20 = ser.pct_change(20).fillna(0.0)
        r60 = ser.pct_change(60).fillna(0.0)
        sc = (r20 + r60) / np.maximum(rv_ser.fillna(0.25), 0.10)
        return sc.reindex(cal_20y).fillna(-1e9).to_numpy(dtype=float)

    rs_rat = soxx_f / qqq_f
    soxx_off_s = pd.Series(_sma200_hysteresis_off(soxx_f, 0.03), index=full_idx)
    qqq_off_s = pd.Series(_sma200_hysteresis_off(qqq_f, 0.03), index=full_idx)
    xlk_off_s = pd.Series(_sma200_hysteresis_off(xlk_f, 0.03), index=full_idx)

    pre: dict[str, Any] = {
        "index": cal_20y,
        "soxx_sma_na": soxx_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "qqq_sma_na": qqq_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "xlk_sma_na": xlk_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "tlt_sma_na": tlt_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "soxx_off": soxx_off_s.reindex(cal_20y).to_numpy(dtype=bool),
        "qqq_off": qqq_off_s.reindex(cal_20y).to_numpy(dtype=bool),
        "xlk_off": xlk_off_s.reindex(cal_20y).to_numpy(dtype=bool),
        "soxx_b50": (soxx_f < soxx_f.rolling(50).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool),
        "soxx_ret20": soxx_f.pct_change(20).reindex(cal_20y).fillna(0.0).to_numpy(dtype=float),
        "rs_above": {
            str(w): (rs_rat > rs_rat.rolling(w).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)
            for w in (20, 40, 60)
        },
        "vix_ts_arr": vts_f.reindex(cal_20y).fillna(0.0).to_numpy(dtype=float),
        "tlt_rate_brake": tlt_rate_brake.reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "defensive_tmf_gate": (soxx_off_s | qqq_off_s).reindex(cal_20y).fillna(False).to_numpy(dtype=bool),
        "vols": {
            "SOXX": {"rv20": soxx_rv20.reindex(cal_20y).to_numpy(dtype=float), "rv_asym": soxx_rv_asym.reindex(cal_20y).to_numpy(dtype=float)},
            "QQQ": {"rv12": compute_vol(qqq_f, "rv12").reindex(cal_20y).to_numpy(dtype=float), "rv20": qqq_rv20.reindex(cal_20y).to_numpy(dtype=float)},
            "XLK": {"rv12": compute_vol(xlk_f, "rv12").reindex(cal_20y).to_numpy(dtype=float), "rv20": xlk_rv20.reindex(cal_20y).to_numpy(dtype=float)},
            "TLT": {"rv20": tlt_rv20.reindex(cal_20y).to_numpy(dtype=float)},
            "GLD": {"rv20": gld_rv20.reindex(cal_20y).to_numpy(dtype=float)},
        },
        "mom": {
            "SOXX": _mom_score(soxx_f, soxx_rv20),
            "QQQ": _mom_score(qqq_f, qqq_rv20),
            "XLK": _mom_score(xlk_f, xlk_rv20),
        },
        "gld_sig": {"v5": vote_target(gld_f).reindex(cal_20y).to_numpy(dtype=float)},
        "tlt_sig": {"v5": vote_target(tlt_f).reindex(cal_20y).to_numpy(dtype=float)},
        "brakes": {k: v.reindex(cal_20y).fillna(False).to_numpy(dtype=bool) for k, v in brakes.items()},
    }

    px_bil = precompute_sim_prices(dfs, bil_c, cal=cal_20y)
    bounds = precompute_soxl_bounds(cal_20y)

    records: list[dict[str, Any]] = []
    eq_arr_list: list[np.ndarray] = []
    mc25_idx_list: list[list[int]] = []

    def _eval(fam: str, params: dict[str, Any]) -> dict[str, Any]:
        w_df = build_max_return_weights(fam, params, pre, shift_one=False)
        sub_dfs = {c: dfs[c] for c in w_df.columns}
        sim = simulate_asymmetric_band_etf(
            sub_dfs, bil_c, w_df,
            max_gross_lev=1.0,
            band_down_pp=params["band_down_pp"],
            band_up_pp=params["band_up_pp"],
            fee_bps=5.0,
            margin_rate=0.0,
            exec_mode="close",
            pre_prices=px_bil,
        )
        sp = eval_soxl_splits(sim["equity_arr"], sim["mc25_idx"], sim["mc30_idx"], bounds)
        end_w = round(10_000.0 * (1.0 + sp["2010+Real"]["total_ret_pct"] / 100.0), 1)
        rec = {
            "idx": len(records),
            "fam": fam,
            "label": _fmt_label(fam, params),
            "params": params,
            "splits": sp,
            "wealth_10k_10p": end_w,
            "rebal_per_year": sim["rebal_per_year"],
        }
        records.append(rec)
        eq_arr_list.append(sim["equity_arr"])
        mc25_idx_list.append(sim["mc25_idx"])
        return rec

    b_str = _eval("Base_Strict", {"band_down_pp": 0.15, "band_up_pp": 0.15})
    b_bal = _eval("Base_Balanced", {"band_down_pp": 0.15, "band_up_pp": 0.15})
    w_str_base = b_str["wealth_10k_10p"]
    w_bal_base = b_bal["wealth_10k_10p"]

    # Fam 1: PureSOXL 2.5x/3.0x + Asym Vol/Band
    for lcap in (2.5, 3.0):
        for vk in ("rv20", "rv_asym"):
            for tv in (0.75, 0.85, 0.95, 1.05):
                for rs_win in (40, 60):
                    for db in ("keep", "zero_or_b50"):
                        for mac in ("vts100", "vts105"):
                            for dmode in ("UGL_only", "GLD_0.16"):
                                for b_dn, b_up in ((0.15, 0.15), (0.08, 0.16)):
                                    _eval("Fam1_Unlock3x", {"lev_cap": lcap, "vk": vk, "tv": tv, "rs_win": rs_win, "rs_mult": 0.50, "dbl_bear": db, "mac": mac, "def_mode": dmode, "band_down_pp": b_dn, "band_up_pp": b_up})

    # Fam 2: PureSOXL + UGL + Rate-Gated TMF
    for lcap in (2.5, 3.0):
        for vk in ("rv20", "rv_asym"):
            for tv in (0.70, 0.80, 0.90, 1.05):
                for db in ("keep", "zero_or_b50"):
                    for mac in ("vts100", "vts105"):
                        for dmode in ("UGL_TMF_any", "UGL_TMF_bear"):
                            for tmf_tv in (0.20, 0.30):
                                for b_dn, b_up in ((0.15, 0.15), (0.08, 0.16)):
                                    _eval("Fam2_3D_TMF", {"lev_cap": lcap, "vk": vk, "tv": tv, "rs_win": 60, "rs_mult": 0.50, "dbl_bear": db, "mac": mac, "def_mode": dmode, "tmf_tv": tmf_tv, "band_down_pp": b_dn, "band_up_pp": b_up})

    # Fam 3: PureSOXL + UGL + TMF + Tactical Bear SOXS
    for vk in ("rv20", "rv_asym"):
        for tv in (0.70, 0.85, 1.00):
            for db in ("zero", "zero_or_b50"):
                for wsx in (0.15, 0.25):
                    for vcr in (1.03, 1.05):
                        for dmode in ("UGL_only", "UGL_TMF_any"):
                            for b_dn, b_up in ((0.15, 0.15), (0.08, 0.16)):
                                _eval("Fam3_BullBear_SOXS", {"lev_cap": 2.5, "vk": vk, "tv": tv, "rs_win": 60, "rs_mult": 0.50, "dbl_bear": db, "mac": "vts105", "def_mode": dmode, "tmf_tv": 0.25, "w_soxs": wsx, "vts_crash": vcr, "band_down_pp": b_dn, "band_up_pp": b_up})

    # Fam 4: SOXL + TECL / TQQQ Dynamic Momentum & RS Relay + UGL + TMF/PSQ
    for univ in ("SOXL_TQQQ", "SOXL_TECL_TQQQ"):
        for alloc in ("top1_100", "rs_70_30", "rs_50_50", "soxl_first_relay"):
            if univ == "SOXL_TECL_TQQQ" and alloc in {"rs_70_30", "rs_50_50"}:
                continue
            for tvs, tvt in ((0.75, 0.50), (0.85, 0.55), (0.95, 0.60), (1.05, 0.65)):
                for cap_s in (2.5, 2.7):
                    for vk_q in ("rv12", "rv20"):
                        for mac in ("vts100", "vts105"):
                            for dmode in ("UGL_only", "UGL_TMF_any", "UGL_TMF_PSQ"):
                                _eval("Fam4_TechRelay", {"universe": univ, "alloc": alloc, "tv_soxl": tvs, "tv_tech": tvt, "cap_s": cap_s, "vk": "rv20", "vk_q": vk_q, "mac": mac, "def_mode": dmode, "tmf_tv": 0.25, "band_down_pp": 0.12, "band_up_pp": 0.15})

    # Fam 5: Co-Allocated Uncapped Convexity (UGL + TMF) + 3-Core Tech/Semi Relay + Canary
    for alloc in ("rs_50_50", "rs_70_30", "rs_3way"):
        for tvs, tvt, cap_s in ((0.75, 0.50, 2.7), (0.85, 0.56, 2.8), (0.95, 0.62, 2.8)):
            for canary in (False, True):
                for gtv, ttv in ((0.26, 0.38), (0.30, 0.45)):
                    _eval(
                        "Fam5_CoConvexityRelay",
                        {
                            "alloc": alloc,
                            "tv_soxl": tvs,
                            "tv_tech": tvt,
                            "cap_s": cap_s,
                            "vk": "rv20",
                            "vk_q": "rv12",
                            "mac": "vts105",
                            "canary": canary,
                            "gold_tv": gtv,
                            "gold_cap": 2.0,
                            "tmf_tv": ttv,
                            "tmf_cap": 2.4,
                            "co_share": True,
                            "band_down_pp": 0.12,
                            "band_up_pp": 0.15,
                        },
                    )

    for r in records:
        r["mult_vs_strict"] = round(r["wealth_10k_10p"] / w_str_base, 2)
        r["mult_vs_balanced"] = round(r["wealth_10k_10p"] / w_bal_base, 2)

    pure_pool = [r for r in records if r["fam"] in {"Fam1_Unlock3x", "Fam2_3D_TMF", "Fam3_BullBear_SOXS"}]
    relay_pool = [r for r in records if r["fam"] == "Fam4_TechRelay"]
    fam5_pool = [r for r in records if r["fam"] == "Fam5_CoConvexityRelay"]

    def _top_under_cap(pool: list[dict[str, Any]], cap_real: float, *, sort_key: str = "2010-24RealPre", check_full: bool = False) -> list[dict[str, Any]]:
        sub = [
            r for r in pool
            if r["splits"][sort_key]["mdd_pct"] <= cap_real
            and (not check_full or r["splits"]["2010+Real"]["mdd_pct"] <= cap_real)
        ]
        sub.sort(key=lambda r: r["splits"][sort_key]["cagr_pct"], reverse=True)
        return sub[:5]

    tiers = {
        "Pure_Pre25_CapStrict42.8": _top_under_cap(pure_pool, 42.8, sort_key="2010-24RealPre", check_full=True),
        "Pure_Pre25_CapBal46.7": _top_under_cap(pure_pool, 46.7, sort_key="2010-24RealPre", check_full=True),
        "Relay_Pre25_CapStrict42.8": _top_under_cap(relay_pool, 42.8, sort_key="2010-24RealPre", check_full=True),
        "Relay_Pre25_CapBal46.7": _top_under_cap(relay_pool, 46.7, sort_key="2010-24RealPre", check_full=True),
        "Fam5_Pre25_LowDD39.5": _top_under_cap(fam5_pool, 39.5, sort_key="2010-24RealPre", check_full=True),
        "Fam5_Pre25_CapStrict42.3": _top_under_cap(fam5_pool, 42.3, sort_key="2010-24RealPre", check_full=True),
        "Fam5_Pre25_CapBal45.5": _top_under_cap(fam5_pool, 45.5, sort_key="2010-24RealPre", check_full=True),
        "All_Pre25_CapStrict42.8_20y43.1": [
            r for r in records
            if r["splits"]["2010-24RealPre"]["mdd_pct"] <= 42.8
            and r["splits"]["2010+Real"]["mdd_pct"] <= 42.8
            and r["splits"]["2007+All"]["mdd_pct"] <= 43.1
        ],
    }
    tiers["All_Pre25_CapStrict42.8_20y43.1"].sort(key=lambda r: r["splits"]["2010-24RealPre"]["cagr_pct"], reverse=True)
    tiers["All_Pre25_CapStrict42.8_20y43.1"] = tiers["All_Pre25_CapStrict42.8_20y43.1"][:5]

    # Walk-Forward OOS (2014-2026 on 100% real bars!)
    wf_pure_42 = _run_wf(pure_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=42.8)
    wf_pure_46 = _run_wf(pure_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=46.7)
    wf_relay_42 = _run_wf(relay_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=42.8)
    wf_relay_46 = _run_wf(relay_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=46.7)
    wf_fam5_42 = _run_wf(fam5_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=42.3)
    wf_fam5_45 = _run_wf(fam5_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=45.5)

    # Full execution audits (Close 2/5/10bp, Open 5bp, top 3 DDs) on top champion of each group
    audit_picks: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for tname in ("Pure_Pre25_CapStrict42.8", "Pure_Pre25_CapBal46.7", "Relay_Pre25_CapStrict42.8", "Relay_Pre25_CapBal46.7", "Fam5_Pre25_LowDD39.5", "Fam5_Pre25_CapStrict42.3", "Fam5_Pre25_CapBal45.5", "All_Pre25_CapStrict42.8_20y43.1"):
        if tiers[tname]:
            r0 = tiers[tname][0]
            if r0["label"] not in seen:
                audit_picks.append((tname, r0))
                seen.add(r0["label"])

    audits: list[dict[str, Any]] = []
    for tag, cand in audit_picks:
        f = cand["fam"]
        p = cand["params"]
        wc = build_max_return_weights(f, p, pre, shift_one=False)
        wo = build_max_return_weights(f, p, pre, shift_one=True)
        sub_d = {c: dfs[c] for c in wc.columns}
        s2 = simulate_asymmetric_band_etf(sub_d, bil_c, wc, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=2.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil)
        s5 = simulate_asymmetric_band_etf(sub_d, bil_c, wc, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil)
        s10 = simulate_asymmetric_band_etf(sub_d, bil_c, wc, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=10.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil)
        so5 = simulate_asymmetric_band_etf(sub_d, bil_c, wo, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=5.0, margin_rate=0.0, exec_mode="open", pre_prices=px_bil)
        audits.append({
            "tag": tag,
            "label": cand["label"],
            "fam": f,
            "params": p,
            "rebal_per_year": cand["rebal_per_year"],
            "close_2bp": eval_soxl_splits(s2["equity_arr"], [], [], bounds),
            "close_5bp": eval_soxl_splits(s5["equity_arr"], [], [], bounds),
            "close_10bp": eval_soxl_splits(s10["equity_arr"], [], [], bounds),
            "open_5bp": eval_soxl_splits(so5["equity_arr"], [], [], bounds),
            "top_dd_10+": top_drawdown_episodes(s5["equity"], "2010-04-01", 3),
            "top_dd_20y": top_drawdown_episodes(s5["equity"], "2007-01-01", 3),
        })

    # Family ceiling summary under <=46.7% MDD
    fam_ceil: dict[str, Any] = {}
    for fn in ("Fam1_Unlock3x", "Fam2_3D_TMF", "Fam3_BullBear_SOXS", "Fam4_TechRelay", "Fam5_CoConvexityRelay"):
        sub42 = [r for r in records if r["fam"] == fn and r["splits"]["2010+Real"]["mdd_pct"] <= 42.8]
        sub46 = [r for r in records if r["fam"] == fn and r["splits"]["2010+Real"]["mdd_pct"] <= 46.7]
        b42 = max(sub42, key=lambda r: r["splits"]["2010+Real"]["cagr_pct"]) if sub42 else None
        b46 = max(sub46, key=lambda r: r["splits"]["2010+Real"]["cagr_pct"]) if sub46 else None
        fam_ceil[fn] = {
            "count_mdd42.8": len(sub42),
            "best_mdd42.8": b42,
            "count_mdd46.7": len(sub46),
            "best_mdd46.7": b46,
        }

    summary = {
        "runtime_seconds": round(time.time() - t0, 2),
        "total_configs_evaluated": len(records),
        "splice_calibration": {"SOXL": soxl_info, "SOXS": soxs_info, "TQQQ": tqqq_info, "TECL": tecl_info, "TMF": tmf_info, "UGL": ugl_info},
        "baselines": {"Base_Strict": b_str, "Base_Balanced": b_bal},
        "family_ceilings": fam_ceil,
        "tiers": tiers,
        "walk_forward": {
            "WF_Pure_42.8": wf_pure_42,
            "WF_Pure_46.7": wf_pure_46,
            "WF_Relay_42.8": wf_relay_42,
            "WF_Relay_46.7": wf_relay_46,
            "WF_Fam5_42.3": wf_fam5_42,
            "WF_Fam5_45.5": wf_fam5_45,
        },
        "execution_audits": audits,
    }
    if save_json:
        (data_dir / "soxl_max_return_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def print_report(summary: dict[str, Any]) -> None:
    print(f"Configs: {summary['total_configs_evaluated']} | Runtime: {summary['runtime_seconds']}s")
    print("Splice calibration:", json.dumps(summary["splice_calibration"], ensure_ascii=False))
    print("\n=== BASELINES ($10k on 2010-04-01 -> 2026-12-04) ===")
    for k, b in summary["baselines"].items():
        s = b["splits"]
        print(f"  {k:16s} | $10k->${b['wealth_10k_10p']:,.0f} | 10+ {_f(s['2010+Real'])} | 07+ {_f(s['2007+All'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05+ {s['2026-05-01+']['total_ret_pct']:+5.1f}%")

    print("\n=== FAMILY PARETO CEILINGS (Under Zero-Increase MDD Caps) ===")
    for fn, info in summary["family_ceilings"].items():
        print(f"\n[{fn}] cnt<=42.8%={info['count_mdd42.8']} | cnt<=46.7%={info['count_mdd46.7']}")
        for tag, cand in [("<=42.8%", info["best_mdd42.8"]), ("<=46.7%", info["best_mdd46.7"])]:
            if cand:
                s = cand["splits"]
                print(f"  {tag} | $10k->${cand['wealth_10k_10p']:,.0f} ({cand['mult_vs_strict']:.2f}x strict / {cand['mult_vs_balanced']:.2f}x bal) | 10+ {_f(s['2010+Real'])} | 07+ {_f(s['2007+All'])} | 05+ {s['2026-05-01+']['total_ret_pct']:+5.1f}% | {cand['label']}")

    print("\n=== STRICT PRE-2025 SELECTED CHAMPIONS (Holding Full-Period Caps) ===")
    for tname, rows in summary["tiers"].items():
        print(f"\n[{tname}] (showing top {len(rows)})")
        for i, r in enumerate(rows[:3], 1):
            s = r["splits"]
            print(f"  #{i} $10k->${r['wealth_10k_10p']:,.0f} ({r['mult_vs_strict']:.2f}x / {r['mult_vs_balanced']:.2f}x) | 10+ {_f(s['2010+Real'])} | 07+ {_f(s['2007+All'])} | 21+ {_f(s['2021+'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05+ {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}% | {r['label']}")

    print("\n=== EXPANDING WALK-FORWARD OOS (2014-2026, 100% Real Bars) ===")
    for k, wf in summary["walk_forward"].items():
        ws = wf["splits"]
        print(f"  {k:16s}: 14+WF {_f(ws['2014+WF'])} | 21+ {_f(ws['2021+'])} | Hold {_f(ws['2025-26Hold'])} | YTD {ws['2026-YTD']['total_ret_pct']:+5.1f}% | 05+ {ws['2026-05-01+']['total_ret_pct']:+5.1f}%/{ws['2026-05-01+']['mdd_pct']:4.1f}%")

    print("\n=== EXECUTION AUDITS (Close 2/5/10bp & Open 5bp) ===")
    for a in summary["execution_audits"]:
        print(f"\n[{a['tag']}] {a['label']} (Reb {a['rebal_per_year']}/yr)")
        for ek in ("close_2bp", "close_5bp", "close_10bp", "open_5bp"):
            s = a[ek]
            w_e = 10_000.0 * (1.0 + s["2010+Real"]["total_ret_pct"] / 100.0)
            print(f"  {ek:10s}: $10k->${w_e:,.0f} | 10+ {_f(s['2010+Real'])} | 07+ {_f(s['2007+All'])} | 21+ {_f(s['2021+'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05+ {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}%")
        print("  top_dd_10+:", " | ".join(f"{d['mdd_pct']}%({d['peak_date']}->{d['trough_date']}->{d['recovery_date'] or 'open'})" for d in a["top_dd_10+"]))


def main() -> None:
    p = argparse.ArgumentParser(description="SOXL max return under zero drawdown increase study.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = p.parse_args()
    summary = run_study(Path(args.data_dir), save_json=True)
    print_report(summary)


if __name__ == "__main__":
    main()
