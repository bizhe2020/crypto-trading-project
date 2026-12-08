"""Fam5 三维接力策略机制极限、Walk-Forward 过拟合边界与参数高原稳健性审计。

回答核心实盘问题：在美股券商零融资（max_gross_lev = 1.0x）、日频信号、严格零前视因果约束下，
Fam5_CoConvexityRelay (ultra / lowdd / max_wealth) 是否已达真实样本外帕累托极限？

全量审计涵盖六大维度（2006-06-21 ~ 2026-12-04，2010-04-01 起 100% 真实 ETF K 线）：
  1. 理论上限对比 (Dense648 上帝后验作弊峰值 / 预 2025 盲选 / 被动等权 / Buy&Hold / Base / Fam4 / Fam5)
  2. 11 项未采纳新机制 1v1 受控消融（下行半方差 dv / VIX 期限结构迟滞 / 3 窗平滑 RS / V5 连续趋势 / VXN / HY_OAS / DBC / XLE / UPRO）
  3. 网格自由度扩张过拟合曲线（Walk-Forward N=36 vs N=216 vs N=648 样本外退化审计）
  4. ±10% 单参数龙卷风敏感度 + 200 次 ±15% 九参数联合蒙特卡洛随机扰动高原分布
  5. 2007–2026 五大宏观政权周期（GFC / 欧债缩减 / 贸易战 / 疫情加息股债双杀 / AI 爆发）分段检验
  6. 滑点摩擦（0/2/5/10/15bp）、t+1 开盘 MOO 延迟与大资金 GLD 替代扩容（$15M–$100M+）压力测试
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

from research.basket_legs.broker_beat_email_study import _f, _run_wf  # noqa: E402
from research.basket_legs.mdd30_optimizer import (  # noqa: E402
    _build_macro_brakes,
    compute_vol,
    load_fred_t1,
    precompute_sim_prices,
)
from research.basket_legs.qqq_shy_param_search import (  # noqa: E402
    _sma200_hysteresis_off,
    load_dgs2_t1,
)
from research.basket_legs.soxl_max_return_study import (  # noqa: E402
    build_max_return_weights,
    splice_inverse_or_lev_etf,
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

ULTRA_PARAMS: dict[str, Any] = {
    "alloc": "rs_3way",
    "tv_soxl": 0.95,
    "tv_tech": 0.62,
    "cap_s": 2.8,
    "vk": "rv20",
    "vk_q": "rv12",
    "mac": "vts105",
    "canary": True,
    "gold_tv": 0.26,
    "gold_cap": 2.0,
    "tmf_tv": 0.38,
    "tmf_cap": 2.4,
    "co_share": True,
    "band_down_pp": 0.12,
    "band_up_pp": 0.15,
}

LOWDD_PARAMS: dict[str, Any] = {
    "alloc": "rs_50_50",
    "tv_soxl": 0.75,
    "tv_tech": 0.50,
    "cap_s": 2.7,
    "vk": "rv20",
    "vk_q": "rv12",
    "mac": "vts105",
    "canary": False,
    "gold_tv": 0.30,
    "gold_cap": 2.0,
    "tmf_tv": 0.45,
    "tmf_cap": 2.4,
    "co_share": True,
    "band_down_pp": 0.12,
    "band_up_pp": 0.15,
}

MAXWEALTH_PARAMS: dict[str, Any] = {
    "alloc": "rs_50_50",
    "tv_soxl": 0.95,
    "tv_tech": 0.62,
    "cap_s": 2.8,
    "vk": "rv20",
    "vk_q": "rv12",
    "mac": "vts105",
    "canary": False,
    "gold_tv": 0.30,
    "gold_cap": 2.0,
    "tmf_tv": 0.45,
    "tmf_cap": 2.4,
    "co_share": True,
    "band_down_pp": 0.12,
    "band_up_pp": 0.15,
}

FAM4_STRICT_PARAMS: dict[str, Any] = {
    "universe": "SOXL_TQQQ",
    "alloc": "rs_50_50",
    "tv_soxl": 0.85,
    "tv_tech": 0.55,
    "cap_s": 2.5,
    "vk": "rv20",
    "vk_q": "rv20",
    "mac": "vts105",
    "def_mode": "UGL_TMF_any",
    "tmf_tv": 0.25,
    "band_down_pp": 0.12,
    "band_up_pp": 0.15,
}


def compute_downside_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """严格因果下行半方差年化波动率（仅惩罚负收益日，并按正态对称尺度 sqrt(2) 对齐 rv 口径）。"""
    rets = close.pct_change().fillna(0.0)
    neg_sq = np.minimum(rets, 0.0) ** 2
    return np.sqrt(neg_sq.rolling(window).mean() * 252.0 * 2.0)


def compute_vts_hysteresis(
    vts: pd.Series,
    *,
    enter: float = 1.05,
    exit_level: float = 1.00,
) -> np.ndarray:
    """严格因果 VIX/VIX3M 期限结构迟滞状态机：突破 enter 锁存为 True，仅跌破 exit_level 时解除。"""
    vals = vts.to_numpy(dtype=float)
    out = np.zeros(len(vals), dtype=bool)
    active = False
    for i, v in enumerate(vals):
        if np.isfinite(v):
            if active:
                if v < exit_level:
                    active = False
            elif v > enter:
                active = True
        out[i] = active
    return out


def eval_ultra_perturbation(
    pre: dict[str, Any],
    dfs: dict[str, pd.DataFrame],
    bil_c: pd.DataFrame,
    px_bil: dict[str, Any],
    bounds: dict[str, Any],
    *,
    tvs: float = 0.95,
    tvt: float = 0.62,
    gtv: float = 0.26,
    ttv: float = 0.38,
    vts_exc: float = 0.05,
    d2_th: float = 55.0,
    b_dn: float = 0.12,
    b_up: float = 0.15,
    rs_win: int = 60,
) -> dict[str, Any]:
    """在不污染原特征字典的前提下，以指定参数扰动评估 Fam5 Ultra 表现。"""
    b_dn_eff = float(b_dn)
    b_up_eff = max(b_dn_eff, float(b_up))
    br_p = (pre["dgs2_105_bp"] > float(d2_th)) | (pre["vts_arr"] > (1.0 + float(vts_exc)))
    p = {
        **ULTRA_PARAMS,
        "tv_soxl": float(tvs),
        "tv_tech": float(tvt),
        "mac": "_pert_tmp",
        "gold_tv": float(gtv),
        "tmf_tv": float(ttv),
        "band_down_pp": b_dn_eff,
        "band_up_pp": b_up_eff,
    }
    orig_rs60 = pre["rs_above"]["60"]
    pre["brakes"]["_pert_tmp"] = br_p
    pre["rs_above"]["60"] = pre["rs_above"][str(int(rs_win))]
    try:
        w_df = build_max_return_weights("Fam5_CoConvexityRelay", p, pre, shift_one=False)
    finally:
        pre["rs_above"]["60"] = orig_rs60
        pre["brakes"].pop("_pert_tmp", None)

    sub_d = {c: dfs[c] for c in w_df.columns}
    sim = simulate_asymmetric_band_etf(
        sub_d,
        bil_c,
        w_df,
        max_gross_lev=1.0,
        band_down_pp=b_dn_eff,
        band_up_pp=b_up_eff,
        fee_bps=5.0,
        margin_rate=0.0,
        exec_mode="close",
        pre_prices=px_bil,
    )
    sp = eval_soxl_splits(sim["equity_arr"], [], [], bounds)
    wealth = round(10_000.0 * (1.0 + sp["2010+Real"]["total_ret_pct"] / 100.0), 1)
    return {
        "2010+Real": sp["2010+Real"],
        "wealth_10k_10p": wealth,
        "splits": sp,
        "rebal_per_year": sim["rebal_per_year"],
    }


def _sim_strategy(
    fam: str,
    params: dict[str, Any],
    pre: dict[str, Any],
    dfs: dict[str, pd.DataFrame],
    bil_c: pd.DataFrame,
    px_bil: dict[str, Any],
    *,
    fee_bps: float = 5.0,
    exec_mode: str = "close",
) -> dict[str, Any]:
    w_df = build_max_return_weights(fam, params, pre, shift_one=(exec_mode == "open"))
    sub_d = {c: dfs[c] for c in w_df.columns}
    return simulate_asymmetric_band_etf(
        sub_d,
        bil_c,
        w_df,
        max_gross_lev=1.0,
        band_down_pp=float(params["band_down_pp"]),
        band_up_pp=float(params["band_up_pp"]),
        fee_bps=fee_bps,
        margin_rate=0.0,
        exec_mode=exec_mode,
        pre_prices=px_bil,
    )


def _eval_ablation_variant(
    variant_name: str,
    cfg_mod: dict[str, Any],
    cal_20y: pd.DatetimeIndex,
    pre_ext: dict[str, Any],
    dfs_ext: dict[str, pd.DataFrame],
    bil_c: pd.DataFrame,
    px_bil_ext: dict[str, Any],
    bounds: dict[str, tuple[int, int, int]],
) -> dict[str, Any]:
    """在完全同构的 36 组 Fam5 网格上执行严格 1v1 单机制受控消融（Close 5bp + Open 5bp + WF OOS）。"""
    recs: list[dict[str, Any]] = []
    eqs: list[np.ndarray] = []
    mcs: list[list[int]] = []
    n = len(cal_20y)
    br = pre_ext["brakes"][cfg_mod.get("mac", "base")]
    vk_s = cfg_mod.get("vk_s", "rv20")
    vk_q = cfg_mod.get("vk_q", "rv12")
    rs_key = cfg_mod.get("rs_key", "rs_above60")
    trend_mode = cfg_mod.get("trend_mode", "sma200")
    infl_leg = cfg_mod.get("infl_leg", "none")
    use_upro = bool(cfg_mod.get("use_upro", False))

    rs_w = ~pre_ext[rs_key]
    rv_s = pre_ext["vols"]["SOXX"][vk_s]
    rv_s_safe = np.where(rv_s > 0.0, rv_s, 1.0)
    g_rv = pre_ext["vols"]["GLD"]["rv20"]
    g_safe = np.where(g_rv > 0.0, g_rv, 1.0)
    t_rv = pre_ext["vols"]["TLT"]["rv20"]
    t_safe = np.where(t_rv > 0.0, t_rv, 1.0)
    t_ok = (~pre_ext["tlt_rate_brake"]) & (~pre_ext["tlt_sma_na"])

    for alloc in ("rs_50_50", "rs_70_30", "rs_3way"):
        for tvs, tvt, cap_s in ((0.75, 0.50, 2.7), (0.85, 0.56, 2.8), (0.95, 0.62, 2.8)):
            for canary in (False, True):
                for gtv, ttv in ((0.26, 0.38), (0.30, 0.45)):
                    raw_s = np.clip(np.where((~pre_ext["soxx_sma_na"]) & (rv_s > 0.0), tvs / rv_s_safe, 0.0), 0.0, cap_s)
                    if trend_mode == "v5":
                        raw_s = raw_s * (0.40 + 0.60 * pre_ext["v5"]["SOXX"])
                    else:
                        raw_s = np.where(pre_ext["soxx_off"], raw_s * 0.50, raw_s)
                    raw_s = np.where(rs_w, raw_s * 0.50, raw_s)
                    raw_s = np.where(pre_ext["soxx_off"] & rs_w, 0.0, raw_s)
                    w_soxl_f = np.clip(np.where(br, 0.0, raw_s) / 3.0, 0.0, 1.0)

                    def _leg(sym_u: str) -> np.ndarray:
                        rv_u = pre_ext["vols"][sym_u][vk_q]
                        na_u = pre_ext[f"{sym_u.lower()}_sma_na"]
                        off_u = pre_ext[f"{sym_u.lower()}_off"]
                        raw = np.clip(np.where((~na_u) & (rv_u > 0.0), tvt / np.where(rv_u > 0.0, rv_u, 1.0), 0.0), 0.0, 3.0)
                        if trend_mode == "v5":
                            raw = raw * (0.40 + 0.60 * pre_ext["v5"][sym_u])
                        else:
                            raw = np.where(off_u, raw * 0.50, raw)
                        if canary:
                            raw = np.where(pre_ext["soxx_off"] & rs_w, raw * 0.60, raw)
                        return np.clip(np.where(br, 0.0, raw) / 3.0, 0.0, 1.0)

                    w_tqqq_f = _leg("QQQ")
                    w_tecl_f = _leg("XLK") if alloc == "rs_3way" else np.zeros(n, dtype=float)
                    w_upro_f = _leg("SPY") if (use_upro and alloc == "rs_3way") else np.zeros(n, dtype=float)

                    if use_upro and alloc == "rs_3way":
                        fs = np.where(~rs_w, 0.45, 0.20)
                        ft = np.where(~rs_w, 0.20, 0.40)
                        fu = np.where(~rs_w, 0.15, 0.20)
                        w_s, w_k, w_t, w_u = fs * w_soxl_f, 0.20 * w_tecl_f, ft * w_tqqq_f, fu * w_upro_f
                    elif alloc == "rs_50_50":
                        w_s, w_t, w_k, w_u = 0.50 * w_soxl_f, 0.50 * w_tqqq_f, np.zeros(n), np.zeros(n)
                    elif alloc == "rs_70_30":
                        fs = np.where(~rs_w, 0.70, 0.30)
                        w_s, w_t, w_k, w_u = fs * w_soxl_f, (1.0 - fs) * w_tqqq_f, np.zeros(n), np.zeros(n)
                    else:
                        fs = np.where(~rs_w, 0.55, 0.25)
                        ft = np.where(~rs_w, 0.20, 0.50)
                        w_s, w_k, w_t, w_u = fs * w_soxl_f, 0.25 * w_tecl_f, ft * w_tqqq_f, np.zeros(n)

                    tot_eq = w_s + w_t + w_k + w_u
                    ov = tot_eq > 1.0
                    sd = np.where(ov, tot_eq, 1.0)
                    w_s, w_t, w_k, w_u = w_s / sd, w_t / sd, w_k / sd, w_u / sd

                    cols: dict[str, np.ndarray] = {"SOXL": w_s, "TQQQ": w_t}
                    if alloc == "rs_3way":
                        cols["TECL"] = w_k
                    if use_upro and alloc == "rs_3way":
                        cols["UPRO"] = w_u
                    rem = np.maximum(0.0, 1.0 - (w_s + w_t + w_k + w_u))

                    des_g = np.clip(np.where(g_rv > 0.0, gtv / g_safe, 0.0), 0.0, 2.0) * pre_ext["v5"]["GLD"] / 2.0
                    des_t = np.clip(np.where(t_ok & (t_rv > 0.0), ttv / t_safe, 0.0), 0.0, 2.4) * pre_ext["v5"]["TLT"] / 3.0
                    if infl_leg in {"DBC", "XLE"}:
                        i_rv = pre_ext["vols"][infl_leg]["rv20"]
                        i_safe = np.where(i_rv > 0.0, i_rv, 1.0)
                        des_inf = np.clip(np.where(pre_ext["tlt_rate_brake"] & (i_rv > 0.0), 0.22 / i_safe, 0.0), 0.0, 0.60) * pre_ext["v5"][infl_leg]
                    else:
                        des_inf = np.zeros(n, dtype=float)

                    dsum = des_g + des_t + des_inf
                    scale = np.where(dsum > rem, rem / np.where(dsum > 0.0, dsum, 1.0), 1.0)
                    cols["UGL"] = des_g * scale
                    cols["TMF"] = des_t * scale
                    if infl_leg in {"DBC", "XLE"}:
                        cols[infl_leg] = des_inf * scale

                    w_df = pd.DataFrame(cols, index=cal_20y).fillna(0.0)
                    sub_d = {c: dfs_ext[c] for c in w_df.columns}
                    sim = simulate_asymmetric_band_etf(
                        sub_d, bil_c, w_df, max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15,
                        fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil_ext,
                    )
                    sp = eval_soxl_splits(sim["equity_arr"], sim["mc25_idx"], sim["mc30_idx"], bounds)
                    w10 = round(10_000.0 * (1.0 + sp["2010+Real"]["total_ret_pct"] / 100.0), 1)
                    recs.append({
                        "idx": len(recs),
                        "label": f"{alloc}_{tvs}_{tvt}_can{int(canary)}_G{gtv}",
                        "splits": sp,
                        "wealth_10k_10p": w10,
                        "w_df": w_df,
                    })
                    eqs.append(sim["equity_arr"])
                    mcs.append(sim["mc25_idx"])

    sub42 = [r for r in recs if r["splits"]["2010-24RealPre"]["mdd_pct"] <= 42.3 and r["splits"]["2010+Real"]["mdd_pct"] <= 42.3]
    sub42.sort(key=lambda r: r["splits"]["2010-24RealPre"]["cagr_pct"], reverse=True)
    p42 = sub42[0] if sub42 else None

    open42 = None
    if p42 is not None:
        wo = p42["w_df"].shift(1).fillna(0.0)
        so5 = simulate_asymmetric_band_etf(
            {c: dfs_ext[c] for c in wo.columns}, bil_c, wo, max_gross_lev=1.0,
            band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0, margin_rate=0.0, exec_mode="open", pre_prices=px_bil_ext,
        )
        spo = eval_soxl_splits(so5["equity_arr"], [], [], bounds)
        open42 = {
            "wealth_10k_10p": round(10_000.0 * (1.0 + spo["2010+Real"]["total_ret_pct"] / 100.0), 1),
            "2010+Real": spo["2010+Real"],
        }

    wf42 = _run_wf(recs, eqs, mcs, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=42.3)
    wf45 = _run_wf(recs, eqs, mcs, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=45.5)

    return {
        "variant": variant_name,
        "pre25_cap42.3": {
            "label": p42["label"],
            "wealth_10k_10p": p42["wealth_10k_10p"],
            "2010+Real": p42["splits"]["2010+Real"],
            "2007+All": p42["splits"]["2007+All"],
            "2025-26Hold": p42["splits"]["2025-26Hold"],
        } if p42 else None,
        "open5bp_of_pre25_42.3": open42,
        "wf_42.3": {"2014+WF": wf42["splits"]["2014+WF"], "2021+": wf42["splits"]["2021+"], "2025-26Hold": wf42["splits"]["2025-26Hold"]},
        "wf_45.5": {"2014+WF": wf45["splits"]["2014+WF"], "2021+": wf45["splits"]["2021+"], "2025-26Hold": wf45["splits"]["2025-26Hold"]},
    }


def _pack_strategy_row(name: str, sim: dict[str, Any], bounds: dict[str, tuple[int, int, int]]) -> dict[str, Any]:
    sp = eval_soxl_splits(sim["equity_arr"], sim["mc25_idx"], sim["mc30_idx"], bounds)
    return {
        "name": name,
        "wealth_10k_10p": round(10_000.0 * (1.0 + sp["2010+Real"]["total_ret_pct"] / 100.0), 1),
        "rebal_per_year": sim["rebal_per_year"],
        "2010+Real": sp["2010+Real"],
        "2007+All": sp["2007+All"],
        "2021+": sp["2021+"],
        "2025-26Hold": sp["2025-26Hold"],
    }


def run_limit_audit(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    qqq = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    soxx = load_tr_daily(data_dir / "SOXX-1d-tr.feather")
    xlk = load_tr_daily(data_dir / "XLK-1d-tr.feather")
    spy = load_tr_daily(data_dir / "SPY-1d-tr.feather")
    tlt = load_tr_daily(data_dir / "TLT-1d-tr.feather")
    gld = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    dbc = load_tr_daily(data_dir / "DBC-1d-tr.feather")
    xle = load_tr_daily(data_dir / "XLE-1d-tr.feather")
    shy = load_tr_daily(data_dir / "SHY-1d-tr.feather")
    bil = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    irx = load_tr_daily(data_dir / "IRX-1d-tr.feather")
    vix = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    vxn = load_tr_daily(data_dir / "VXN-1d-tr.feather")

    soxl_raw = load_tr_daily(data_dir / "SOXL-1d-tr.feather")
    tqqq_raw = load_tr_daily(data_dir / "TQQQ-1d-tr.feather")
    tecl_raw = load_tr_daily(data_dir / "TECL-1d-tr.feather")
    upro_raw = load_tr_daily(data_dir / "UPRO-1d-tr.feather")
    tmf_raw = load_tr_daily(data_dir / "TMF-1d-tr.feather")
    ugl_raw = load_tr_daily(data_dir / "UGL-1d-tr.feather")
    psq_raw = load_tr_daily(data_dir / "PSQ-1d-tr.feather")
    qld_raw = load_tr_daily(data_dir / "QLD-1d-tr.feather")

    cal_20y = (
        qqq.index.intersection(soxx.index).intersection(xlk.index)
        .intersection(spy.index).intersection(tlt.index).intersection(gld.index)
        .intersection(dbc.index).intersection(xle.index)
        .intersection(shy.index).intersection(qld_raw.index).intersection(psq_raw.index)
        .sort_values()
    )

    soxl_s, _ = splice_inverse_or_lev_etf(soxl_raw, soxx, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    tqqq_s, _ = splice_inverse_or_lev_etf(tqqq_raw, qqq, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0088)
    tecl_s, _ = splice_inverse_or_lev_etf(tecl_raw, xlk, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    upro_s, _ = splice_inverse_or_lev_etf(upro_raw, spy, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0091)
    tmf_s, _ = splice_inverse_or_lev_etf(tmf_raw, tlt, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    ugl_s, _ = splice_inverse_or_lev_etf(ugl_raw, gld, irx["close"], leverage=2.0, cal=cal_20y, default_er=0.0095)

    dfs = {
        "SOXL": soxl_s.reindex(cal_20y),
        "TQQQ": tqqq_s.reindex(cal_20y),
        "TECL": tecl_s.reindex(cal_20y),
        "TMF": tmf_s.reindex(cal_20y),
        "UGL": ugl_s.reindex(cal_20y),
        "GLD": gld.reindex(cal_20y),
    }
    dfs_ext = {**dfs, "UPRO": upro_s.reindex(cal_20y), "DBC": dbc.reindex(cal_20y), "XLE": xle.reindex(cal_20y)}
    bil_c = bil.reindex(cal_20y)
    px_bil = precompute_sim_prices(dfs, bil_c, cal=cal_20y)
    px_bil_ext = precompute_sim_prices(dfs_ext, bil_c, cal=cal_20y)
    bounds = precompute_soxl_bounds(cal_20y)

    full_idx = (
        qqq.index.intersection(soxx.index).intersection(xlk.index)
        .intersection(tlt.index).intersection(gld.index)
        .sort_values()
    )
    qqq_f = qqq["tr_close"].reindex(full_idx)
    soxx_f = soxx["tr_close"].reindex(full_idx)
    xlk_f = xlk["tr_close"].reindex(full_idx)
    spy_f = spy["tr_close"].reindex(full_idx)
    tlt_f = tlt["tr_close"].reindex(full_idx)
    gld_f = gld["tr_close"].reindex(full_idx)
    dbc_f = dbc["tr_close"].reindex(full_idx)
    xle_f = xle["tr_close"].reindex(full_idx)

    vts_f = (vix["close"] / vix3m["close"]).reindex(full_idx).ffill()
    vxn_ts_f = ((0.85 * vxn["close"]) / vix3m["close"]).reindex(full_idx).ffill()
    dgs2_f = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_f = load_fred_t1(data_dir / "DGS10.csv", full_idx)
    hy_oas_f = load_fred_t1(data_dir / "HY_OAS.csv", full_idx)

    brakes = _build_macro_brakes(full_idx, dgs2_f, dgs10_f, vts_f)
    d2_105_bp_s = (dgs2_f - dgs2_f.shift(105)) * 100.0
    d10_60_bp_s = (dgs10_f - dgs10_f.shift(60)) * 100.0
    tlt_rate_brake = (d2_105_bp_s > 25.0).fillna(False) | (d10_60_bp_s > 30.0).fillna(False)
    rs_rat = soxx_f / qqq_f

    soxx_off = pd.Series(_sma200_hysteresis_off(soxx_f, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool)
    qqq_off = pd.Series(_sma200_hysteresis_off(qqq_f, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool)
    xlk_off = pd.Series(_sma200_hysteresis_off(xlk_f, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool)
    spy_off = pd.Series(_sma200_hysteresis_off(spy_f, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool)

    rs20 = (rs_rat > rs_rat.rolling(20).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)
    rs60 = (rs_rat > rs_rat.rolling(60).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)
    rs120 = (rs_rat > rs_rat.rolling(120).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)
    rs_smooth3 = (rs20.astype(int) + rs60.astype(int) + rs120.astype(int)) >= 2

    br_base = (brakes["dgs105>55_or"] | (vts_f > 1.05).fillna(False)).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)
    br_hyst = brakes["dgs105>55_or"].reindex(cal_20y).fillna(False).to_numpy(dtype=bool) | compute_vts_hysteresis(
        vts_f.reindex(cal_20y), enter=1.05, exit_level=1.00
    )
    br_vxn = (brakes["dgs105>55_or"] | (vts_f > 1.05).fillna(False) | (vxn_ts_f > 1.08).fillna(False)).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)
    hy_wide = ((hy_oas_f - hy_oas_f.shift(60)) > 1.20).fillna(False) | (hy_oas_f > 6.50).fillna(False)
    br_hy = (brakes["dgs105>55_or"] | (vts_f > 1.05).fillna(False) | hy_wide).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)

    pre: dict[str, Any] = {
        "index": cal_20y,
        "soxx_sma_na": soxx_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "qqq_sma_na": qqq_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "xlk_sma_na": xlk_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "tlt_sma_na": tlt_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "soxx_off": soxx_off,
        "qqq_off": qqq_off,
        "xlk_off": xlk_off,
        "soxx_b50": (soxx_f < soxx_f.rolling(50).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool),
        "rs_above": {
            str(w): (rs_rat > rs_rat.rolling(w).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)
            for w in (20, 40, 50, 60, 70, 80)
        },
        "vts_arr": vts_f.reindex(cal_20y).fillna(0.0).to_numpy(dtype=float),
        "dgs2_105_bp": d2_105_bp_s.reindex(cal_20y).fillna(0.0).to_numpy(dtype=float),
        "tlt_rate_brake": tlt_rate_brake.reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "mom": {"SOXX": np.zeros(len(cal_20y)), "QQQ": np.zeros(len(cal_20y)), "XLK": np.zeros(len(cal_20y))},
        "vols": {
            "SOXX": {"rv20": compute_vol(soxx_f, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
            "QQQ": {
                "rv12": compute_vol(qqq_f, "rv12").reindex(cal_20y).to_numpy(dtype=float),
                "rv20": compute_vol(qqq_f, "rv20").reindex(cal_20y).to_numpy(dtype=float),
            },
            "XLK": {
                "rv12": compute_vol(xlk_f, "rv12").reindex(cal_20y).to_numpy(dtype=float),
                "rv20": compute_vol(xlk_f, "rv20").reindex(cal_20y).to_numpy(dtype=float),
            },
            "TLT": {"rv20": compute_vol(tlt_f, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
            "GLD": {"rv20": compute_vol(gld_f, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
        },
        "gld_sig": {"v5": vote_target(gld_f).reindex(cal_20y).to_numpy(dtype=float)},
        "tlt_sig": {"v5": vote_target(tlt_f).reindex(cal_20y).to_numpy(dtype=float)},
        "brakes": {
            "vts103": (brakes["dgs105>55_or"] | (vts_f > 1.03).fillna(False)).reindex(cal_20y).fillna(False).to_numpy(dtype=bool),
            "vts105": br_base,
            "vts107": (brakes["dgs105>55_or"] | (vts_f > 1.07).fillna(False)).reindex(cal_20y).fillna(False).to_numpy(dtype=bool),
        },
    }

    # 1. Ceiling Comparison + Dense648 Walk-Forward DoF Curve
    dense_recs: list[dict[str, Any]] = []
    dense_eqs: list[np.ndarray] = []
    dense_mcs: list[list[int]] = []
    for alloc in ("rs_50_50", "rs_70_30", "rs_3way"):
        for tvs, tvt, cap_s in ((0.75, 0.50, 2.7), (0.85, 0.56, 2.8), (0.95, 0.62, 2.8), (1.05, 0.68, 3.0)):
            for canary in (False, True):
                for gtv, ttv in ((0.22, 0.32), (0.26, 0.38), (0.30, 0.45)):
                    for mac in ("vts103", "vts105", "vts107"):
                        for b_dn, b_up in ((0.09, 0.14), (0.12, 0.15), (0.15, 0.18)):
                            p = {
                                "alloc": alloc, "tv_soxl": tvs, "tv_tech": tvt, "cap_s": cap_s,
                                "vk": "rv20", "vk_q": "rv12", "mac": mac, "canary": canary,
                                "gold_tv": gtv, "gold_cap": 2.0, "tmf_tv": ttv, "tmf_cap": 2.4,
                                "co_share": True, "band_down_pp": b_dn, "band_up_pp": b_up,
                            }
                            sim = _sim_strategy("Fam5_CoConvexityRelay", p, pre, dfs, bil_c, px_bil)
                            sp = eval_soxl_splits(sim["equity_arr"], sim["mc25_idx"], sim["mc30_idx"], bounds)
                            is_36 = (tvs in (0.75, 0.85, 0.95)) and (gtv in (0.26, 0.30)) and (mac == "vts105") and (b_dn == 0.12)
                            is_216 = (tvs in (0.75, 0.85, 0.95, 1.05)) and (gtv in (0.22, 0.26, 0.30)) and (mac in ("vts103", "vts105", "vts107")) and (b_dn == 0.12)
                            dense_recs.append({
                                "idx": len(dense_recs),
                                "label": f"{alloc}_{tvs}_{gtv}_{mac}_{b_dn}",
                                "params": p,
                                "splits": sp,
                                "wealth_10k_10p": round(10_000.0 * (1.0 + sp["2010+Real"]["total_ret_pct"] / 100.0), 1),
                                "is_36": is_36,
                                "is_216": is_216,
                            })
                            dense_eqs.append(sim["equity_arr"])
                            dense_mcs.append(sim["mc25_idx"])

    def _pick_dense(cap: float, *, blind: bool) -> dict[str, Any]:
        if blind:
            sub = [r for r in dense_recs if r["splits"]["2010-24RealPre"]["mdd_pct"] <= cap and r["splits"]["2010+Real"]["mdd_pct"] <= cap]
            sub.sort(key=lambda r: r["splits"]["2010-24RealPre"]["cagr_pct"], reverse=True)
        else:
            sub = [r for r in dense_recs if r["splits"]["2010+Real"]["mdd_pct"] <= cap]
            sub.sort(key=lambda r: r["splits"]["2010+Real"]["cagr_pct"], reverse=True)
        r0 = sub[0]
        return {
            "wealth_10k_10p": r0["wealth_10k_10p"],
            "params": r0["params"],
            "2010+Real": r0["splits"]["2010+Real"],
            "2007+All": r0["splits"]["2007+All"],
            "2025-26Hold": r0["splits"]["2025-26Hold"],
        }

    # Static 20/20/20/20/20 benchmark + Buy&Hold + Named Strategies
    w_stat = pd.DataFrame({"SOXL": 0.20, "TECL": 0.20, "TQQQ": 0.20, "UGL": 0.20, "TMF": 0.20}, index=cal_20y)
    sim_stat = simulate_asymmetric_band_etf(
        {c: dfs[c] for c in w_stat.columns}, bil_c, w_stat,
        max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil,
    )
    static_row = _pack_strategy_row("Static_Equal_20x5", sim_stat, bounds)

    bh_rows: dict[str, Any] = {}
    for bsym, bdf in [("QQQ", qqq.reindex(cal_20y)), ("SOXX", soxx.reindex(cal_20y)), ("TQQQ", dfs["TQQQ"]), ("TECL", dfs["TECL"]), ("SOXL", dfs["SOXL"])]:
        m_10 = period_metrics(bdf["tr_close"], "2010-04-01", None)
        m_hold = period_metrics(bdf["tr_close"], "2025-01-01", None)
        bh_rows[f"BH_{bsym}"] = {
            "wealth_10k_10p": round(10_000.0 * (1.0 + m_10["total_ret_pct"] / 100.0), 1),
            "2010+Real": m_10,
            "2025-26Hold": m_hold,
        }

    sim_base = _sim_strategy("Base_Strict", {"band_down_pp": 0.15, "band_up_pp": 0.15}, pre, dfs, bil_c, px_bil)
    sim_fam4 = _sim_strategy("Fam4_TechRelay", FAM4_STRICT_PARAMS, pre, dfs, bil_c, px_bil)
    sim_lowdd = _sim_strategy("Fam5_CoConvexityRelay", LOWDD_PARAMS, pre, dfs, bil_c, px_bil)
    sim_ultra = _sim_strategy("Fam5_CoConvexityRelay", ULTRA_PARAMS, pre, dfs, bil_c, px_bil)
    sim_ultra_2bp = _sim_strategy("Fam5_CoConvexityRelay", ULTRA_PARAMS, pre, dfs, bil_c, px_bil, fee_bps=2.0)
    sim_maxw = _sim_strategy("Fam5_CoConvexityRelay", MAXWEALTH_PARAMS, pre, dfs, bil_c, px_bil)
    sim_maxw_2bp = _sim_strategy("Fam5_CoConvexityRelay", MAXWEALTH_PARAMS, pre, dfs, bil_c, px_bil, fee_bps=2.0)

    r_ultra = _pack_strategy_row("Fam5_Ultra", sim_ultra, bounds)
    r_maxw = _pack_strategy_row("Fam5_MaxWealth", sim_maxw, bounds)
    cheat_4165 = _pick_dense(41.65, blind=False)
    cheat_4480 = _pick_dense(44.80, blind=False)

    ceiling_comparison = {
        "static_equal_20x5": static_row,
        "buy_and_hold": bh_rows,
        "strategies": {
            "Base_Strict": _pack_strategy_row("Base_Strict", sim_base, bounds),
            "Fam4_Relay_Strict": _pack_strategy_row("Fam4_Relay_Strict", sim_fam4, bounds),
            "Fam5_LowDD": _pack_strategy_row("Fam5_LowDD", sim_lowdd, bounds),
            "Fam5_Ultra": r_ultra,
            "Fam5_Ultra_2bp": _pack_strategy_row("Fam5_Ultra_2bp", sim_ultra_2bp, bounds),
            "Fam5_MaxWealth": r_maxw,
            "Fam5_MaxWealth_2bp": _pack_strategy_row("Fam5_MaxWealth_2bp", sim_maxw_2bp, bounds),
        },
        "dense648_under_41.65": {
            "pre25_blind": _pick_dense(41.65, blind=True),
            "hindsight_cheated": cheat_4165,
            "ultra_vs_cheated_cagr_ratio": round(r_ultra["2010+Real"]["cagr_pct"] / cheat_4165["2010+Real"]["cagr_pct"], 4),
        },
        "dense648_under_44.80": {
            "pre25_blind": _pick_dense(44.80, blind=True),
            "hindsight_cheated": cheat_4480,
            "maxw_vs_cheated_cagr_ratio": round(r_maxw["2010+Real"]["cagr_pct"] / cheat_4480["2010+Real"]["cagr_pct"], 4),
        },
    }

    # 2. 11 Controlled 1-to-1 Mechanism Ablations
    pre_ext: dict[str, Any] = {
        "soxx_sma_na": pre["soxx_sma_na"],
        "qqq_sma_na": pre["qqq_sma_na"],
        "xlk_sma_na": pre["xlk_sma_na"],
        "spy_sma_na": spy_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "tlt_sma_na": pre["tlt_sma_na"],
        "soxx_off": soxx_off,
        "qqq_off": qqq_off,
        "xlk_off": xlk_off,
        "spy_off": spy_off,
        "rs_above60": rs60,
        "rs_smooth3": rs_smooth3,
        "tlt_rate_brake": pre["tlt_rate_brake"],
        "brakes": {"base": br_base, "hyst": br_hyst, "vxn": br_vxn, "hy": br_hy},
        "vols": {
            "SOXX": {"rv20": pre["vols"]["SOXX"]["rv20"], "dv20": compute_downside_vol(soxx_f, 20).reindex(cal_20y).to_numpy(dtype=float)},
            "QQQ": {"rv12": pre["vols"]["QQQ"]["rv12"], "dv12": compute_downside_vol(qqq_f, 12).reindex(cal_20y).to_numpy(dtype=float)},
            "XLK": {"rv12": pre["vols"]["XLK"]["rv12"], "dv12": compute_downside_vol(xlk_f, 12).reindex(cal_20y).to_numpy(dtype=float)},
            "SPY": {"rv12": compute_vol(spy_f, "rv12").reindex(cal_20y).to_numpy(dtype=float)},
            "TLT": {"rv20": pre["vols"]["TLT"]["rv20"]},
            "GLD": {"rv20": pre["vols"]["GLD"]["rv20"]},
            "DBC": {"rv20": compute_vol(dbc_f, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
            "XLE": {"rv20": compute_vol(xle_f, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
        },
        "v5": {
            "SOXX": vote_target(soxx_f).reindex(cal_20y).to_numpy(dtype=float),
            "QQQ": vote_target(qqq_f).reindex(cal_20y).to_numpy(dtype=float),
            "XLK": vote_target(xlk_f).reindex(cal_20y).to_numpy(dtype=float),
            "SPY": vote_target(spy_f).reindex(cal_20y).to_numpy(dtype=float),
            "GLD": pre["gld_sig"]["v5"],
            "TLT": pre["tlt_sig"]["v5"],
            "DBC": vote_target(dbc_f).reindex(cal_20y).to_numpy(dtype=float),
            "XLE": vote_target(xle_f).reindex(cal_20y).to_numpy(dtype=float),
        },
    }
    ablation_specs = [
        ("0_Fam5_Baseline (rv20/rv12 + VIX_TS>1.05 + SMA200 + UGL/TMF)", {}),
        ("1_DownsideVol_SOXX (dv20/rv12)", {"vk_s": "dv20", "vk_q": "rv12"}),
        ("2_DownsideVol_Both (dv20/dv12)", {"vk_s": "dv20", "vk_q": "dv12"}),
        ("3_VIX_TS_Hysteresis (enter 1.05 / exit 1.00)", {"mac": "hyst"}),
        ("4_Smooth_3Win_RS (SMA 20/60/120 majority)", {"rs_key": "rs_smooth3"}),
        ("5_Continuous_V5_Trend (0.4 + 0.6*V5)", {"trend_mode": "v5"}),
        ("6_Macro_VXN_Brake (+0.85*VXN/VIX3M > 1.08)", {"mac": "vxn"}),
        ("7_Macro_HY_OAS_Brake (+HY_OAS_60d > 1.2% | > 6.5%)", {"mac": "hy"}),
        ("8_Inflation_DBC_Leg (RateBrake -> DBC)", {"infl_leg": "DBC"}),
        ("9_Inflation_XLE_Leg (RateBrake -> XLE)", {"infl_leg": "XLE"}),
        ("10_4Core_UPRO_Relay (+UPRO 3x SPY)", {"use_upro": True}),
    ]
    mechanism_ablations = [
        _eval_ablation_variant(vname, cmod, cal_20y, pre_ext, dfs_ext, bil_c, px_bil_ext, bounds)
        for vname, cmod in ablation_specs
    ]

    # 3. Walk-Forward OOS vs Grid Size (N=36 vs N=216 vs N=648)
    pool_36 = [r for r in dense_recs if r["is_36"]]
    pool_216 = [r for r in dense_recs if r["is_216"]]
    wf_dof_curve: dict[str, Any] = {}
    for cap_wf in (42.3, 45.5):
        rows_cap: dict[str, Any] = {}
        for gname, gpool in (("N_36", pool_36), ("N_216", pool_216), ("N_648", dense_recs)):
            wfo = _run_wf(gpool, dense_eqs, dense_mcs, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=cap_wf)
            rows_cap[gname] = {
                "2014+WF": wfo["splits"]["2014+WF"],
                "2021+": wfo["splits"]["2021+"],
                "2025-26Hold": wfo["splits"]["2025-26Hold"],
            }
        wf_dof_curve[f"train_cap_{cap_wf}"] = rows_cap

    # 4. +/-10% One-at-a-Time Tornado & 200-Draw +/-15% Joint Monte Carlo Plateau Audit
    tornado_10pct: list[dict[str, Any]] = []
    for pname, key, base_v, lo_v, hi_v in [
        ("SOXL 目标波动 (0.95)", "tvs", 0.95, 0.95 * 0.9, 0.95 * 1.1),
        ("科技目标波动 (0.62)", "tvt", 0.62, 0.62 * 0.9, 0.62 * 1.1),
        ("UGL 黄金目标波动 (0.26)", "gtv", 0.26, 0.26 * 0.9, 0.26 * 1.1),
        ("TMF 长债目标波动 (0.38)", "ttv", 0.38, 0.38 * 0.9, 0.38 * 1.1),
        ("VIX_TS 刹车阈值超额 (0.05)", "vts_exc", 0.05, 0.045, 0.055),
        ("DGS2_105d 利率阈值 (55bp)", "d2_th", 55.0, 49.5, 60.5),
        ("减仓死区 (12pp)", "b_dn", 0.12, 0.108, 0.132),
        ("加仓死区 (15pp)", "b_up", 0.15, 0.135, 0.165),
        ("RS 均线窗口 (60d)", "rs_win", 60, 50, 70),
    ]:
        mlo = eval_ultra_perturbation(pre, dfs, bil_c, px_bil, bounds, **{key: lo_v})
        mhi = eval_ultra_perturbation(pre, dfs, bil_c, px_bil, bounds, **{key: hi_v})
        tornado_10pct.append({
            "param": pname,
            "base": base_v,
            "low_val": round(float(lo_v), 4),
            "high_val": round(float(hi_v), 4),
            "low": {"cagr_pct": mlo["2010+Real"]["cagr_pct"], "mdd_pct": mlo["2010+Real"]["mdd_pct"], "calmar": mlo["2010+Real"]["calmar"], "wealth": mlo["wealth_10k_10p"]},
            "high": {"cagr_pct": mhi["2010+Real"]["cagr_pct"], "mdd_pct": mhi["2010+Real"]["mdd_pct"], "calmar": mhi["2010+Real"]["calmar"], "wealth": mhi["wealth_10k_10p"]},
        })

    rng = np.random.default_rng(42)
    mc_points: list[dict[str, float]] = []
    for _ in range(200):
        res_mc = eval_ultra_perturbation(
            pre,
            dfs,
            bil_c,
            px_bil,
            bounds,
            tvs=0.95 * float(rng.uniform(0.85, 1.15)),
            tvt=0.62 * float(rng.uniform(0.85, 1.15)),
            gtv=0.26 * float(rng.uniform(0.85, 1.15)),
            ttv=0.38 * float(rng.uniform(0.85, 1.15)),
            vts_exc=0.05 * float(rng.uniform(0.85, 1.15)),
            d2_th=55.0 * float(rng.uniform(0.85, 1.15)),
            b_dn=0.12 * float(rng.uniform(0.85, 1.15)),
            b_up=0.15 * float(rng.uniform(0.85, 1.15)),
            rs_win=int(rng.choice([50, 60, 70])),
        )
        m10 = res_mc["2010+Real"]
        mc_points.append({
            "cagr_pct": round(float(m10["cagr_pct"]), 2),
            "mdd_pct": round(float(m10["mdd_pct"]), 2),
            "calmar": round(float(m10["calmar"]), 2),
            "wealth": float(res_mc["wealth_10k_10p"]),
        })

    def _pct_summary(vals: list[float]) -> dict[str, float]:
        q = np.percentile(vals, [5, 25, 50, 75, 95])
        return {
            "min": round(float(np.min(vals)), 2),
            "p05": round(float(q[0]), 2),
            "p25": round(float(q[1]), 2),
            "median": round(float(q[2]), 2),
            "p75": round(float(q[3]), 2),
            "p95": round(float(q[4]), 2),
            "max": round(float(np.max(vals)), 2),
        }

    base_cagr = float(ceiling_comparison["strategies"]["Base_Strict"]["2010+Real"]["cagr_pct"])
    fam4_cagr = float(ceiling_comparison["strategies"]["Fam4_Relay_Strict"]["2010+Real"]["cagr_pct"])
    cagr_arr = [pt["cagr_pct"] for pt in mc_points]
    monte_carlo_15pct = {
        "n_draws": len(mc_points),
        "seed": 42,
        "cagr_pct": _pct_summary(cagr_arr),
        "mdd_pct": _pct_summary([pt["mdd_pct"] for pt in mc_points]),
        "calmar": _pct_summary([pt["calmar"] for pt in mc_points]),
        "wealth_10k_10p": _pct_summary([pt["wealth"] for pt in mc_points]),
        "beat_base_strict_count": sum(1 for c in cagr_arr if c > base_cagr),
        "beat_fam4_strict_count": sum(1 for c in cagr_arr if c > fam4_cagr),
        "points": mc_points,
    }

    # 5. 5 Macro Regimes Sub-Period Breakdown (2007-2026)
    series_map = {
        "Ultra": sim_ultra["equity"],
        "LowDD": sim_lowdd["equity"],
        "MaxWealth": sim_maxw["equity"],
        "Base_Strict": sim_base["equity"],
        "SOXL_BH": dfs["SOXL"]["tr_close"],
        "TQQQ_BH": dfs["TQQQ"]["tr_close"],
        "QQQ_BH": qqq["tr_close"].reindex(cal_20y),
    }
    regime_specs = [
        ("R1_2007-2009_GFC", "2007-01-01", "2009-12-31"),
        ("R2_2010-2014_EuroTaper", "2010-04-01", "2014-12-31"),
        ("R3_2015-2019_TradeWar", "2015-01-01", "2019-12-31"),
        ("R4_2020-2022_CovidRateBear", "2020-01-01", "2022-12-31"),
        ("R5_2023-2026_AIBoomCrash", "2023-01-01", "2026-12-04"),
    ]
    regime_breakdown: list[dict[str, Any]] = []
    for rname, s_dt, e_dt in regime_specs:
        row: dict[str, Any] = {"regime": rname, "start": s_dt, "end": e_dt}
        for sname, ser in series_map.items():
            row[sname] = period_metrics(ser, s_dt, e_dt)
        regime_breakdown.append(row)

    # 6. Friction, Open Delay & Large-AUM GLD Capacity Audit
    ultra_gld_p = {**ULTRA_PARAMS, "gold_etf": "GLD"}
    friction_specs = [
        ("Close 0bp (理论无滑点)", ULTRA_PARAMS, 0.0, "close"),
        ("Close 2bp (IBKR MOC/限价 <$500k)", ULTRA_PARAMS, 2.0, "close"),
        ("Close 5bp (基准回测 <$3M)", ULTRA_PARAMS, 5.0, "close"),
        ("Close 10bp (较大体量 $3M–$15M)", ULTRA_PARAMS, 10.0, "close"),
        ("Close 15bp (重度冲击 $15M+)", ULTRA_PARAMS, 15.0, "close"),
        ("Open 5bp (t+1 隔夜 MOO <$3M)", ULTRA_PARAMS, 5.0, "open"),
        ("Open 10bp (t+1 隔夜 MOO $3M+)", ULTRA_PARAMS, 10.0, "open"),
        ("Close 5bp (--gold-etf GLD 亿级容量)", ultra_gld_p, 5.0, "close"),
    ]
    friction_and_capacity: list[dict[str, Any]] = []
    for tag, p_use, fee, emode in friction_specs:
        sim_x = _sim_strategy("Fam5_CoConvexityRelay", p_use, pre, dfs, bil_c, px_bil, fee_bps=fee, exec_mode=emode)
        mx = period_metrics(sim_x["equity"], "2010-04-01", None)
        friction_and_capacity.append({
            "label": tag,
            "exec_mode": emode,
            "fee_bps": fee,
            "gold_etf": p_use.get("gold_etf", "UGL"),
            "wealth_10k_10p": round(10_000.0 * (1.0 + mx["total_ret_pct"] / 100.0), 1),
            "2010+Real": mx,
        })

    summary: dict[str, Any] = {
        "runtime_seconds": round(time.time() - t0, 2),
        "calendar": {"start": str(cal_20y[0].date()), "end": str(cal_20y[-1].date()), "bars": len(cal_20y)},
        "ceiling_comparison": ceiling_comparison,
        "mechanism_ablations": mechanism_ablations,
        "wf_dof_curve": wf_dof_curve,
        "tornado_10pct": tornado_10pct,
        "monte_carlo_15pct": monte_carlo_15pct,
        "regime_breakdown": regime_breakdown,
        "friction_and_capacity": friction_and_capacity,
    }
    if save_json:
        out_path = data_dir / "relay_limit_audit_summary.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def print_limit_report(summary: dict[str, Any]) -> None:
    cc = summary["ceiling_comparison"]
    st = cc["strategies"]
    c41 = cc["dense648_under_41.65"]
    c44 = cc["dense648_under_44.80"]
    print(f"Runtime: {summary['runtime_seconds']}s | Calendar: {summary['calendar']['start']} -> {summary['calendar']['end']} ({summary['calendar']['bars']} bars)")
    print("\n=== 1. CEILING & BENCHMARK COMPARISON ===")
    print(f"  Static 20/20/20/20/20 : $10k->${cc['static_equal_20x5']['wealth_10k_10p']:,.0f} | {_f(cc['static_equal_20x5']['2010+Real'])}")
    for k in ("Base_Strict", "Fam4_Relay_Strict", "Fam5_LowDD", "Fam5_Ultra", "Fam5_Ultra_2bp", "Fam5_MaxWealth", "Fam5_MaxWealth_2bp"):
        r = st[k]
        print(f"  {k:20s}: $10k->${r['wealth_10k_10p']:,.0f} | 10+ {_f(r['2010+Real'])} | Hold {_f(r['2025-26Hold'])}")
    print(f"  Dense648 Cheat <=41.65: $10k->${c41['hindsight_cheated']['wealth_10k_10p']:,.0f} | 10+ {_f(c41['hindsight_cheated']['2010+Real'])} | Hold {_f(c41['hindsight_cheated']['2025-26Hold'])} | Ultra Sat={c41['ultra_vs_cheated_cagr_ratio']*100:.1f}%")
    print(f"  Dense648 Cheat <=44.80: $10k->${c44['hindsight_cheated']['wealth_10k_10p']:,.0f} | 10+ {_f(c44['hindsight_cheated']['2010+Real'])} | Hold {_f(c44['hindsight_cheated']['2025-26Hold'])} | MaxW Sat={c44['maxw_vs_cheated_cagr_ratio']*100:.1f}%")

    print("\n=== 2. 11 CONTROLLED 1-TO-1 MECHANISM ABLATIONS (Pre25<=42.3% Close 5bp / Open 5bp / WF OOS) ===")
    for ab in summary["mechanism_ablations"]:
        p42 = ab["pre25_cap42.3"]
        op42 = ab["open5bp_of_pre25_42.3"]
        w42 = ab["wf_42.3"]
        w45 = ab["wf_45.5"]
        p42_s = f"${p42['wealth_10k_10p']:,.0f} ({_f(p42['2010+Real'])})" if p42 else "NONE"
        op_s = f"${op42['wealth_10k_10p']:,.0f} ({_f(op42['2010+Real'])})" if op42 else "NONE"
        h_s = _f(p42["2025-26Hold"]) if p42 else "NONE"
        print(f"  {ab['variant']:56s} | Cl5={p42_s} | Op5={op_s} | Hold={h_s} | WF42={_f(w42['2014+WF'])} | WF45={_f(w45['2014+WF'])}")

    print("\n=== 3. WALK-FORWARD OOS VS GRID DOF ===")
    for cap_k, rows in summary["wf_dof_curve"].items():
        print(f"  [{cap_k}]")
        for gname, gm in rows.items():
            print(f"    {gname:6s}: 14+WF {_f(gm['2014+WF'])} | 21+ {_f(gm['2021+'])} | Hold {_f(gm['2025-26Hold'])}")

    mc = summary["monte_carlo_15pct"]
    print(f"\n=== 4. MONTE CARLO +/-15% PLATEAU ({mc['n_draws']} draws) ===")
    print(f"  CAGR%: {mc['cagr_pct']} | MDD%: {mc['mdd_pct']} | Beat Base={mc['beat_base_strict_count']}/200 | Beat Fam4={mc['beat_fam4_strict_count']}/200")

    print("\n=== 5. 5-REGIME MACRO BREAKDOWN ===")
    for row in summary["regime_breakdown"]:
        parts = [f"{s} {row[s]['cagr_pct']:+5.1f}%/{row[s]['mdd_pct']:4.1f}%" for s in ("Ultra", "LowDD", "Base_Strict", "SOXL_BH")]
        print(f"  {row['regime']:26s} | " + " | ".join(parts))

    print("\n=== 6. FRICTION & GLD CAPACITY ===")
    for row in summary["friction_and_capacity"]:
        print(f"  {row['label']:38s}: $10k->${row['wealth_10k_10p']:11,.0f} | {_f(row['2010+Real'])}")


def main() -> None:
    p = argparse.ArgumentParser(description="Fam5 causal limit, ablation, and overfitting plateau audit.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = p.parse_args()
    summary = run_limit_audit(Path(args.data_dir), save_json=True)
    print_limit_report(summary)


if __name__ == "__main__":
    main()
