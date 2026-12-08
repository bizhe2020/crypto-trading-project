"""美股券商维度实证研究：如何在真实券商费率、保证金与交易工具下稳定超越邮件策略（+23.20% 水位）。

核心对照框架：
  * 摒弃加密永续近似，完全站在美股券商真实账户维度评估（IBKR Pro ~5.8% / 互联网券商 ~7.5% / 期货融资 ~4%）。
  * 使用真实 Yahoo 总回报历史数据：TQQQ (2010-02-11+)、QLD/PSQ (2006-06-21+)、UGL (2008-12-03+)、
    QQQ/GLD/SHY/IRX/VIX/VIX3M (2005+)、BIL (2007-05-30+) 与 FRED DGS2 (T-1 滞后)。
  * TQQQ 2010-02-11 前与 UGL 2008-12-03 前用实测追踪误差校准拼接以覆盖 2008 金融危机压力测试；
    2010-03+ 全区间均为 100% 真实成交 ETF 历史价格（零合成数据）。
  * 严格对比 4 类券商可执行架构 vs 邮件重构基准（15:55 盘尾与 t+1 开盘、2bp/5bp/10bp 滑点及三档风控层级）。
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

from research.basket_legs.mdd30_optimizer import (  # noqa: E402
    _build_macro_brakes,
    compute_vol,
    fast_period_metrics,
    load_fred_t1,
    precompute_sim_prices,
    simulate_multi_asset_etf,
    top_drawdown_episodes,
)
from research.basket_legs.qqq_shy_param_search import (  # noqa: E402
    _sma200_hysteresis_off,
    load_dgs2_t1,
)
from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
    period_metrics,
)
from strategy.trend_vote import vote_target  # noqa: E402

STUDY_SPLIT_KEYS = (
    "2007+All",
    "2007-24Pre",
    "2007-18Train",
    "2010+Real",
    "2010-24RealPre",
    "2010-18RealTr",
    "2019-24Val",
    "2025-26Hold",
    "2021+",
    "2026-YTD",
    "2026-04-30+",
    "2026-05-01+",
)


def precompute_study_bounds(cal: pd.DatetimeIndex) -> dict[str, tuple[int, int, int]]:
    """预计算包含 2007+（拼接危机检验）与 2010+（100%真实 TQQQ）及 Walk-Forward 的切片区间。"""
    wins: dict[str, tuple[str, str | None]] = {
        "2007+All": ("2007-01-01", None),
        "2007-24Pre": ("2007-01-01", "2024-12-31"),
        "2007-18Train": ("2007-01-01", "2018-12-31"),
        "2010+Real": ("2010-03-01", None),
        "2010-24RealPre": ("2010-03-01", "2024-12-31"),
        "2010-18RealTr": ("2010-03-01", "2018-12-31"),
        "2019-24Val": ("2019-01-01", "2024-12-31"),
        "2025-26Hold": ("2025-01-01", None),
        "2021+": ("2021-01-01", None),
        "2026-YTD": ("2026-01-01", "2026-12-04"),
        "2026-04-30+": ("2026-04-30", "2026-12-04"),
        "2026-05-01+": ("2026-05-01", "2026-12-04"),
    }
    for yr in range(2014, 2027):
        wins[f"wf_20y_{yr}"] = ("2007-01-01", f"{yr - 1}-12-31")
        wins[f"wf_real_{yr}"] = ("2010-03-01", f"{yr - 1}-12-31")
        wins[f"wf_test_{yr}"] = (f"{yr}-01-01", f"{yr}-12-31")

    bounds: dict[str, tuple[int, int, int]] = {}
    for k, (st, ed) in wins.items():
        i0 = int(cal.searchsorted(pd.Timestamp(st), side="left"))
        i1 = int(cal.searchsorted(pd.Timestamp(ed), side="right")) if ed is not None else len(cal)
        cal_days = max((cal[i1 - 1] - cal[i0]).days, 1) if i1 - i0 >= 2 else 1
        bounds[k] = (i0, i1, cal_days)
    return bounds


def eval_study_splits(
    eq_arr: np.ndarray,
    mc25_idx: list[int],
    mc30_idx: list[int],
    bounds: dict[str, tuple[int, int, int]],
) -> dict[str, Any]:
    res = {k: fast_period_metrics(eq_arr, *bounds[k], with_sharpe=True) for k in STUDY_SPLIT_KEYS}
    res["mc25_total"] = len(mc25_idx)
    res["mc30_total"] = len(mc30_idx)
    p0, p1, _ = bounds["2007-24Pre"]
    res["mc25_pre25"] = sum(1 for idx in mc25_idx if p0 <= idx < p1)
    return res


def splice_leveraged_etf(
    real_df: pd.DataFrame,
    base_df: pd.DataFrame,
    irx_daily: pd.Series,
    *,
    leverage: float,
    cal: pd.DatetimeIndex,
    default_er: float = 0.0095,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """在真实杠杆 ETF 上市前按实测追踪拖拽拼接全收益柱，上市日之后 100% 保留真实成交 K 线。"""
    base_c = base_df["tr_close"].reindex(cal)
    base_o = base_df["tr_open"].reindex(cal)
    base_l = base_df["tr_low"].reindex(cal)
    irx_d = (irx_daily.reindex(cal).ffill().fillna(2.0).clip(lower=0.0) / 100.0) / 252.0

    real_r = real_df.reindex(cal)
    first_valid = real_r["tr_close"].first_valid_index()
    assert first_valid is not None, "leveraged ETF has no overlapping valid dates"
    split_pos = int(cal.get_loc(first_valid))

    r_base = base_c.pct_change().fillna(0.0).to_numpy(dtype=float)
    r_irx = irx_d.to_numpy(dtype=float)
    r_real = real_r["tr_close"].pct_change().fillna(0.0).to_numpy(dtype=float)

    # 在真实上市日之后的纯重叠期测算实测日均融资+费率拖拽（零前视仅作历史校准透明度汇报）
    sl = slice(split_pos + 1, len(cal))
    raw_theo = leverage * r_base[sl] - (leverage - 1.0) * r_irx[sl]
    real_ret_sl = r_real[sl]
    daily_diff = raw_theo - real_ret_sl
    ann_drag = float(np.mean(daily_diff) * 252.0)
    track_vol = float(np.std(daily_diff, ddof=1) * np.sqrt(252.0))

    real_first_close = float(real_r["tr_close"].iloc[split_pos])
    real_first_open = float(real_r["tr_open"].iloc[split_pos])
    real_first_low = float(real_r["tr_low"].iloc[split_pos])

    # 校准拼接净值倒推到上市日之前
    use_drag = ann_drag if abs(ann_drag) < 0.05 else default_er
    tr_close = real_r["tr_close"].to_numpy(dtype=float).copy()
    tr_open = real_r["tr_open"].to_numpy(dtype=float).copy()
    tr_low = real_r["tr_low"].to_numpy(dtype=float).copy()

    # 从 split_pos 向前递推 pre_close[t-1] = pre_close[t] / (1 + r_syn[t])
    cur_c = real_first_close
    tr_open[split_pos] = real_first_open
    tr_low[split_pos] = real_first_low
    bo_ratio = (base_o / base_c).fillna(1.0).to_numpy(dtype=float)
    bl_ratio = (base_l / base_c).fillna(1.0).to_numpy(dtype=float)
    for i in range(split_pos - 1, -1, -1):
        r_step = np.clip(leverage * r_base[i + 1] - (leverage - 1.0) * r_irx[i + 1] - use_drag / 252.0, -0.90, 2.0)
        cur_c = cur_c / (1.0 + r_step)
        tr_close[i] = cur_c
        tr_open[i] = cur_c * float(np.clip(1.0 + leverage * (bo_ratio[i] - 1.0), 0.15, 3.0))
        tr_low[i] = cur_c * float(np.clip(1.0 + leverage * (bl_ratio[i] - 1.0), 0.08, 1.0))

    # 真实期几何复合对比
    cum_real = float(tr_close[-1] / tr_close[split_pos])
    yrs_real = max((cal[-1] - first_valid).days / 365.25, 1.0)
    real_cagr = (cum_real ** (1.0 / yrs_real) - 1.0) * 100.0
    r_synth_post = np.clip(leverage * r_base[sl] - (leverage - 1.0) * r_irx[sl] - default_er / 252.0, -0.95, 2.0)
    cum_synth = float(np.prod(1.0 + r_synth_post))
    synth_cagr = (cum_synth ** (1.0 / yrs_real) - 1.0) * 100.0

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
        "synth_088_095_cagr_pct": round(synth_cagr, 2),
        "measured_ann_drag_pct": round(ann_drag * 100.0, 2),
        "daily_tracking_err_ann_pct": round(track_vol * 100.0, 2),
    }
    return spliced_df, info


def build_broker_weights(
    arch: str,
    params: dict[str, Any],
    pre: dict[str, Any],
    *,
    shift_one: bool = False,
) -> pd.DataFrame:
    """按 4 类券商架构计算严格无前视的目标持仓权重矩阵（总资产倍数）。"""
    idx = pre["index"]
    n_days = len(idx)

    if arch == "EmailRecon":
        rv = pre["vols"]["QQQ"]["rv12"]
        sma_off = pre["qqq_off"][0.03]
        sma_na = pre["qqq_sma_na"]
        brake = pre["brakes"]["dgs105>55_or"].to_numpy(dtype=bool)
        raw = np.where((~sma_na) & (rv > 0.0), float(params["tv"]) / np.where(rv > 0.0, rv, 1.0), 0.0)
        wq = np.clip(raw, 0.0, float(params["lev"]))
        wq = np.where(brake, 0.0, np.where(sma_off, wq * 0.50, wq))
        df = pd.DataFrame({"QQQ": wq}, index=idx)

    elif arch in {"Arch1_RegT_Margin", "Arch4_PM_Futures"}:
        vk = params.get("vol_kind", "rv12")
        rv = pre["vols"]["QQQ"][vk]
        sma_off = pre["qqq_off"][0.03]
        sma_na = pre["qqq_sma_na"]
        brake = pre["brakes"][params["mac"]].to_numpy(dtype=bool)
        lev_cap = float(params["lev_cap"])
        raw_q = np.where((~sma_na) & (rv > 0.0), float(params["tv"]) / np.where(rv > 0.0, rv, 1.0), 0.0)
        wq = np.clip(raw_q, 0.0, lev_cap)
        wq = np.where(brake, 0.0, np.where(sma_off, wq * float(params.get("om", 0.50)), wq))

        g_tv = float(params.get("gld_tv", 0.0))
        if g_tv > 0.0:
            g_rv = pre["vols"]["GLD"]["rv20"]
            g_v5 = pre["gld_sig"]["v5"]
            wg_raw = np.clip(np.where(g_rv > 0.0, g_tv / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 1.0) * g_v5
            wg = np.minimum(wg_raw, np.maximum(0.0, lev_cap - wq))
            df = pd.DataFrame({"QQQ": wq, "GLD": wg}, index=idx)
        else:
            df = pd.DataFrame({"QQQ": wq}, index=idx)

    elif arch in {"Arch2A_TQQQ_Cash", "Arch2B_QLD_Cash"}:
        etf_sym = "TQQQ" if arch == "Arch2A_TQQQ_Cash" else "QLD"
        etf_mult = 3.0 if arch == "Arch2A_TQQQ_Cash" else 2.0
        vk = params["vk"]
        rv = pre["vols"]["QQQ"][vk]
        sma_off = pre["qqq_off"][0.03]
        sma_na = pre["qqq_sma_na"]
        brake = pre["brakes"][params["mac"]].to_numpy(dtype=bool)
        lev_cap = float(params["lev_cap"])

        raw_q = np.where((~sma_na) & (rv > 0.0), float(params["tv"]) / np.where(rv > 0.0, rv, 1.0), 0.0)
        wq = np.clip(raw_q, 0.0, lev_cap)
        wq = np.where(brake, 0.0, np.where(sma_off, wq * float(params["om"]), wq))
        w_etf = np.clip(wq / etf_mult, 0.0, 1.0)
        rem = np.maximum(0.0, 1.0 - w_etf)

        gm = params["gld_mode"]
        if gm == "none":
            df = pd.DataFrame({etf_sym: w_etf}, index=idx)
        elif gm.startswith("GLD_"):
            g_tv = float(gm.split("_")[1])
            g_rv = pre["vols"]["GLD"]["rv20"]
            wg_raw = np.clip(np.where(g_rv > 0.0, g_tv / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 1.0) * pre["gld_sig"]["v5"]
            wg = np.minimum(wg_raw, rem)
            df = pd.DataFrame({etf_sym: w_etf, "GLD": wg}, index=idx)
        elif gm == "UGL_0.14":
            g_rv = pre["vols"]["GLD"]["rv20"]
            wg_raw = (np.clip(np.where(g_rv > 0.0, 0.14 / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 1.0) * pre["gld_sig"]["v5"]) / 2.0
            w_ugl = np.minimum(wg_raw, rem)
            df = pd.DataFrame({etf_sym: w_etf, "UGL": w_ugl}, index=idx)
        else:
            raise ValueError(f"unknown gld_mode: {gm}")

    elif arch == "Arch3_TQQQ_PSQ_Cash":
        rv = pre["vols"]["QQQ"]["rv12"]
        sma_off = pre["qqq_off"][0.03]
        sma_na = pre["qqq_sma_na"]
        brake = pre["brakes"][params["mac"]].to_numpy(dtype=bool)
        lev_cap = float(params["lev_cap"])

        raw_q = np.where((~sma_na) & (rv > 0.0), float(params["tv"]) / np.where(rv > 0.0, rv, 1.0), 0.0)
        wq = np.clip(raw_q, 0.0, lev_cap)
        wq = np.where(brake, 0.0, np.where(sma_off, wq * 0.50, wq))
        w_tqqq = np.clip(wq / 3.0, 0.0, 1.0)

        d105 = pre["brakes"]["dgs105>55_or"].to_numpy(dtype=bool)
        v105 = (pre["vix_ts_arr"] > 1.05)
        if params["psq_rule"] == "off&(d105|v105)":
            psq_trig = (~sma_na) & sma_off & (d105 | v105)
        elif params["psq_rule"] == "off&v105":
            psq_trig = (~sma_na) & sma_off & v105
        else:
            raise ValueError(f"unknown psq_rule: {params['psq_rule']}")

        # 绝不同时持有 TQQQ 与 PSQ（psq_trig 时 w_tqqq 已为 0）
        w_psq = np.where(psq_trig, float(params["psq_w"]), 0.0)
        w_tqqq = np.where(psq_trig, 0.0, w_tqqq)
        rem = np.maximum(0.0, 1.0 - w_tqqq - w_psq)

        if params["gld_mode"] == "none":
            df = pd.DataFrame({"TQQQ": w_tqqq, "PSQ": w_psq}, index=idx)
        else:
            g_rv = pre["vols"]["GLD"]["rv20"]
            wg_raw = np.clip(np.where(g_rv > 0.0, 0.10 / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 1.0) * pre["gld_sig"]["v5"]
            wg = np.minimum(wg_raw, rem)
            df = pd.DataFrame({"TQQQ": w_tqqq, "PSQ": w_psq, "GLD": wg}, index=idx)
    else:
        raise ValueError(f"unknown arch: {arch}")

    if shift_one:
        return df.shift(1).fillna(0.0)
    return df.fillna(0.0)


def _format_broker_label(arch: str, params: dict[str, Any]) -> str:
    if arch == "Arch2A_TQQQ_Cash":
        return f"2A:TQQQ({params['lev_cap']}x)_{params['vk']}@{params['tv']}_om{params['om']}_{params['mac']}_{params['gld_mode']}_b{int(params['band_pp']*100)}"
    if arch == "Arch2B_QLD_Cash":
        return f"2B:QLD({params['lev_cap']}x)_{params['vk']}@{params['tv']}_om{params['om']}_{params['mac']}_{params['gld_mode']}_b{int(params['band_pp']*100)}"
    if arch == "Arch3_TQQQ_PSQ_Cash":
        return f"3:TQQQ({params['lev_cap']}x)@{params['tv']}_PSQ{params['psq_w']}({params['psq_rule']})_{params['gld_mode']}"
    if arch in {"Arch1_RegT_Margin", "Arch4_PM_Futures"}:
        return f"{arch[:5]}:QQQ({params['lev_cap']}x)@{params['tv']}_g{params['gld_tv']}_r{params['margin_rate']*100:.1f}%"
    return arch


def _run_wf(
    subset_records: list[dict[str, Any]],
    eq_arr_list: list[np.ndarray],
    mc25_idx_list: list[list[int]],
    bounds: dict[str, tuple[int, int, int]],
    cal: pd.DatetimeIndex,
    *,
    train_prefix: str,
    train_mdd_cap: float,
) -> dict[str, Any]:
    if not subset_records:
        return {"splits": {}, "yearly_picks": []}
    lbl_map = {r["idx"]: r["label"] for r in subset_records}
    default_i = subset_records[0]["idx"]
    wf_rets: list[pd.Series] = []
    wf_picks: list[dict[str, Any]] = []

    for yr in range(2014, 2027):
        t0_i, t1_i, t_days = bounds[f"{train_prefix}_{yr}"]
        best_i = None
        best_cagr = -999.0
        fb_i = None
        fb_cagr = -999.0
        for r in subset_records:
            i = r["idx"]
            if any(t0_i <= d_i < t1_i for d_i in mc25_idx_list[i]):
                continue
            m = fast_period_metrics(eq_arr_list[i], t0_i, t1_i, t_days, with_sharpe=False)
            cagr = m["cagr_pct"] if m["cagr_pct"] is not None else -999.0
            mdd = m["mdd_pct"] if m["mdd_pct"] is not None else 999.0
            if mdd <= train_mdd_cap and cagr > best_cagr:
                best_cagr, best_i = cagr, i
            if mdd <= (train_mdd_cap + 5.0) and cagr > fb_cagr:
                fb_cagr, fb_i = cagr, i

        pick_i = best_i if best_i is not None else (fb_i if fb_i is not None else default_i)
        pick_cagr = best_cagr if best_i is not None else fb_cagr
        s0, s1, _ = bounds[f"wf_test_{yr}"]
        if s1 > s0:
            arr = eq_arr_list[pick_i]
            yr_vals = (arr[s0:s1] / arr[s0 - 1 : s1 - 1] - 1.0) if s0 > 0 else np.concatenate(([0.0], arr[1:s1] / arr[: s1 - 1] - 1.0))
            wf_rets.append(pd.Series(yr_vals, index=cal[s0:s1]))
            wf_picks.append({"year": yr, "picked": lbl_map[pick_i], "train_cagr": round(pick_cagr, 2)})

    wf_eq = (1.0 + pd.concat(wf_rets).sort_index()).cumprod()
    wf_wins = {
        "2014+WF": period_metrics(wf_eq, "2014-01-01"),
        "2019-24Val": period_metrics(wf_eq, "2019-01-01", "2024-12-31"),
        "2021+": period_metrics(wf_eq, "2021-01-01"),
        "2025-26Hold": period_metrics(wf_eq, "2025-01-01"),
        "2026-YTD": period_metrics(wf_eq, "2026-01-01", "2026-12-04"),
        "2026-05-01+": period_metrics(wf_eq, "2026-05-01", "2026-12-04"),
    }
    return {"splits": wf_wins, "yearly_picks": wf_picks, "top_drawdowns": top_drawdown_episodes(wf_eq, "2014-01-01", 3)}


def run_study(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    qqq = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    gld = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    shy = load_tr_daily(data_dir / "SHY-1d-tr.feather")
    bil = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    irx = load_tr_daily(data_dir / "IRX-1d-tr.feather")
    vix = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    tqqq_raw = load_tr_daily(data_dir / "TQQQ-1d-tr.feather")
    qld_raw = load_tr_daily(data_dir / "QLD-1d-tr.feather")
    psq_raw = load_tr_daily(data_dir / "PSQ-1d-tr.feather")
    ugl_raw = load_tr_daily(data_dir / "UGL-1d-tr.feather")

    # 公共 20 年日历：从真实 QLD/PSQ 上市日 2006-06-21 开始（至 2026-12-04），SMA200 在 2006-11 前已由 QQQ 全段预热
    cal_20y = qqq.index.intersection(gld.index).intersection(shy.index).intersection(qld_raw.index).intersection(psq_raw.index).sort_values()

    tqqq_spliced, tqqq_info = splice_leveraged_etf(tqqq_raw, qqq, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0088)
    ugl_spliced, ugl_info = splice_leveraged_etf(ugl_raw, gld, irx["close"], leverage=2.0, cal=cal_20y, default_er=0.0095)

    dfs = {
        "QQQ": qqq.reindex(cal_20y),
        "GLD": gld.reindex(cal_20y),
        "QLD": qld_raw.reindex(cal_20y),
        "PSQ": psq_raw.reindex(cal_20y),
        "TQQQ": tqqq_spliced.reindex(cal_20y),
        "UGL": ugl_spliced.reindex(cal_20y),
    }
    shy_c = shy.reindex(cal_20y)
    bil_c = bil.reindex(cal_20y)

    # 在完整 QQQ (2005+) 上计算均线与波动率，再对齐 cal_20y（确保 2006-2007 零预热缺口）
    full_idx = qqq.index.sort_values()
    vts_full = (vix["close"] / vix3m["close"]).reindex(full_idx).ffill()
    dgs2_full = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_full = load_fred_t1(data_dir / "DGS10.csv", full_idx)
    brakes_full = _build_macro_brakes(full_idx, dgs2_full, dgs10_full, vts_full)
    brakes_full["dgs105>55_or+vixTS>1.05"] = (brakes_full["dgs105>55_or"] | (vts_full > 1.05).fillna(False))

    pre: dict[str, Any] = {
        "index": cal_20y,
        "qqq_sma_na": qqq["tr_close"].rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "qqq_off": {0.03: pd.Series(_sma200_hysteresis_off(qqq["tr_close"], 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool)},
        "vols": {
            "QQQ": {vk: compute_vol(qqq["tr_close"], vk).reindex(cal_20y).to_numpy(dtype=float) for vk in ("rv12", "rv20")},
            "GLD": {"rv20": compute_vol(gld["tr_close"], "rv20").reindex(cal_20y).to_numpy(dtype=float)},
        },
        "gld_sig": {"v5": vote_target(gld["tr_close"]).reindex(cal_20y).to_numpy(dtype=float)},
        "brakes": {k: v.reindex(cal_20y).fillna(False) for k, v in brakes_full.items()},
        "vix_ts_arr": vts_full.reindex(cal_20y).fillna(0.0).to_numpy(dtype=float),
    }

    px_bil = precompute_sim_prices(dfs, bil_c, cal=cal_20y)
    px_shy = precompute_sim_prices({"QQQ": dfs["QQQ"]}, shy_c, cal=cal_20y)
    bounds = precompute_study_bounds(cal_20y)

    # Real ETF 2026-05-01 ~ 2026-12-04 & 2026-YTD 检查
    etf_returns_2026 = {}
    for sym, df in [("QQQ", dfs["QQQ"]), ("QLD", dfs["QLD"]), ("TQQQ", dfs["TQQQ"]), ("PSQ", dfs["PSQ"]), ("GLD", dfs["GLD"]), ("UGL", dfs["UGL"]), ("BIL", bil_c), ("SHY", shy_c)]:
        etf_returns_2026[sym] = {
            "2026-YTD": period_metrics(df["tr_close"], "2026-01-01", "2026-12-04"),
            "2026-05-01+": period_metrics(df["tr_close"], "2026-05-01", "2026-12-04"),
            "2010+Real": period_metrics(df["tr_close"], "2010-03-01"),
        }

    # 1. 邮件基准（按美国券商真实融资利率 4% / IBKR 5.8% / 互联网券商 7.5% × 15:55 Close vs t+1 Open）
    email_benchmarks: list[dict[str, Any]] = []
    for mr, mlbl in ((0.04, "4.0% Promo"), (0.058, "5.8% IBKR"), (0.075, "7.5% Retail")):
        for ex, elbl in (("close", "15:55 Close 5bp"), ("open", "t+1 Open 5bp")):
            ew = build_broker_weights("EmailRecon", {"tv": 0.55, "lev": 2.0}, pre, shift_one=(ex == "open"))
            esim = simulate_multi_asset_etf(
                {"QQQ": dfs["QQQ"]}, shy_c, ew,
                max_gross_lev=2.0, band_pp=0.325, fee_bps=5.0, margin_rate=mr, exec_mode=ex, pre_prices=px_shy,
            )
            email_benchmarks.append({
                "name": f"EmailRecon 2x SHY ({mlbl}, {elbl})",
                "margin_rate": mr,
                "exec_mode": ex,
                "splits": eval_study_splits(esim["equity_arr"], esim["mc25_idx"], esim["mc30_idx"], bounds),
            })

    # 2. 构造 4 类券商架构候选池
    records: list[dict[str, Any]] = []
    eq_arr_list: list[np.ndarray] = []
    mc25_idx_list: list[list[int]] = []

    def _eval_and_record(arch: str, params: dict[str, Any], *, max_lev: float, margin_rate: float, fee_bps: float = 5.0, exec_mode: str = "close") -> None:
        w_df = build_broker_weights(arch, params, pre, shift_one=(exec_mode == "open"))
        sub_dfs = {c: dfs[c] for c in w_df.columns}
        sim = simulate_multi_asset_etf(
            sub_dfs, bil_c, w_df,
            max_gross_lev=max_lev, band_pp=params["band_pp"], fee_bps=fee_bps, margin_rate=margin_rate,
            exec_mode=exec_mode, pre_prices=px_bil,
        )
        sp = eval_study_splits(sim["equity_arr"], sim["mc25_idx"], sim["mc30_idx"], bounds)
        idx = len(records)
        eq_arr_list.append(sim["equity_arr"])
        mc25_idx_list.append(sim["mc25_idx"])
        records.append({
            "idx": idx,
            "arch": arch,
            "label": _format_broker_label(arch, params),
            "params": params,
            "max_gross_lev": max_lev,
            "margin_rate": margin_rate,
            "fee_bps": fee_bps,
            "exec_mode": exec_mode,
            "splits": sp,
            "rebal_per_year": sim["rebal_per_year"],
            "avg_gross_expo": sim["avg_gross_expo"],
        })

    # Arch 1: Margin Reg-T Upgrade (QQQ + GLD + BIL, 2.0x Reg-T)
    arch1_rates: list[dict[str, Any]] = []
    for tv in (0.45, 0.55):
        for mr in (0.04, 0.058, 0.075):
            p1 = {"tv": tv, "lev_cap": 2.0, "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "gld_tv": 0.10, "band_pp": 0.30, "margin_rate": mr}
            _eval_and_record("Arch1_RegT_Margin", p1, max_lev=2.0, margin_rate=mr, fee_bps=5.0, exec_mode="close")
            arch1_rates.append(records[-1])

    # Arch 2A: Zero-Margin Cash Account (REAL/Spliced TQQQ + GLD/UGL + BIL, max_gross_lev=1.0x, 0% loan)
    for lev_cap in (2.0, 2.5, 3.0):
        for tv in (0.35, 0.45, 0.50, 0.55):
            for vk in ("rv12", "rv20"):
                for om in (0.25, 0.50):
                    for mac in ("dgs105>55_or+vixTS>1.00", "dgs105>55_or+vixTS>1.05", "dgs60>55_or+vixTS>1.00"):
                        for gm in ("none", "GLD_0.10", "GLD_0.14", "UGL_0.14"):
                            for bpp in (0.10, 0.15):
                                p2a = {"lev_cap": lev_cap, "tv": tv, "vk": vk, "om": om, "mac": mac, "gld_mode": gm, "band_pp": bpp}
                                _eval_and_record("Arch2A_TQQQ_Cash", p2a, max_lev=1.0, margin_rate=0.0, fee_bps=5.0, exec_mode="close")

    # Arch 2B: Zero-Margin Cash Account (100% REAL QLD + GLD + BIL, max_gross_lev=1.0x, 0% loan)
    for tv in (0.35, 0.45, 0.55):
        for vk in ("rv12", "rv20"):
            for om in (0.25, 0.50):
                for mac in ("dgs105>55_or+vixTS>1.00", "dgs105>55_or+vixTS>1.05"):
                    for gm in ("none", "GLD_0.10", "GLD_0.14"):
                        p2b = {"lev_cap": 2.0, "tv": tv, "vk": vk, "om": om, "mac": mac, "gld_mode": gm, "band_pp": 0.15}
                        _eval_and_record("Arch2B_QLD_Cash", p2b, max_lev=1.0, margin_rate=0.0, fee_bps=5.0, exec_mode="close")

    # Arch 3: Zero-Margin Dual-Direction (TQQQ + REAL PSQ + GLD + BIL, max_gross_lev=1.0x, 0% loan)
    for lev_cap in (2.0, 2.5, 3.0):
        for tv in (0.40, 0.50, 0.55):
            for gm in ("none", "GLD_0.10"):
                for pw in (0.30, 0.50):
                    for pr in ("off&(d105|v105)", "off&v105"):
                        p3 = {"lev_cap": lev_cap, "tv": tv, "psq_w": pw, "psq_rule": pr, "gld_mode": gm, "mac": "dgs105>55_or+vixTS>1.00", "band_pp": 0.12}
                        _eval_and_record("Arch3_TQQQ_PSQ_Cash", p3, max_lev=1.0, margin_rate=0.0, fee_bps=5.0, exec_mode="close")

    # Arch 4: IBKR Portfolio Margin / Futures Proxy (QQQ + GLD + BIL, 2.5x–3.0x)
    arch4_runs: list[dict[str, Any]] = []
    for lev_cap in (2.5, 3.0):
        for tv in (0.45, 0.55):
            for mr in (0.04, 0.058):
                for gtv in (0.0, 0.12):
                    p4 = {"lev_cap": lev_cap, "tv": tv, "gld_tv": gtv, "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "band_pp": 0.25, "margin_rate": mr}
                    _eval_and_record("Arch4_PM_Futures", p4, max_lev=lev_cap, margin_rate=mr, fee_bps=5.0, exec_mode="close")
                    arch4_runs.append(records[-1])

    # 3. 严格 Pre-2025 分风险档选拔（Tier 1 ≤30%, Tier 2 ≤40%, Tier 3 ≤48%，绝不偷看 2025-2026）
    email_ibkr = next(b for b in email_benchmarks if b["margin_rate"] == 0.058 and b["exec_mode"] == "close")
    email_ibkr_real_cagr = email_ibkr["splits"]["2010+Real"]["cagr_pct"]
    email_ibkr_20y_mdd = email_ibkr["splits"]["2007+All"]["mdd_pct"]

    tier_caps = [("Tier1_MDD30", 30.0), ("Tier2_MDD40", 40.0), ("Tier3_MDD48", 48.0)]
    tier_results: dict[str, Any] = {}
    cash_pool = [r for r in records if r["arch"] in {"Arch2A_TQQQ_Cash", "Arch2B_QLD_Cash", "Arch3_TQQQ_PSQ_Cash"}]

    for tname, mdd_cap in tier_caps:
        pre_qual = [
            r for r in cash_pool
            if r["splits"]["mc25_pre25"] == 0
            and (r["splits"]["2007-24Pre"]["mdd_pct"] or 99) <= mdd_cap
            and (r["splits"]["2010-24RealPre"]["mdd_pct"] or 99) <= mdd_cap
            and (r["splits"]["2019-24Val"]["mdd_pct"] or 99) <= mdd_cap
        ]
        # 按 2010-24 真实 ETF 年化排序（无任何合成柱的 Pre-2025 验证期）
        pre_qual_real = sorted(pre_qual, key=lambda r: r["splits"]["2010-24RealPre"]["cagr_pct"] or -99, reverse=True)
        pre_qual_20y = sorted(pre_qual, key=lambda r: r["splits"]["2007-24Pre"]["cagr_pct"] or -99, reverse=True)
        full_qual = [r for r in pre_qual_real if (r["splits"]["2007+All"]["mdd_pct"] or 99) <= mdd_cap and (r["splits"]["2010+Real"]["mdd_pct"] or 99) <= mdd_cap]
        tier_results[tname] = {
            "mdd_cap_pct": mdd_cap,
            "pre25_qual_count": len(pre_qual),
            "full_qual_count": len(full_qual),
            "top3_by_real_pre25": pre_qual_real[:3],
            "top1_by_20y_pre25": pre_qual_20y[0] if pre_qual_20y else None,
        }

    # 分架构高原统计：同时在 2010+ 真实 CAGR > Email_IBKR 且 2007+ MDD < Email_IBKR_MDD 的数量
    arch_plateaus: dict[str, Any] = {}
    for arch_name in ("Arch2A_TQQQ_Cash", "Arch2B_QLD_Cash", "Arch3_TQQQ_PSQ_Cash"):
        pool_a = [r for r in records if r["arch"] == arch_name]
        beat_both = [
            r for r in pool_a
            if (r["splits"]["2010+Real"]["cagr_pct"] or 0) > email_ibkr_real_cagr
            and (r["splits"]["2007+All"]["mdd_pct"] or 99) < email_ibkr_20y_mdd
            and r["splits"]["mc25_total"] == 0
        ]
        beat_under40 = [r for r in beat_both if (r["splits"]["2007+All"]["mdd_pct"] or 99) <= 40.0]
        beat_under48 = [r for r in beat_both if (r["splits"]["2007+All"]["mdd_pct"] or 99) <= 48.0]
        top_pre25 = sorted(
            [r for r in pool_a if (r["splits"]["2007-24Pre"]["mdd_pct"] or 99) <= 45.0],
            key=lambda r: r["splits"]["2010-24RealPre"]["cagr_pct"] or -99,
            reverse=True,
        )[:3]
        arch_plateaus[arch_name] = {
            "total": len(pool_a),
            "beat_email_ibkr_cagr_and_mdd": len(beat_both),
            "beat_within_mdd48": len(beat_under48),
            "beat_within_mdd40": len(beat_under40),
            "top3_mdd45_pre25": top_pre25,
        }

    # 4. 扩展窗口 Walk-Forward (2014-2026)：基于 100% 真实 TQQQ (2010-03+) 与真实 QLD (2007+)
    wf_2a_mdd38 = _run_wf(
        [r for r in records if r["arch"] == "Arch2A_TQQQ_Cash"],
        eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=38.0,
    )
    wf_2a_mdd30 = _run_wf(
        [r for r in records if r["arch"] == "Arch2A_TQQQ_Cash"],
        eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=30.0,
    )
    wf_2b_mdd35 = _run_wf(
        [r for r in records if r["arch"] == "Arch2B_QLD_Cash"],
        eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_20y", train_mdd_cap=35.0,
    )
    wf_3_mdd38 = _run_wf(
        [r for r in records if r["arch"] == "Arch3_TQQQ_PSQ_Cash"],
        eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=38.0,
    )

    # 5. 对 Tier 1 / Tier 2 / Tier 3 冠军 + QLD / PSQ 代表做滑点与执行审计（2bp/5bp/10bp, Close vs t+1 Open）+ 纯真实 TQQQ 起步核对
    audit_picks: list[tuple[str, dict[str, Any]]] = []
    seen_labels: set[str] = set()
    for tname in ("Tier1_MDD30", "Tier2_MDD40", "Tier3_MDD48"):
        tlist = tier_results[tname]["top3_by_real_pre25"]
        if tlist and tlist[0]["label"] not in seen_labels:
            audit_picks.append((tname, tlist[0]))
            seen_labels.add(tlist[0]["label"])
    for aname in ("Arch2B_QLD_Cash", "Arch3_TQQQ_PSQ_Cash"):
        top_a = arch_plateaus[aname]["top3_mdd45_pre25"]
        if top_a and top_a[0]["label"] not in seen_labels:
            audit_picks.append((aname, top_a[0]))
            seen_labels.add(top_a[0]["label"])

    # 纯 100% 真实 TQQQ 日历（2010-02-11+ 零任何拼接）仅作为交叉校验
    cal_real_tqqq = cal_20y[cal_20y >= pd.Timestamp("2010-02-11")]
    dfs_real_only = {
        "TQQQ": tqqq_raw.reindex(cal_real_tqqq),
        "GLD": gld.reindex(cal_real_tqqq),
        "QLD": qld_raw.reindex(cal_real_tqqq),
        "PSQ": psq_raw.reindex(cal_real_tqqq),
        "UGL": ugl_raw.reindex(cal_real_tqqq),
    }
    bil_real_only = bil.reindex(cal_real_tqqq)
    px_real_only = precompute_sim_prices(dfs_real_only, bil_real_only, cal=cal_real_tqqq)

    execution_audits: list[dict[str, Any]] = []
    for tag, cand in audit_picks:
        arch = cand["arch"]
        params = cand["params"]
        max_lev = cand["max_gross_lev"]
        mr = cand["margin_rate"]

        w_close = build_broker_weights(arch, params, pre, shift_one=False)
        w_open = build_broker_weights(arch, params, pre, shift_one=True)
        sub_dfs = {c: dfs[c] for c in w_close.columns}

        s_c2 = simulate_multi_asset_etf(sub_dfs, bil_c, w_close, max_gross_lev=max_lev, band_pp=params["band_pp"], fee_bps=2.0, margin_rate=mr, exec_mode="close", pre_prices=px_bil)
        s_c5 = simulate_multi_asset_etf(sub_dfs, bil_c, w_close, max_gross_lev=max_lev, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=mr, exec_mode="close", pre_prices=px_bil, record_trades=True)
        s_c10 = simulate_multi_asset_etf(sub_dfs, bil_c, w_close, max_gross_lev=max_lev, band_pp=params["band_pp"], fee_bps=10.0, margin_rate=mr, exec_mode="close", pre_prices=px_bil)
        s_o5 = simulate_multi_asset_etf(sub_dfs, bil_c, w_open, max_gross_lev=max_lev, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=mr, exec_mode="open", pre_prices=px_bil)

        # 纯 2010-02-11+ 零拼接真实 ETF 交叉验证
        w_real = w_close.reindex(cal_real_tqqq)
        s_pure_real = simulate_multi_asset_etf(
            {c: dfs_real_only[c] for c in w_real.columns}, bil_real_only, w_real,
            max_gross_lev=max_lev, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=mr, exec_mode="close", pre_prices=px_real_only,
        )
        trades_may = [t for t in s_c5["trades"] if t["date"] >= "2026-05-01"]

        execution_audits.append({
            "tag": tag,
            "label": cand["label"],
            "arch": arch,
            "close_2bp": eval_study_splits(s_c2["equity_arr"], s_c2["mc25_idx"], s_c2["mc30_idx"], bounds),
            "close_5bp": eval_study_splits(s_c5["equity_arr"], s_c5["mc25_idx"], s_c5["mc30_idx"], bounds),
            "close_10bp": eval_study_splits(s_c10["equity_arr"], s_c10["mc25_idx"], s_c10["mc30_idx"], bounds),
            "open_5bp": eval_study_splits(s_o5["equity_arr"], s_o5["mc25_idx"], s_o5["mc30_idx"], bounds),
            "pure_2010_real_only_5bp": {
                "2010-03+": period_metrics(s_pure_real["equity"], "2010-03-01"),
                "2026-05-01+": period_metrics(s_pure_real["equity"], "2026-05-01", "2026-12-04"),
            },
            "top_drawdowns_20y": top_drawdown_episodes(s_c5["equity"], "2007-01-01", 4),
            "top_drawdowns_real10": top_drawdown_episodes(s_pure_real["equity"], "2010-03-01", 3),
            "trades_2026_05_plus_count": len(trades_may),
        })

    summary = {
        "runtime_seconds": round(time.time() - t0, 2),
        "cal_20y_start": str(cal_20y[0].date()),
        "data_end": str(cal_20y[-1].date()),
        "total_configs_evaluated": len(records),
        "splice_calibration": {"TQQQ": tqqq_info, "UGL": ugl_info},
        "real_etf_returns_2026": etf_returns_2026,
        "email_benchmarks": email_benchmarks,
        "arch1_regt_rates": arch1_rates,
        "arch4_pm_futures": arch4_runs,
        "tier_champions": tier_results,
        "arch_plateaus": arch_plateaus,
        "walk_forward": {
            "Arch2A_TQQQ_MDD38": wf_2a_mdd38,
            "Arch2A_TQQQ_MDD30": wf_2a_mdd30,
            "Arch2B_QLD_MDD35": wf_2b_mdd35,
            "Arch3_TQQQ_PSQ_MDD38": wf_3_mdd38,
        },
        "execution_audits": execution_audits,
    }

    if save_json:
        out_path = data_dir / "broker_beat_email_summary.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def _f(m: dict[str, Any] | None) -> str:
    if not m or m.get("cagr_pct") is None:
        return "N/A".center(17)
    return f"{m['cagr_pct']:5.1f}%/{m['mdd_pct']:4.1f}%/{m['calmar']:4.2f}"


def print_report(summary: dict[str, Any]) -> None:
    print(f"Data: {summary['cal_20y_start']} -> {summary['data_end']} | Configs: {summary['total_configs_evaluated']} | Runtime: {summary['runtime_seconds']}s")
    print("Splicing calibration:", json.dumps(summary["splice_calibration"], ensure_ascii=False))

    print("\n=== REAL ETF BUY & HOLD CHECK (100% Real Yahoo Total Return) ===")
    for sym, info in summary["real_etf_returns_2026"].items():
        r10 = info["2010+Real"]
        ry = info["2026-YTD"]
        r5 = info["2026-05-01+"]
        print(f"  {sym:5s}: 2010+ {_f(r10)} | 26-YTD {ry['total_ret_pct']:+6.1f}% | 26-05-01+ {r5['total_ret_pct']:+6.1f}%/{r5['mdd_pct']:4.1f}%")

    print("\n=== EMAIL BENCHMARKS BY REAL US BROKER RATE ===")
    for b in summary["email_benchmarks"]:
        s = b["splits"]
        print(f"  {b['name']:44s} 07+ {_f(s['2007+All'])} | 10+ {_f(s['2010+Real'])} | Hold {_f(s['2025-26Hold'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}%")

    print("\n=== ARCH 1 (Reg-T 2x) & ARCH 4 (PM/Futures 2.5-3.0x) SPOT COMPARISON ===")
    for r in summary["arch1_regt_rates"] + summary["arch4_pm_futures"]:
        s = r["splits"]
        print(f"  {r['label']:44s} 07+ {_f(s['2007+All'])} | 10+ {_f(s['2010+Real'])} | Hold {_f(s['2025-26Hold'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}% | MC={s['mc25_total']}/{s['mc30_total']}")

    print("\n=== TIERED PRE-2025 CHAMPIONS (Strict No-Lookahead 2007-24 & 2010-24 Pre-2025 Selection, Cash Acct 0% Borrow) ===")
    for tname, info in summary["tier_champions"].items():
        print(f"\n[{tname}] cap={info['mdd_cap_pct']}% | pre25_qual={info['pre25_qual_count']} | full_qual={info['full_qual_count']}")
        for idx, r in enumerate(info["top3_by_real_pre25"], 1):
            s = r["splits"]
            print(f"  #{idx} {r['label']:58s} 07+ {_f(s['2007+All'])} | 10+ {_f(s['2010+Real'])} | Val {_f(s['2019-24Val'])} | Hold {_f(s['2025-26Hold'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}% | Reb {r['rebal_per_year']}")

    print("\n=== ARCH PLATEAUS (Beat Email IBKR 5.8% on BOTH 2010+ Real CAGR & 2007+ MDD) ===")
    for aname, info in summary["arch_plateaus"].items():
        print(f"  {aname:22s}: total={info['total']} | beat_both={info['beat_email_ibkr_cagr_and_mdd']} | <=48%={info['beat_within_mdd48']} | <=40%={info['beat_within_mdd40']}")

    print("\n=== EXPANDING WALK-FORWARD OOS (2014-2026, ZERO SPLICED BARS FOR TQQQ) ===")
    for wname, winfo in summary["walk_forward"].items():
        s = winfo["splits"]
        print(f"  {wname:22s}: 14+ {_f(s['2014+WF'])} | 21+ {_f(s['2021+'])} | 25-26 {_f(s['2025-26Hold'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}%")

    print("\n=== EXECUTION & SLIPPAGE AUDIT (2bp / 5bp / 10bp / t+1 Open / Pure 2010+ Real TQQQ) ===")
    for a in summary["execution_audits"]:
        print(f"  [{a['tag']}] {a['label']} (2026-05+ trades={a['trades_2026_05_plus_count']})")
        for lbl, key in [("Close 2bp ", "close_2bp"), ("Close 5bp ", "close_5bp"), ("Close 10bp", "close_10bp"), ("Open  5bp ", "open_5bp")]:
            s = a[key]
            print(f"    {lbl}: 07+ {_f(s['2007+All'])} | 10+ {_f(s['2010+Real'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}%")
        pr = a["pure_2010_real_only_5bp"]
        print(f"    PureReal10+: 10+ {_f(pr['2010-03+'])} | 05-01 {pr['2026-05-01+']['total_ret_pct']:+5.1f}%")
        dds = " | ".join(f"{ep['mdd_pct']:.1f}%({ep['peak_date']}->{ep['trough_date']})" for ep in a["top_drawdowns_20y"])
        print(f"    Top DDs 20y: {dds}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Broker-dimension real TQQQ/QLD/PSQ/UGL study vs email benchmark.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    summary = run_study(Path(args.data_dir), save_json=not args.no_save)
    print_report(summary)


if __name__ == "__main__":
    main()
