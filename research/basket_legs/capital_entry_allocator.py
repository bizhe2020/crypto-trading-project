"""100万实盘资金自我位置诊断、开启窗口评估、回撤入场时机与风险预算配置研究。

核心回答四大实盘决策问题（2010-04-01 ~ 2026-12-04 100% 真实 ETF 检验，zero lookahead）：
  1. 当前策略高于自身百分之多少的时间？（SMA50/100/200 占优比例、距新高回撤分位、滚动持有胜率、仓位态分布）
  2. 现在是否是合适的开启时间？（结合最新实盘信号与历史 100% BIL 避险窗同态后续 1 年胜率）
  3. 回撤多少时是最佳入场 / 加仓点？（分档回撤期望收益 vs 100% 死等深回撤踏空陷阱）
  4. 假设 100 万资金，如何科学分配？（70/30 黄金坑狙击配置 vs 稳健半仓 vs 满火力配置，含 USD/RMB 实盘对照）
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
    load_fred_t1,
    precompute_sim_prices,
)
from research.basket_legs.qqq_shy_param_search import (  # noqa: E402
    _sma200_hysteresis_off,
    load_dgs2_t1,
)
from research.basket_legs.relay_limit_audit import LOWDD_PARAMS, ULTRA_PARAMS  # noqa: E402
from research.basket_legs.soxl_max_return_study import (  # noqa: E402
    build_max_return_weights,
    splice_inverse_or_lev_etf,
)
from research.basket_legs.soxl_mechanism_study import simulate_asymmetric_band_etf  # noqa: E402
from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
    period_metrics,
)
from scripts.ops.us_etf_signal import (  # noqa: E402
    build_broker_relay_plan,
    compute_broker_relay_signals,
)
from strategy.trend_vote import vote_target  # noqa: E402


def compute_self_positioning(
    eq: pd.Series,
    *,
    eval_start: str | None = None,
) -> dict[str, Any]:
    """严格因果计算策略净值相对自身均线、历史高点与滚动未来持有期的胜率位置。"""
    s_full = eq.dropna().astype(float)
    if len(s_full) < 2:
        raise ValueError("equity series must have at least 2 observations")

    hwm_full = s_full.cummax()
    dd_full = (1.0 - s_full / hwm_full) * 100.0
    sma50_full = s_full.rolling(50).mean()
    sma100_full = s_full.rolling(100).mean()
    sma200_full = s_full.rolling(200).mean()
    dist200_full = (s_full / sma200_full - 1.0) * 100.0
    above200_full = s_full > sma200_full

    if eval_start is not None:
        mask = s_full.index >= pd.Timestamp(eval_start)
        s = s_full.loc[mask]
        dd = dd_full.loc[mask]
        s50 = sma50_full.loc[mask]
        s100 = sma100_full.loc[mask]
        s200 = sma200_full.loc[mask]
        dist200 = dist200_full.loc[mask]
    else:
        s = s_full
        dd = dd_full
        s50 = sma50_full
        s100 = sma100_full
        s200 = sma200_full
        dist200 = dist200_full

    eq_arr = s.to_numpy(dtype=float)
    dd_arr = dd.to_numpy(dtype=float)
    valid200 = dist200.dropna().to_numpy(dtype=float)
    cur_dist200 = float(dist200.iloc[-1]) if pd.notna(dist200.iloc[-1]) else 0.0
    dist200_pctile = float(np.mean(valid200 <= cur_dist200) * 100.0) if len(valid200) else 0.0
    dist200_med = float(np.median(valid200)) if len(valid200) else 0.0

    # Trailing 3M / 6M / 12M returns & percentiles
    trail_stats: dict[str, dict[str, float]] = {}
    for lbl, win in (("3M", 63), ("6M", 126), ("12M", 252)):
        tr_ser = s_full.pct_change(win).reindex(s.index).dropna() * 100.0
        if len(tr_ser):
            cur_r = float(tr_ser.iloc[-1])
            trail_stats[lbl] = {
                "current_pct": round(cur_r, 1),
                "percentile": round(float(np.mean(tr_ser.to_numpy(dtype=float) <= cur_r) * 100.0), 1),
            }

    # Rolling forward win rate: % of entry days where holding H bars ends > entry cost
    horizons: list[dict[str, Any]] = []
    for h_lbl, h_days in (
        ("1M (21d)", 21),
        ("3M (63d)", 63),
        ("6M (126d)", 126),
        ("1Y (252d)", 252),
        ("2Y (504d)", 504),
        ("3Y (756d)", 756),
    ):
        if len(eq_arr) > h_days:
            fwd = (eq_arr[h_days:] / eq_arr[:-h_days] - 1.0) * 100.0
            horizons.append({
                "horizon": h_lbl,
                "days": h_days,
                "win_rate_pct": round(float(np.mean(fwd > 0.0) * 100.0), 1),
                "median_ret_pct": round(float(np.median(fwd)), 1),
                "p10_ret_pct": round(float(np.percentile(fwd, 10)), 1),
            })

    def _valid_above(ser: pd.Series) -> float:
        m = ser.notna()
        if not bool(m.any()):
            return 0.0
        return round(float(np.mean(s.loc[m].to_numpy(dtype=float) > ser.loc[m].to_numpy(dtype=float)) * 100.0), 1)

    ath_pos = int(np.argmax(eq_arr))
    summary = {
        "as_of": str(s.index[-1].date()),
        "ath_date": str(s.index[ath_pos].date()),
        "current_dd_pct": round(float(dd_arr[-1]), 2),
        "above_sma50_pct": _valid_above(s50),
        "above_sma100_pct": _valid_above(s100),
        "above_sma200_pct": _valid_above(s200),
        "current_dist_sma200_pct": round(cur_dist200, 2),
        "current_dist_sma200_percentile": round(dist200_pctile, 1),
        "dist_sma200_median_pct": round(dist200_med, 2),
        "dd_within_pct": {
            "le_2": round(float(np.mean(dd_arr <= 2.0) * 100.0), 1),
            "le_5": round(float(np.mean(dd_arr <= 5.0) * 100.0), 1),
            "le_10": round(float(np.mean(dd_arr <= 10.0) * 100.0), 1),
            "le_15": round(float(np.mean(dd_arr <= 15.0) * 100.0), 1),
            "le_20": round(float(np.mean(dd_arr <= 20.0) * 100.0), 1),
        },
        "dd_deeper_pct": {
            "ge_15": round(float(np.mean(dd_arr >= 15.0) * 100.0), 1),
            "ge_20": round(float(np.mean(dd_arr >= 20.0) * 100.0), 1),
            "ge_25": round(float(np.mean(dd_arr >= 25.0) * 100.0), 1),
            "ge_30": round(float(np.mean(dd_arr >= 30.0) * 100.0), 1),
        },
        "trailing_returns": trail_stats,
        "rolling_forward_win_rates": horizons,
    }
    return {
        "summary": summary,
        "series": {
            "dd_pct": dd,
            "dist_sma200_pct": dist200,
            "above_sma200": above200_full.reindex(s.index).fillna(False),
        },
    }


def simulate_dynamic_sniper_allocation(
    r_strat: np.ndarray,
    r_cash: np.ndarray,
    dd_strat_pct: np.ndarray,
    *,
    base_w: float = 0.70,
    tier1_dd: float = 12.0,
    tier1_w: float = 0.85,
    tier2_dd: float = 22.0,
    tier2_w: float = 1.00,
    rebal_step: int = 63,
) -> np.ndarray:
    """严格因果 70/30 回撤狙击配置：第 i 根 K 线收益仅使用收盘 i-1 已知的 dd_strat_pct[i-1] 权重。"""
    rs = np.asarray(r_strat, dtype=float)
    rc = np.asarray(r_cash, dtype=float)
    dd = np.asarray(dd_strat_pct, dtype=float)
    n = len(rs)
    if len(rc) != n or len(dd) != n:
        raise ValueError("r_strat, r_cash, and dd_strat_pct must have equal lengths")
    if n == 0:
        return np.array([], dtype=float)

    out = np.empty(n, dtype=float)
    out[0] = 1.0
    v_s = float(base_w)
    v_c = 1.0 - float(base_w)
    tier = 0

    for i in range(1, n):
        # Strictly causal check at close i - 1 BEFORE observing bar i's return
        prev_dd = float(dd[i - 1])
        tot_prev = v_s + v_c
        if prev_dd <= 1e-9 and tier > 0:
            tier = 0
            v_s, v_c = tot_prev * float(base_w), tot_prev * (1.0 - float(base_w))
        elif prev_dd >= float(tier2_dd) and tier < 2:
            tier = 2
            v_s, v_c = tot_prev * float(tier2_w), tot_prev * (1.0 - float(tier2_w))
        elif prev_dd >= float(tier1_dd) and tier < 1:
            tier = 1
            v_s, v_c = tot_prev * float(tier1_w), tot_prev * (1.0 - float(tier1_w))
        elif tier == 0 and rebal_step > 0 and ((i - 1) > 0) and ((i - 1) % rebal_step == 0):
            v_s, v_c = tot_prev * float(base_w), tot_prev * (1.0 - float(base_w))

        v_s *= 1.0 + rs[i]
        v_c *= 1.0 + rc[i]
        out[i] = v_s + v_c
    return out


def evaluate_rolling_deployment(
    eq_arr: np.ndarray,
    cash_arr: np.ndarray,
    *,
    horizon: int = 504,
    mode: str = "lump",
    dd_thresh: float = 15.0,
) -> dict[str, Any]:
    """在全部滚动 horizon 日起点上检验不同入场方式的 2 年收益、触发率与账户回撤分布。"""
    eq_v = np.asarray(eq_arr, dtype=float)
    ca_v = np.asarray(cash_arr, dtype=float)
    n = len(eq_v)
    if len(ca_v) != n or n <= horizon:
        raise ValueError("arrays must match and exceed horizon length")

    hwm = np.maximum.accumulate(eq_v)
    dd_v = (1.0 - eq_v / hwm) * 100.0
    n_starts = n - horizon
    end_rets = np.zeros(n_starts, dtype=float)
    mdds = np.zeros(n_starts, dtype=float)
    trig_cnt = 0

    for s in range(n_starts):
        sub_dd = dd_v[s : s + horizon]
        if mode == "lump":
            path = eq_v[s : s + horizon + 1] / eq_v[s]
            trig_cnt += 1
        elif mode == "wait_dd":
            hits = np.where(sub_dd >= float(dd_thresh))[0]
            if len(hits) == 0:
                path = ca_v[s : s + horizon + 1] / ca_v[s]
            else:
                trig_cnt += 1
                h0 = int(hits[0])
                p1 = ca_v[s : s + h0 + 1] / ca_v[s]
                p2 = float(p1[-1]) * (eq_v[s + h0 : s + horizon + 1] / eq_v[s + h0])
                path = np.concatenate((p1[:-1], p2))
        elif mode == "dca6m":
            trig_cnt += 1
            val = np.zeros(horizon + 1, dtype=float)
            for k in range(6):
                tk = min(k * 21, horizon)
                p1 = (ca_v[s : s + tk + 1] / ca_v[s]) / 6.0
                p2 = float(p1[-1]) * (eq_v[s + tk : s + horizon + 1] / eq_v[s + tk])
                val += np.concatenate((p1[:-1], p2))
            path = val
        elif mode in {"pyr_timeout", "pyr_notimeout"}:
            val = 0.50 * (eq_v[s : s + horizon + 1] / eq_v[s])
            for w_tr, th_dd, tout in ((0.25, 12.0, 63), (0.25, 20.0, 126)):
                hits = np.where(sub_dd >= th_dd)[0]
                if len(hits) > 0:
                    hk = int(hits[0])
                    if mode == "pyr_timeout":
                        hk = min(hk, tout)
                else:
                    hk = tout if mode == "pyr_timeout" else -1
                if hk < 0:
                    val += w_tr * (ca_v[s : s + horizon + 1] / ca_v[s])
                else:
                    if th_dd == 20.0 and len(hits) > 0:
                        trig_cnt += 1
                    p1 = w_tr * (ca_v[s : s + hk + 1] / ca_v[s])
                    p2 = float(p1[-1]) * (eq_v[s + hk : s + horizon + 1] / eq_v[s + hk])
                    val += np.concatenate((p1[:-1], p2))
            path = val
        else:
            raise ValueError(f"unsupported mode: {mode}")

        end_rets[s] = (float(path[-1]) - 1.0) * 100.0
        mdds[s] = float(np.max(1.0 - path / np.maximum.accumulate(path)) * 100.0)

    med_ret = float(np.median(end_rets))
    yrs = horizon / 252.0
    ann_med = ((1.0 + med_ret / 100.0) ** (1.0 / yrs) - 1.0) * 100.0 if med_ret > -99.0 else -99.0
    return {
        "mode": mode,
        "dd_thresh": dd_thresh,
        "cohorts": n_starts,
        "trigger_pct": round(100.0 * trig_cnt / n_starts, 1),
        "median_total_ret_pct": round(med_ret, 1),
        "median_cagr_pct": round(ann_med, 1),
        "p10_total_ret_pct": round(float(np.percentile(end_rets, 10)), 1),
        "median_mdd_pct": round(float(np.median(mdds)), 1),
        "p90_mdd_pct": round(float(np.percentile(mdds, 90)), 1),
        "max_mdd_pct": round(float(np.max(mdds)), 1),
    }


def simulate_state_aware_ratchet_path(
    r_strat: np.ndarray,
    r_reserve: np.ndarray,
    dd_strat_pct: np.ndarray,
    eq_expo: np.ndarray,
    *,
    s0: int = 0,
    base_hot: float = 0.50,
    th1_dd: float = 10.0,
    w1: float = 0.75,
    th2_dd: float = 18.0,
    cushion_mult: float = 1.30,
    perm_reset: bool = False,
) -> np.ndarray:
    """从建仓起点 s0 出发的严格因果状态感知单向棘轮路径（含可选高位回撤加仓与利润垫锁仓）。

    规则（第 ti 根 K 线收益严格仅读取收盘 ti-1 已观测状态）：
      - 节点 0（建仓当日 s0）：若策略正处于宏观刹车空仓期 (eq_expo<=0) 或已深撤 >=th2_dd，直接 100% 起步；
        若已回撤 >=th1_dd，以 w1 起步；否则（热点强牛区）以较保守底仓 base_hot 起步（perm_reset 固定由 base_hot 起步）。
      - 节点 1（单向加仓）：一旦局地/全局回撤达到 th1_dd，永久提仓至 w1。
      - 节点 2（满仓锁死冲刺 10x）：一旦回撤达到 th2_dd、宏观刹车清零股票（洗牌重新上车窗口）、
        或账户净值相对初始本金累盈达到 cushion_mult，即单向锁死 100% 满仓直到达成目标（perm_reset 模式下新高会抽回 base_hot）。
    """
    rs = np.asarray(r_strat, dtype=float)
    rr = np.asarray(r_reserve, dtype=float)
    dd = np.asarray(dd_strat_pct, dtype=float)
    ex = np.asarray(eq_expo, dtype=float)
    n = len(rs)
    if not (len(rr) == n and len(dd) == n and len(ex) == n):
        raise ValueError("r_strat, r_reserve, dd_strat_pct, and eq_expo must share equal length")
    if s0 < 0 or s0 >= n:
        raise ValueError(f"invalid start index s0={s0} for length n={n}")

    m_len = n - s0
    rel = np.ones(m_len, dtype=float)
    if m_len == 1:
        return rel

    if not perm_reset:
        if ex[s0] <= 1e-6 or dd[s0] >= float(th2_dd):
            w_cur = 1.0
        elif dd[s0] >= float(th1_dd):
            w_cur = float(w1)
        else:
            w_cur = float(base_hot)
    else:
        w_cur = float(base_hot)

    if (not perm_reset) and (w_cur >= 1.0 - 1e-9):
        rel[1:] = np.cumprod(1.0 + rs[s0 + 1 :])
        return rel

    vs = float(w_cur)
    vr = 1.0 - float(w_cur)
    strat_rel = 1.0
    peak_strat = 1.0

    for k in range(1, m_len):
        ti = s0 + k
        loc_dd = (1.0 - strat_rel / peak_strat) * 100.0
        glob_dd = float(dd[ti - 1])
        d_eff = glob_dd if perm_reset else max(loc_dd, glob_dd)
        tot_prev = vs + vr

        if perm_reset:
            if d_eff <= 1e-9 and w_cur > float(base_hot) + 1e-9:
                w_cur = float(base_hot)
                vs, vr = tot_prev * w_cur, tot_prev * (1.0 - w_cur)
            elif d_eff >= float(th2_dd) and w_cur < 1.0 - 1e-9:
                w_cur = 1.0
                vs, vr = tot_prev, 0.0
            elif d_eff >= float(th1_dd) and w_cur < float(w1) - 1e-9:
                w_cur = float(w1)
                vs, vr = tot_prev * w_cur, tot_prev * (1.0 - w_cur)
            elif abs(w_cur - float(base_hot)) <= 1e-9 and (k - 1) > 0 and ((k - 1) % 63 == 0):
                vs, vr = tot_prev * w_cur, tot_prev * (1.0 - w_cur)
        else:
            if (d_eff >= float(th2_dd)) or (ex[ti - 1] <= 1e-6) or (tot_prev >= float(cushion_mult)):
                rel[k:] = tot_prev * np.cumprod(1.0 + rs[ti:])
                return rel
            if (d_eff >= float(th1_dd)) and (w_cur < float(w1) - 1e-9):
                w_cur = float(w1)
                vs, vr = tot_prev * w_cur, tot_prev * (1.0 - w_cur)

        vs *= 1.0 + float(rs[ti])
        vr *= 1.0 + float(rr[ti])
        rel[k] = vs + vr
        strat_rel *= 1.0 + float(rs[ti])
        if strat_rel > peak_strat:
            peak_strat = strat_rel

    return rel


def _summarize_10x_paths(
    name: str,
    dates: pd.DatetimeIndex,
    starts: np.ndarray,
    oos_cut: int,
    r_strat: np.ndarray,
    r_reserve: np.ndarray,
    dd_u: np.ndarray,
    eq_expo: np.ndarray,
    *,
    base_hot: float,
    th1_dd: float,
    w1: float,
    th2_dd: float,
    cushion_mult: float,
    perm_reset: bool,
) -> dict[str, Any]:
    t10_all: list[float] = []
    t10_oos: list[float] = []
    pdd_all: list[float] = []
    pdd_oos: list[float] = []
    mdd10_all: list[float] = []
    mult5y_all: list[float] = []
    hit10 = 0

    for s0_raw in starts:
        s0 = int(s0_raw)
        rel = simulate_state_aware_ratchet_path(
            r_strat,
            r_reserve,
            dd_u,
            eq_expo,
            s0=s0,
            base_hot=base_hot,
            th1_dd=th1_dd,
            w1=w1,
            th2_dd=th2_dd,
            cushion_mult=cushion_mult,
            perm_reset=perm_reset,
        )
        pdd = (1.0 - float(np.min(rel))) * 100.0
        pdd_all.append(pdd)
        if s0 >= oos_cut:
            pdd_oos.append(pdd)
        if len(rel) > 252 * 5:
            mult5y_all.append(float(rel[252 * 5]))
        hits = np.where(rel >= 10.0)[0]
        if len(hits) > 0:
            hit10 += 1
            h0 = int(hits[0])
            yrs = (dates[s0 + h0] - dates[s0]).days / 365.25
            t10_all.append(yrs)
            sub = rel[: h0 + 1]
            mdd10 = float(np.max(1.0 - sub / np.maximum.accumulate(sub)) * 100.0)
            mdd10_all.append(mdd10)
            if s0 >= oos_cut:
                t10_oos.append(yrs)

    return {
        "scheme": name,
        "cohorts": int(len(starts)),
        "hit_10x_pct": round(100.0 * hit10 / len(starts), 1),
        "t10_med_yr": round(float(np.median(t10_all)), 2),
        "t10_oos_med_yr": round(float(np.median(t10_oos)), 2) if t10_oos else None,
        "t10_p25_yr": round(float(np.percentile(t10_all, 25)), 2),
        "t10_p75_yr": round(float(np.percentile(t10_all, 75)), 2),
        "t10_p90_yr": round(float(np.percentile(t10_all, 90)), 2),
        "mult_5y_med": round(float(np.median(mult5y_all)), 2),
        "principal_dd_med_pct": round(float(np.median(pdd_all)), 1),
        "principal_dd_p90_pct": round(float(np.percentile(pdd_all, 90)), 1),
        "principal_dd_max_pct": round(float(np.max(pdd_all)), 1),
        "principal_dd_oos_max_pct": round(float(np.max(pdd_oos)), 1) if pdd_oos else None,
        "path_mdd_to_10x_med_pct": round(float(np.median(mdd10_all)), 1),
    }


def evaluate_10x_onboarding_schemes(
    dates: pd.DatetimeIndex,
    eq_u: np.ndarray,
    eq_u2: np.ndarray,
    eq_l: np.ndarray,
    eq_b: np.ndarray,
    dd_u: np.ndarray,
    eq_expo: np.ndarray,
    def_expo: np.ndarray,
) -> dict[str, Any]:
    """跨 2010–2021 全部 2,960 个起点（含 2017–2021 样本外切分），审计 10 倍收益路径与本金破发对比。"""
    r_u = np.concatenate(([0.0], eq_u[1:] / eq_u[:-1] - 1.0))
    r_u2 = np.concatenate(([0.0], eq_u2[1:] / eq_u2[:-1] - 1.0))
    r_l = np.concatenate(([0.0], eq_l[1:] / eq_l[:-1] - 1.0))
    r_b = np.concatenate(([0.0], eq_b[1:] / eq_b[:-1] - 1.0))

    cut_2021 = int(dates.searchsorted(pd.Timestamp("2022-01-01")))
    oos_cut = int(dates.searchsorted(pd.Timestamp("2017-01-01")))
    all_starts = np.arange(cut_2021, dtype=int)

    scheme_specs = [
        ("B0_AllIn_5bp", "100% 直接 All-In Ultra (5bp)", r_u, r_b, 1.00, 99.0, 1.00, 99.0, 999.0, False),
        ("B0_AllIn_2bp", "100% 直接 All-In Ultra (2bp MOC)", r_u2, r_b, 1.00, 99.0, 1.00, 99.0, 999.0, False),
        ("B1_Sniper_70_30_Perm", "70/30 BIL 永久新高重置 (5bp)", r_u, r_b, 0.70, 12.0, 0.85, 22.0, 999.0, True),
        ("B2_Sniper_80_20_Perm", "80/20 BIL 永久新高重置 (5bp)", r_u, r_b, 0.80, 10.0, 0.90, 20.0, 999.0, True),
        ("R1_SmartRatchet_5bp", "状态单向棘轮 50→75→100% (5bp)", r_u, r_b, 0.50, 10.0, 0.75, 18.0, 1.30, False),
        ("R1_SmartRatchet_2bp", "状态单向棘轮 50→75→100% (2bp)", r_u2, r_b, 0.50, 10.0, 0.75, 18.0, 1.30, False),
        ("R4_SmartRatchet_NoChase", "保守棘轮 50→80→100% 不追高 (5bp)", r_u, r_b, 0.50, 12.0, 0.80, 20.0, 999.0, False),
        ("R6_DualCore_LowDD_Ratchet", "双核棘轮 50%Ultra+LowDD→100%", r_u, r_l, 0.50, 12.0, 0.80, 18.0, 1.25, False),
        ("B3_AllIn_LowDD", "100% 直接 All-In LowDD (5bp)", r_l, r_b, 1.00, 99.0, 1.00, 99.0, 999.0, False),
    ]
    all_schemes: list[dict[str, Any]] = []
    for key, label, r_s, r_r, bh, t1, w1, t2, cm, pr in scheme_specs:
        row = _summarize_10x_paths(
            label, dates, all_starts, oos_cut, r_s, r_r, dd_u, eq_expo,
            base_hot=bh, th1_dd=t1, w1=w1, th2_dd=t2, cushion_mult=cm, perm_reset=pr,
        )
        row["key"] = key
        all_schemes.append(row)

    # Regime-conditioned 10x stats
    pure_bil_starts = np.where((eq_expo[:cut_2021] <= 1e-6) & (def_expo[:cut_2021] <= 1e-6))[0]
    brake_starts = np.where(eq_expo[:cut_2021] <= 1e-6)[0]
    hot_starts = np.where((dd_u[:cut_2021] <= 3.0) & (eq_expo[:cut_2021] > 1e-6))[0]
    regime_cohorts: dict[str, Any] = {}
    for rkey, rlbl, st_arr in (
        ("today_like_100pct_bil", "今日同态 100% BIL 避险窗启动", pure_bil_starts),
        ("macro_brake_eq0", "宏观刹车股票清零期启动", brake_starts),
        ("hot_peak_dd_le_3", "牛市高位满攻期启动 (DD<=3%)", hot_starts),
    ):
        regime_cohorts[rkey] = {
            "label": rlbl,
            "n_starts": int(len(st_arr)),
            "allin": _summarize_10x_paths("100% All-In", dates, st_arr, oos_cut, r_u, r_b, dd_u, eq_expo, base_hot=1.0, th1_dd=99.0, w1=1.0, th2_dd=99.0, cushion_mult=999.0, perm_reset=False),
            "perm_70_30": _summarize_10x_paths("70/30 永久重置", dates, st_arr, oos_cut, r_u, r_b, dd_u, eq_expo, base_hot=0.70, th1_dd=12.0, w1=0.85, th2_dd=22.0, cushion_mult=999.0, perm_reset=True),
            "ratchet_r1": _summarize_10x_paths("R1 状态单向棘轮", dates, st_arr, oos_cut, r_u, r_b, dd_u, eq_expo, base_hot=0.50, th1_dd=10.0, w1=0.75, th2_dd=18.0, cushion_mult=1.30, perm_reset=False),
        }

    return {
        "train_split": "2010-04-01 ~ 2016-12-31",
        "oos_split": "2017-01-01 ~ 2021-12-31",
        "schemes": all_schemes,
        "regime_cohorts": regime_cohorts,
    }


def run_capital_audit(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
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
    soxl_s, _ = splice_inverse_or_lev_etf(soxl_raw, soxx, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    tqqq_s, _ = splice_inverse_or_lev_etf(tqqq_raw, qqq, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0088)
    tecl_s, _ = splice_inverse_or_lev_etf(tecl_raw, xlk, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    tmf_s, _ = splice_inverse_or_lev_etf(tmf_raw, tlt, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    ugl_s, _ = splice_inverse_or_lev_etf(ugl_raw, gld, irx["close"], leverage=2.0, cal=cal_20y, default_er=0.0095)

    dfs = {
        "SOXL": soxl_s.reindex(cal_20y),
        "TQQQ": tqqq_s.reindex(cal_20y),
        "TECL": tecl_s.reindex(cal_20y),
        "TMF": tmf_s.reindex(cal_20y),
        "UGL": ugl_s.reindex(cal_20y),
    }
    bil_c = bil.reindex(cal_20y)
    px_bil = precompute_sim_prices(dfs, bil_c, cal=cal_20y)

    full_idx = (
        qqq.index.intersection(soxx.index).intersection(xlk.index)
        .intersection(tlt.index).intersection(gld.index).sort_values()
    )
    qqq_f = qqq["tr_close"].reindex(full_idx)
    soxx_f = soxx["tr_close"].reindex(full_idx)
    xlk_f = xlk["tr_close"].reindex(full_idx)
    tlt_f = tlt["tr_close"].reindex(full_idx)
    gld_f = gld["tr_close"].reindex(full_idx)
    vts_f = (vix["close"] / vix3m["close"]).reindex(full_idx).ffill()
    dgs2_f = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_f = load_fred_t1(data_dir / "DGS10.csv", full_idx)
    brakes = _build_macro_brakes(full_idx, dgs2_f, dgs10_f, vts_f)
    tlt_rate_brake = ((dgs2_f - dgs2_f.shift(105)) * 100.0 > 25.0).fillna(False) | (
        (dgs10_f - dgs10_f.shift(60)) * 100.0 > 30.0
    ).fillna(False)
    rs_rat = soxx_f / qqq_f

    pre = {
        "index": cal_20y,
        "soxx_sma_na": soxx_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "qqq_sma_na": qqq_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "xlk_sma_na": xlk_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "tlt_sma_na": tlt_f.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "soxx_off": pd.Series(_sma200_hysteresis_off(soxx_f, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool),
        "qqq_off": pd.Series(_sma200_hysteresis_off(qqq_f, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool),
        "xlk_off": pd.Series(_sma200_hysteresis_off(xlk_f, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool),
        "rs_above": {"60": (rs_rat > rs_rat.rolling(60).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)},
        "tlt_rate_brake": tlt_rate_brake.reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "vols": {
            "SOXX": {"rv20": compute_vol(soxx_f, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
            "QQQ": {"rv12": compute_vol(qqq_f, "rv12").reindex(cal_20y).to_numpy(dtype=float)},
            "XLK": {"rv12": compute_vol(xlk_f, "rv12").reindex(cal_20y).to_numpy(dtype=float)},
            "TLT": {"rv20": compute_vol(tlt_f, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
            "GLD": {"rv20": compute_vol(gld_f, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
        },
        "gld_sig": {"v5": vote_target(gld_f).reindex(cal_20y).to_numpy(dtype=float)},
        "tlt_sig": {"v5": vote_target(tlt_f).reindex(cal_20y).to_numpy(dtype=float)},
        "brakes": {"vts105": (brakes["dgs105>55_or"] | (vts_f > 1.05).fillna(False)).reindex(cal_20y).fillna(False).to_numpy(dtype=bool)},
    }

    w_u = build_max_return_weights("Fam5_CoConvexityRelay", ULTRA_PARAMS, pre, shift_one=False)
    w_l = build_max_return_weights("Fam5_CoConvexityRelay", LOWDD_PARAMS, pre, shift_one=False)
    sim_u = simulate_asymmetric_band_etf(
        {c: dfs[c] for c in w_u.columns}, bil_c, w_u,
        max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil,
    )
    sim_u2 = simulate_asymmetric_band_etf(
        {c: dfs[c] for c in w_u.columns}, bil_c, w_u,
        max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=2.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil,
    )
    sim_l = simulate_asymmetric_band_etf(
        {c: dfs[c] for c in w_l.columns}, bil_c, w_l,
        max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil,
    )

    pos_out = compute_self_positioning(sim_u["equity"], eval_start="2010-04-01")
    self_pos = pos_out["summary"]
    dd_pct_s = pos_out["series"]["dd_pct"]

    start_ts = pd.Timestamp("2010-04-01")
    eq_u = sim_u["equity"].loc[start_ts:].to_numpy(dtype=float)
    eq_u2 = sim_u2["equity"].loc[start_ts:].to_numpy(dtype=float)
    eq_l = sim_l["equity"].loc[start_ts:].to_numpy(dtype=float)
    bil_tr = bil_c["tr_close"].loc[start_ts:].to_numpy(dtype=float)
    idx_10p = sim_u["equity"].loc[start_ts:].index
    dd_u = dd_pct_s.to_numpy(dtype=float)
    n = len(eq_u)
    valid_1y = n - 252

    w_10p = w_u.loc[start_ts:]
    eq_w = (w_10p["SOXL"] + w_10p["TECL"] + w_10p["TQQQ"]).to_numpy(dtype=float)
    def_w = (w_10p["UGL"] + w_10p["TMF"]).to_numpy(dtype=float)

    def _cohort_row(label: str, mask: np.ndarray, share_pct: float) -> dict[str, Any]:
        idxs = np.where(mask)[0]
        f6 = np.array([(eq_u[i + 126] / eq_u[i] - 1.0) * 100.0 for i in idxs])
        f12 = np.array([(eq_u[i + 252] / eq_u[i] - 1.0) * 100.0 for i in idxs])
        mae = np.array([(1.0 - np.min(eq_u[i : i + 253]) / eq_u[i]) * 100.0 for i in idxs])
        return {
            "cohort": label,
            "time_share_pct": round(share_pct, 1),
            "n_obs": int(len(idxs)),
            "fwd_6m_med_pct": round(float(np.median(f6)), 1),
            "fwd_1y_med_pct": round(float(np.median(f12)), 1),
            "fwd_1y_mean_pct": round(float(np.mean(f12)), 1),
            "fwd_1y_win_pct": round(float(np.mean(f12 > 0.0) * 100.0), 1),
            "mae_1y_med_pct": round(float(np.median(mae)), 1),
            "mae_1y_p90_pct": round(float(np.percentile(mae, 90)), 1),
            "mae_1y_max_pct": round(float(np.max(mae)), 1),
        }

    pure_bil_mask = (eq_w <= 1e-6) & (def_w <= 1e-6)
    exposure_cohorts = [
        _cohort_row("全样本任意日 (Baseline)", np.ones(valid_1y, dtype=bool), 100.0),
        _cohort_row("股票进攻期 (Equity > 0%)", eq_w[:valid_1y] > 1e-6, float(np.mean(eq_w > 1e-6) * 100.0)),
        _cohort_row("宏观刹车空仓期 (Equity = 0%)", eq_w[:valid_1y] <= 1e-6, float(np.mean(eq_w <= 1e-6) * 100.0)),
        _cohort_row("今日同态 100% BIL 纯现金盾", pure_bil_mask[:valid_1y], float(np.mean(pure_bil_mask) * 100.0)),
    ]

    bucket_specs = [
        ("0% ~ -3% (历史新高/极强区)", 0.0, 3.0),
        ("-3% ~ -10% (常规小幅回踩)", 3.0, 10.0),
        ("-10% ~ -18% (一档黄金买点)", 10.0, 18.0),
        ("-18% ~ -26% (二档重锤买点)", 18.0, 26.0),
        ("-26% ~ -34% (三档恐慌重挫)", 26.0, 34.0),
        ("-34% ~ -42% (极限钻石坑)", 34.0, 45.0),
    ]
    drawdown_buckets = [
        _cohort_row(lbl, (dd_u[:valid_1y] >= lo) & (dd_u[:valid_1y] < hi), float(np.mean((dd_u >= lo) & (dd_u < hi)) * 100.0))
        for lbl, lo, hi in bucket_specs
    ]

    # Rolling 2-year deployment backtests across all 504-day cohorts
    dep_specs = [
        ("100% 立即满仓开启 (Lump-Sum)", "lump", 0.0),
        ("6个月定期均摊建仓 (6M DCA)", "dca6m", 0.0),
        ("50%底仓 + 回撤12%/20%阶梯(3/6M兜底)", "pyr_timeout", 0.0),
        ("50%底仓 + 回撤12%/20%纯狙击(不兜底)", "pyr_notimeout", 0.0),
        ("100%空仓死等策略回撤 -10%", "wait_dd", 10.0),
        ("100%空仓死等策略回撤 -15%", "wait_dd", 15.0),
        ("100%空仓死等策略回撤 -20%", "wait_dd", 20.0),
        ("100%空仓死等策略回撤 -25%", "wait_dd", 25.0),
        ("100%空仓死等策略回撤 -30%", "wait_dd", 30.0),
    ]
    rolling_2y_deployment = [
        {"label": lbl, **evaluate_rolling_deployment(eq_u, bil_tr, horizon=504, mode=md, dd_thresh=pm)}
        for lbl, md, pm in dep_specs
    ]

    # Portfolio allocations for $1,000,000 across 2010-04 -> 2026-12
    r_u = np.concatenate(([0.0], eq_u[1:] / eq_u[:-1] - 1.0))
    r_l = np.concatenate(([0.0], eq_l[1:] / eq_l[:-1] - 1.0))
    r_b = np.concatenate(([0.0], bil_tr[1:] / bil_tr[:-1] - 1.0))

    def _pack_alloc(name: str, arr: np.ndarray) -> dict[str, Any]:
        s = pd.Series(arr, index=idx_10p)
        m = period_metrics(s, "2010-04-01", None)
        yr_rets: list[float] = []
        s_n = s / float(s.iloc[0])
        for yr in range(2010, 2027):
            sy = s_n[s_n.index.year == yr]
            pr = s_n[s_n.index.year < yr]
            bv = float(pr.iloc[-1]) if len(pr) else 1.0
            yr_rets.append((float(sy.iloc[-1]) / bv - 1.0) * 100.0)
        return {
            "name": name,
            "end_wealth_1m": round(1_000_000.0 * (1.0 + m["total_ret_pct"] / 100.0), 0),
            "cagr_pct": m["cagr_pct"],
            "mdd_pct": m["mdd_pct"],
            "calmar": m["calmar"],
            "sharpe": m["sharpe"],
            "worst_year_pct": round(min(yr_rets), 1),
        }

    eq_sniper = simulate_dynamic_sniper_allocation(r_u, r_b, dd_u, base_w=0.70, tier1_dd=12.0, tier1_w=0.85, tier2_dd=22.0, tier2_w=1.00, rebal_step=63)
    eq_50_bil = simulate_dynamic_sniper_allocation(r_u, r_b, dd_u, base_w=0.50, tier1_dd=999.0, tier1_w=0.50, tier2_dd=999.0, tier2_w=0.50, rebal_step=63)
    eq_70_bil = simulate_dynamic_sniper_allocation(r_u, r_b, dd_u, base_w=0.70, tier1_dd=999.0, tier1_w=0.70, tier2_dd=999.0, tier2_w=0.70, rebal_step=63)
    eq_50_low = simulate_dynamic_sniper_allocation(r_u, r_l, dd_u, base_w=0.50, tier1_dd=999.0, tier1_w=0.50, tier2_dd=999.0, tier2_w=0.50, rebal_step=63)

    portfolio_allocations_1m = [
        _pack_alloc("A. 稳健半仓型 (50% Ultra + 50% BIL)", eq_50_bil),
        _pack_alloc("B. 核心稳进型 (70% Ultra + 30% BIL 固定)", eq_70_bil),
        _pack_alloc("C. 70/30 黄金坑狙击型 (主推·12%/22%补满)", eq_sniper),
        _pack_alloc("D. 低回撤满仓型 (100% Fam5 LowDD)", eq_l / eq_l[0]),
        _pack_alloc("E. 双核均衡满仓型 (50% Ultra + 50% LowDD)", eq_50_low),
        _pack_alloc("F. 进取全火力型 (100% Fam5 Ultra)", eq_u / eq_u[0]),
    ]

    # Live 1M plans ($1M USD, $700k USD, $138k USD ~= 1M RMB)
    sigs, pxs = compute_broker_relay_signals(data_dir, mode="ultra", gold_etf="UGL", use_tmf=True)
    live_1m_plans: dict[str, Any] = {
        "signal_date": sigs["SOXX"]["signal_date"],
        "soxx": {k: sigs["SOXX"][k] for k in ("close", "sma200", "sma_off", "rv20", "rs_strong", "dbl_bear", "dgs_delta_bp", "vix_ts", "brake_active")},
        "bil_price": pxs["BIL"],
        "tiers": {},
    }
    for k_cap, cap_v in (("1M_USD", 1_000_000.0), ("700k_USD", 700_000.0), ("138k_USD_1M_RMB", 138_000.0)):
        pl = build_broker_relay_plan(capital=cap_v, signals=sigs, prices=pxs, gold_etf="UGL", use_tmf=True, relay_mode="ultra")
        live_1m_plans["tiers"][k_cap] = {
            "capital_usd": cap_v,
            "cash_bil_shares": pl["cash_leg"]["target_shares"],
            "cash_bil_usd": pl["cash_leg"]["post_usd"],
            "residual_cash": pl["residual_cash_usd"],
        }

    ten_x_audit = evaluate_10x_onboarding_schemes(
        idx_10p, eq_u, eq_u2, eq_l, bil_tr, dd_u, eq_w, def_w
    )

    summary = {
        "runtime_seconds": round(time.time() - t0, 2),
        "self_positioning": self_pos,
        "exposure_and_launch_cohorts": exposure_cohorts,
        "drawdown_buckets": drawdown_buckets,
        "rolling_2y_deployment": rolling_2y_deployment,
        "portfolio_allocations_1m": portfolio_allocations_1m,
        "ten_x_audit": ten_x_audit,
        "live_1m_plans": live_1m_plans,
    }
    if save_json:
        (data_dir / "capital_entry_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
        )
    return summary


def print_capital_report(summary: dict[str, Any]) -> None:
    sp = summary["self_positioning"]
    print(f"Runtime: {summary['runtime_seconds']}s | As-Of: {sp['as_of']} (ATH {sp['ath_date']}, Current DD -{sp['current_dd_pct']}%)")
    print(f"Above SMA50/100/200: {sp['above_sma50_pct']}% / {sp['above_sma100_pct']}% / {sp['above_sma200_pct']}% | Cur dist SMA200: {sp['current_dist_sma200_pct']:+.2f}% (P{sp['current_dist_sma200_percentile']})")
    print("\n=== EXPOSURE & LAUNCH TIMING COHORTS ===")
    for row in summary["exposure_and_launch_cohorts"]:
        print(f"  {row['cohort']:30s} ({row['time_share_pct']:5.1f}%): 1Y Med={row['fwd_1y_med_pct']:+6.1f}% (Win {row['fwd_1y_win_pct']:5.1f}%) | MAE Med=-{row['mae_1y_med_pct']:4.1f}%")
    print("\n=== DRAWDOWN ENTRY BUCKETS ===")
    for row in summary["drawdown_buckets"]:
        print(f"  {row['cohort']:28s} ({row['time_share_pct']:4.1f}%): 1Y Med={row['fwd_1y_med_pct']:+6.1f}% (Win {row['fwd_1y_win_pct']:5.1f}%) | MAE Med=-{row['mae_1y_med_pct']:4.1f}%")
    print("\n=== ROLLING 2Y DEPLOYMENT ===")
    for row in summary["rolling_2y_deployment"]:
        print(f"  {row['label']:42s}: Trig={row['trigger_pct']:5.1f}% | 2Y Med={row['median_total_ret_pct']:+6.1f}% (P10 {row['p10_total_ret_pct']:+5.1f}%) | MDD Med=-{row['median_mdd_pct']:4.1f}%")
    print("\n=== $1,000,000 ALLOCATION MODELS ===")
    for row in summary["portfolio_allocations_1m"]:
        print(f"  {row['name']:44s}: CAGR={row['cagr_pct']:5.2f}% | MDD={row['mdd_pct']:5.2f}% | Calmar={row['calmar']:4.2f} | Sharpe={row['sharpe']:4.2f} | WorstYr={row['worst_year_pct']:+5.1f}%")
    if "ten_x_audit" in summary:
        print("\n=== 10X ONBOARDING AUDIT (2,960 Cohorts) ===")
        for row in summary["ten_x_audit"]["schemes"]:
            print(
                f"  {row['scheme']:34s}: 10x={row['hit_10x_pct']:5.1f}% | Med={row['t10_med_yr']:4.2f}y (OOS={row['t10_oos_med_yr']:4.2f}y, P90={row['t10_p90_yr']:4.2f}y) | "
                f"5Y={row['mult_5y_med']:4.2f}x | PDD P90=-{row['principal_dd_p90_pct']:4.1f}% / Max=-{row['principal_dd_max_pct']:4.1f}%"
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Fam5 $1M self-positioning, launch timing, and sniper allocation study.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = p.parse_args()
    summary = run_capital_audit(Path(args.data_dir), save_json=True)
    print_capital_report(summary)


if __name__ == "__main__":
    main()
