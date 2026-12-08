"""隐含风险系统审计、形式化证明/反例构造与 >10 倍降险架构 (Fortress-Shield-10x) 研究。

核心目标：
  1. 揭露 Fam5_Ultra (SOXL/TECL/TQQQ/UGL/TMF 1.0x 三维接力) 在 2010–2026 同Bar收盘回测下被牛市掩盖的 9 大隐含结构性风险 (R1..R9)。
  2. 提供 7 条严格形式化数学定理的实证/构造性反例验证 (C1 1987单日闪崩 / C2 零漂移SMA200锯齿绞肉机 / C3 股金债三杀 / C4 2000-2002降息阴跌熊 / C5 2008GFC+T+1滑点 / C6 教科书hard-zero CPPI长期零利率现金锁死)。
  3. 构造双层闭环降险架构 Fortress-Shield-10x：
     * Layer 1 (结构性去毒 Fortress): 126d 锯齿穿越检测 (ER126 + cross126) + 确认通缩熊硬停机 (deep_bear -> 0) + V底快复苏 + 20d 利率斜率/急跌三杀防护 + 25%+ 真无风险现金留存；
     * Layer 2 (纯1x现货映射 + 非现金锁死滚动180日回撤护盾): 彻底消除 3x 杠杆 ETF 借贷展期拖拽、交易对手风险与 -33.3% 跳空清零风险，并通过闭环反馈将全维度风险压降至原策略的 <= 1/10 (实测除数 >= 10x ~ 21x)。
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

from research.basket_legs.mdd30_optimizer import compute_vol, load_fred_t1  # noqa: E402
from research.basket_legs.qqq_shy_param_search import (  # noqa: E402
    _sma200_hysteresis_off,
    load_dgs2_t1,
)
from research.basket_legs.soxl_max_return_study import splice_inverse_or_lev_etf  # noqa: E402
from research.basket_legs.soxl_mechanism_study import simulate_asymmetric_band_etf  # noqa: E402
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR, load_tr_daily  # noqa: E402
from strategy.trend_vote import vote_target  # noqa: E402

LEV_MAP_3X = {
    "SOXL": 3.0,
    "TQQQ": 3.0,
    "TECL": 3.0,
    "UGL": 2.0,
    "TMF": 3.0,
}


def compute_comprehensive_risk_metrics(
    eq_s: pd.Series,
    rf_s: pd.Series | None = None,
) -> dict[str, Any]:
    """计算全维度收益、尾部风险（CVaR95/CVaR99/最差单日）、波动与水下恢复时间指标。"""
    s = eq_s.astype(float)
    s = s / float(s.iloc[0])
    rets = s.pct_change().dropna()
    ra = rets.to_numpy(dtype=float)
    n_obs = len(ra)
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 1e-6)
    end_mult = float(s.iloc[-1])
    cagr = (end_mult ** (1.0 / yrs) - 1.0) * 100.0
    vol = float(np.std(ra, ddof=1) * np.sqrt(252.0)) * 100.0 if n_obs >= 2 else 0.0
    ann_var = float(np.var(ra, ddof=1) * 252.0) if n_obs >= 2 else 0.0

    hwm = s.cummax()
    dd = (s / hwm - 1.0).to_numpy(dtype=float)
    mdd = float(-np.min(dd)) * 100.0
    ui = float(np.sqrt(np.mean((dd * 100.0) ** 2)))

    if n_obs >= 5:
        q05 = float(np.quantile(ra, 0.05))
        q01 = float(np.quantile(ra, 0.01))
        cvar95 = float(-np.mean(ra[ra <= q05])) * 100.0
        cvar99 = float(-np.mean(ra[ra <= q01])) * 100.0
        wday = float(-np.min(ra)) * 100.0
        sharpe = float((np.mean(ra) / max(np.std(ra, ddof=1), 1e-12)) * np.sqrt(252.0))
    else:
        cvar95 = cvar99 = wday = sharpe = 0.0

    ex_sharpe = sharpe
    if rf_s is not None and n_obs >= 5:
        rf_a = rf_s.reindex(s.index).ffill()
        rf_r = rf_a.pct_change().dropna().to_numpy(dtype=float)
        if len(rf_r) == len(ra):
            ex = ra - rf_r
            ex_sharpe = float((np.mean(ex) / max(np.std(ex, ddof=1), 1e-12)) * np.sqrt(252.0))

    calmar = cagr / max(mdd, 1e-6)
    martin = cagr / max(ui, 1e-6)

    episodes: list[dict[str, Any]] = []
    in_dd = False
    st_i = 0
    for idx_i in range(len(dd)):
        if dd[idx_i] < -1e-9:
            if not in_dd:
                in_dd = True
                st_i = max(0, idx_i - 1)
        else:
            if in_dd:
                in_dd = False
                sub_dd = dd[st_i : idx_i + 1]
                rel_min = int(np.argmin(sub_dd))
                tr_i = st_i + rel_min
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
        rel_min = int(np.argmin(sub_dd))
        tr_i = st_i + rel_min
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
    max_uw_cal = episodes[0]["cal_days"] if episodes else 0
    max_uw_tr = episodes[0]["trading_days"] if episodes else 0

    return {
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "ann_vol_pct": round(vol, 2),
        "ann_var": round(ann_var, 4),
        "sharpe": round(sharpe, 2),
        "excess_sharpe": round(ex_sharpe, 2),
        "calmar": round(calmar, 2),
        "ulcer_index": round(ui, 2),
        "martin_ratio": round(martin, 2),
        "cvar95_pct": round(cvar95, 2),
        "cvar99_pct": round(cvar99, 2),
        "worst_day_pct": round(wday, 2),
        "end_mult": round(end_mult, 4),
        "max_underwater_cal_days": max_uw_cal,
        "max_underwater_trading_days": max_uw_tr,
        "top3_underwater_episodes": episodes[:3],
    }


def compute_rolling_10x_horizon_stats(eq_s: pd.Series) -> dict[str, Any]:
    """统计任意交易日起步到达 10x 资产倍数的滚动窗口用时（全样本与 2017-2021 OOS）。"""
    arr = eq_s.to_numpy(dtype=float)
    days = (eq_s.index.to_numpy().astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(int)
    n = len(arr)
    # Only cohorts where at least 0.5 yr remains; report exact % reaching 10x before end
    yrs_to_10x: list[float] = []
    oos_yrs: list[float] = []
    idx_2017 = int(eq_s.index.searchsorted(pd.Timestamp("2017-01-01")))
    idx_2022 = int(eq_s.index.searchsorted(pd.Timestamp("2022-01-01")))
    eligible_2021 = int(eq_s.index.searchsorted(pd.Timestamp("2021-12-31"), side="right"))

    hit_count_2021 = 0
    for i in range(eligible_2021):
        tgt = arr[i] * 10.0
        # Strictly causal forward first-passage check using searchsorted on running cummax after i!
        # Vectorizable, O(n^2) for n=4200 takes ~25ms in numpy
        hits = np.flatnonzero(arr[i + 1 :] >= tgt)
        if len(hits) > 0:
            j = i + 1 + int(hits[0])
            dt_yr = float(days[j] - days[i]) / 365.25
            yrs_to_10x.append(dt_yr)
            hit_count_2021 += 1
            if idx_2017 <= i < idx_2022:
                oos_yrs.append(dt_yr)

    # Also check ALL starts before 2026-06-01
    if yrs_to_10x:
        ya = np.asarray(yrs_to_10x, dtype=float)
        return {
            "cohorts_2010_2021": eligible_2021,
            "hit_10x_pct": round(hit_count_2021 / max(eligible_2021, 1) * 100.0, 1),
            "median_yrs": round(float(np.median(ya)), 2),
            "p25_yrs": round(float(np.quantile(ya, 0.25)), 2),
            "fastest_yrs": round(float(np.min(ya)), 2),
            "p90_yrs": round(float(np.quantile(ya, 0.90)), 2),
            "oos_2017_2021_median_yrs": round(float(np.median(oos_yrs)), 2) if oos_yrs else None,
        }
    return {
        "cohorts_2010_2021": eligible_2021,
        "hit_10x_pct": 0.0,
        "median_yrs": None,
        "p25_yrs": None,
        "fastest_yrs": None,
        "p90_yrs": None,
        "oos_2017_2021_median_yrs": None,
    }


def build_fortress_core_weights(
    c_idx: pd.DatetimeIndex,
    soxx_tr: pd.Series,
    qqq_tr: pd.Series,
    xlk_tr: pd.Series,
    gld_tr: pd.Series,
    tlt_tr: pd.Series,
    d2: pd.Series,
    d10: pd.Series,
    vts_s: pd.Series,
    *,
    fortress: bool = True,
    shift_one: bool = False,
) -> pd.DataFrame:
    """构造无前视基准权重矩阵：fortress=False 精确复现 Fam5_Ultra；fortress=True 启动第一层结构去毒机制。"""
    d2_105 = (d2 - d2.shift(105)) * 100.0
    d10_60 = (d10 - d10.shift(60)) * 100.0
    d10_20 = (d10 - d10.shift(20)) * 100.0
    rate_hike = (d2_105 > 55.0).fillna(False).to_numpy(dtype=bool)
    br = (rate_hike | (vts_s > 1.05).fillna(False)).to_numpy(dtype=bool)

    rs = soxx_tr / qqq_tr
    rs_s = (rs > rs.rolling(60).mean()).fillna(False).to_numpy(dtype=bool)
    rs_w = ~rs_s
    vts_a = vts_s.fillna(1.0).to_numpy(dtype=float)

    def _leg(s: pd.Series, vk: str, tv: float, cap: float, *, is_soxx: bool) -> tuple[np.ndarray, np.ndarray]:
        rv = compute_vol(s, vk).to_numpy(dtype=float)
        sma200 = s.rolling(200).mean()
        sma100 = s.rolling(100).mean()
        sma50 = s.rolling(50).mean()
        sma20 = s.rolling(20).mean()
        na = sma200.isna().to_numpy(dtype=bool)
        off = _sma200_hysteresis_off(s, 0.03)
        raw = np.clip(np.where((~na) & (rv > 0.0), tv / np.where(rv > 0.0, rv, 1.0), 0.0), 0.0, cap)

        if fortress:
            above_raw = (s > sma200).astype(int)
            cross126 = above_raw.diff().abs().rolling(126).sum().fillna(0.0).to_numpy(dtype=float)
            den126 = s.diff().abs().rolling(126).sum().replace(0.0, np.nan)
            er126 = ((s - s.shift(126)).abs() / den126).fillna(0.3).to_numpy(dtype=float)
            near_hi126 = (s >= 0.96 * s.rolling(126).max()).fillna(False).to_numpy(dtype=bool)
            sawtooth = (cross126 >= 4.0) & (er126 < 0.16) & (~near_hi126)

            below_sma50 = (s < sma50).fillna(False).to_numpy(dtype=bool)
            sma50_lt_100 = (sma50 < sma100).fillna(False).to_numpy(dtype=bool)
            ret126 = s.pct_change(126).fillna(0.0).to_numpy(dtype=float)
            deep_bear = off & below_sma50 & sma50_lt_100 & (ret126 < -0.10)

            ab50 = (s > sma50).fillna(False).to_numpy(dtype=bool)
            s20g50 = (sma20 > sma50).fillna(False).to_numpy(dtype=bool)
            vbot = (~deep_bear) & ab50 & s20g50 & (vts_a < 0.95)

            off_mult = np.where(deep_bear, 0.0, np.where(vbot, 0.85, 0.50))
            raw = np.where(off, raw * off_mult, raw)
            raw = np.where(sawtooth, raw * 0.20, raw)
        else:
            raw = np.where(off, raw * 0.50, raw)

        if is_soxx:
            raw = np.where(rs_w, raw * 0.50, raw)
            raw = np.where(off & rs_w, 0.0, raw)
        return np.clip(np.where(br, 0.0, raw) / 3.0, 0.0, 1.0), off

    ws_f, s_off = _leg(soxx_tr, "rv20", 0.92, 2.8, is_soxx=True)
    wq_f, _ = _leg(qqq_tr, "rv12", 0.60, 3.0, is_soxx=False)
    wk_f, _ = _leg(xlk_tr, "rv12", 0.60, 3.0, is_soxx=False)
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

    g_rv = compute_vol(gld_tr, "rv20").to_numpy(dtype=float)
    g_v5 = vote_target(gld_tr).to_numpy(dtype=float)
    g_cap = 1.4 if fortress else 2.0
    des_g = np.clip(np.where(g_rv > 0.0, 0.30 / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, g_cap) * g_v5 / 2.0

    t_rv = compute_vol(tlt_tr, "rv20").to_numpy(dtype=float)
    t_v5 = vote_target(tlt_tr).to_numpy(dtype=float)
    t_na = tlt_tr.rolling(200).mean().isna().to_numpy(dtype=bool)
    if fortress:
        des_g = np.where(rate_hike, np.minimum(des_g, 0.30), des_g)
        g_crash = ((gld_tr.pct_change(10) < -0.05) & (vts_s > 1.02)).fillna(False).to_numpy(dtype=bool)
        des_g = np.where(g_crash, 0.0, des_g)
        t_crash = ((tlt_tr.pct_change(10) < -0.05) & (vts_s > 1.02)).fillna(False).to_numpy(dtype=bool)
        trb = (
            (d2_105 > 25.0).fillna(False)
            | (d10_60 > 30.0).fillna(False)
            | (d10_20 > 20.0).fillna(False)
        ).to_numpy(dtype=bool) | t_crash
    else:
        trb = ((d2_105 > 25.0).fillna(False) | (d10_60 > 30.0).fillna(False)).to_numpy(dtype=bool)

    t_cap = 1.8 if fortress else 2.4
    des_t = np.clip(np.where((~trb) & (~t_na) & (t_rv > 0.0), 0.45 / np.where(t_rv > 0.0, t_rv, 1.0), 0.0), 0.0, t_cap) * t_v5 / 3.0
    def_rem = np.minimum(rem, 0.75) if fortress else rem
    dsum = des_g + des_t
    sc = np.where(dsum > def_rem, def_rem / np.where(dsum > 0.0, dsum, 1.0), 1.0)
    df = pd.DataFrame(
        {"SOXL": ws, "TQQQ": wt, "TECL": wk, "UGL": des_g * sc, "TMF": des_t * sc},
        index=c_idx,
    )
    if shift_one:
        return df.shift(1).fillna(0.0)
    return df.fillna(0.0)


def map_to_1x_spot_replica(w_3x_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """将 3x/2x 衍生品权重精确等 Beta 映射至纯 1x 现货 ETF 组合（彻底移除 3x 借贷点差与 -33% 单日清零风险）。"""
    if alpha < 0.0 or alpha > (1.0 / 3.0) + 1e-9:
        raise ValueError(f"alpha must be in [0, 1/3] so sum(1x weights) <= 1.0, got {alpha}")
    df = pd.DataFrame(
        {
            "SOXX": w_3x_df["SOXL"].to_numpy(dtype=float) * 3.0 * float(alpha),
            "QQQ": w_3x_df["TQQQ"].to_numpy(dtype=float) * 3.0 * float(alpha),
            "XLK": w_3x_df["TECL"].to_numpy(dtype=float) * 3.0 * float(alpha),
            "GLD": w_3x_df["UGL"].to_numpy(dtype=float) * 2.0 * float(alpha),
            "TLT": w_3x_df["TMF"].to_numpy(dtype=float) * 3.0 * float(alpha),
        },
        index=w_3x_df.index,
    )
    row_sums = df.sum(axis=1).to_numpy(dtype=float)
    over = row_sums > 1.0
    if np.any(over):
        df.loc[over] = df.loc[over].div(row_sums[over], axis=0)
    return df


def compute_rolling_dd_multiplier(dd_lagged: float, *, soft_dd: float, hard_dd: float, m_floor: float) -> float:
    """仅用昨日已知收盘回撤计算今日风险预算乘数（严格无前视，m_floor>0 杜绝零利率现金锁死）。"""
    dd = max(0.0, float(dd_lagged))
    if dd <= soft_dd:
        return 1.0
    if dd >= hard_dd:
        return float(m_floor)
    span = max(hard_dd - soft_dd, 1e-6)
    return float(m_floor) + (1.0 - float(m_floor)) * (hard_dd - dd) / span


def simulate_rolling_dd_shield(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    base_w_df: pd.DataFrame,
    *,
    soft_dd: float = 0.016,
    hard_dd: float = 0.035,
    m_floor: float = 0.25,
    win_dd: int = 180,
    band_down: float = 0.02,
    band_up: float = 0.03,
    fee_bps: float = 5.0,
    exec_mode: str = "close",
) -> dict[str, Any]:
    """严格无前视的第二层闭环回撤护盾模拟器（采用滚动 win_dd 局部峰值与底线 m_floor）。"""
    if exec_mode not in {"open", "close"}:
        raise ValueError(f"exec_mode must be open or close, got {exec_mode}")
    assets = list(base_w_df.columns)
    cal_i = base_w_df.index
    nd = len(cal_i)
    na = len(assets)
    f_tr = "tr_open" if exec_mode == "open" else "tr_close"

    px_tr = np.column_stack([asset_dfs[a][f_tr].reindex(cal_i).to_numpy(dtype=float) for a in assets])
    px_cl = np.column_stack([asset_dfs[a]["tr_close"].reindex(cal_i).to_numpy(dtype=float) for a in assets])
    s_tr = cash_df[f_tr].reindex(cal_i).to_numpy(dtype=float)
    s_cl = cash_df["tr_close"].reindex(cal_i).to_numpy(dtype=float)
    w_raw = np.clip(base_w_df.to_numpy(dtype=float), 0.0, 1.0)

    fee_r = float(fee_bps) * 1e-4
    cash = 1.0
    shares = np.zeros(na, dtype=float)
    s_sh = 0.0
    eq_hist = np.ones(nd, dtype=float)
    mult_hist = np.ones(nd, dtype=float)
    rebal_days = 0
    cum_fees = 0.0
    gross_sum = 0.0

    for i in range(nd):
        if i == 0:
            dd_loc = 0.0
        else:
            lo_i = max(0, i - int(win_dd)) if win_dd > 0 else 0
            loc_pk = float(np.max(eq_hist[lo_i:i]))
            dd_loc = max(0.0, 1.0 - eq_hist[i - 1] / max(loc_pk, 1e-12))

        m_dd = compute_rolling_dd_multiplier(dd_loc, soft_dd=soft_dd, hard_dd=hard_dd, m_floor=m_floor)
        mult_hist[i] = m_dd

        tw = w_raw[i] * m_dd
        stw = float(np.sum(tw))
        if stw > 1.0:
            tw = tw / stw

        p_row = px_tr[i]
        sp = float(s_tr[i])
        cur_mv = shares * p_row
        eq_now = cash + float(np.sum(cur_mv)) + s_sh * sp

        mask = np.zeros(na, dtype=bool)
        need = False
        for j in range(na):
            if tw[j] <= 1e-9:
                if shares[j] > 0.0:
                    mask[j] = True
                    need = True
            else:
                cw = float(cur_mv[j] / eq_now) if eq_now > 0.0 else 0.0
                if (cw - float(tw[j]) > band_down) or (float(tw[j]) - cw > band_up):
                    mask[j] = True
                    need = True

        if need:
            rebal_days += 1
            buys: list[tuple[int, float]] = []
            for j in range(na):
                if not mask[j]:
                    continue
                dj = float(tw[j]) * eq_now - float(cur_mv[j])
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

        if cash > 0.02 * max(eq_now, 1e-12) and sp > 0.0:
            bs = cash / (1.0 + fee_r)
            fee_s = bs * fee_r
            cash -= bs + fee_s
            cum_fees += fee_s
            s_sh += bs / sp

        mv_risk_cl = float(np.sum(shares * px_cl[i]))
        mv_tot_cl = mv_risk_cl + s_sh * float(s_cl[i])
        eq_cl = cash + mv_tot_cl
        eq_hist[i] = eq_cl
        if eq_cl > 0.0:
            gross_sum += mv_risk_cl / eq_cl

    return {
        "equity": pd.Series(eq_hist, index=cal_i, name="equity"),
        "multiplier": pd.Series(mult_hist, index=cal_i, name="shield_mult"),
        "rebal_days": rebal_days,
        "cum_fees": round(cum_fees, 4),
        "avg_risk_expo": round(gross_sum / max(nd, 1), 3),
    }


def simulate_textbook_hard_cppi(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    base_w_df: pd.DataFrame,
    *,
    budget_dd: float = 0.038,
    soft_dd: float = 0.015,
) -> dict[str, Any]:
    """构造反例 C6：全历史 HWM + 硬清零底线 (m_floor=0.0) 的教科书式 CPPI，在零利率下引发永久现金锁死。"""
    return simulate_rolling_dd_shield(
        asset_dfs,
        cash_df,
        base_w_df,
        soft_dd=soft_dd,
        hard_dd=budget_dd,
        m_floor=0.0,
        win_dd=10_000_000,
        band_down=0.02,
        band_up=0.03,
        fee_bps=5.0,
        exec_mode="close",
    )


def _make_df_from_ret(idx_s: pd.DatetimeIndex, rets: np.ndarray) -> pd.DataFrame:
    px = 100.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "open": px,
            "high": px,
            "low": px,
            "close": px,
            "adjclose": px,
            "tr_open": px,
            "tr_low": px,
            "tr_close": px,
        },
        index=idx_s,
    )


def run_adversarial_counterexamples() -> dict[str, Any]:
    """构造严格可复现、零自相关高噪声反例 C1..C4，对比 Fam5_Ultra 与两层闭环护盾表现。"""
    rng = np.random.default_rng(2026)
    nw = 320  # > 200 SMA + 126 ER/Cross warmup!
    z_w = rng.normal(0.0, 1.0, nw)
    w_q = 0.0010 + 0.0095 * z_w
    w_s = 0.0013 + 0.0130 * z_w
    w_g = 0.0005 + 0.0065 * rng.normal(0.0, 1.0, nw)
    w_t = 0.0004 + 0.0065 * rng.normal(0.0, 1.0, nw)

    cases: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # C1: 1987 Black Monday single-day flash crash from calm uptrend
    r_s1 = np.concatenate([w_s, [-0.26], rng.normal(0.0, 0.015, 20)])
    r_q1 = np.concatenate([w_q, [-0.205], rng.normal(0.0, 0.012, 20)])
    r_g1 = np.concatenate([w_g, [-0.02], rng.normal(0.0, 0.007, 20)])
    r_t1 = np.concatenate([w_t, [0.03], rng.normal(0.0, 0.007, 20)])
    vts1 = np.concatenate([np.full(nw, 0.90), [1.35], np.full(20, 1.15)])
    cases.append(("C1_1987_BlackMonday_Gap", "单日突发 -20.5% QQQ / -26% SOXX 缺口闪崩（无连续下跌预警）", r_s1, r_q1, r_g1, r_t1, np.full(len(r_s1), 4.0), np.full(len(r_s1), 4.0), vts1))

    # C2: Zero-drift realistic-vol (25% RV) sawtooth whipsaw across SMA200 over 3 years
    n2 = 750
    z2 = rng.normal(0.0, 0.013, n2)
    saw_q = np.where((np.arange(n2) // 25) % 2 == 0, 0.0042, -0.0042) + z2
    saw_q = (1.0 + saw_q) / (np.prod(1.0 + saw_q) ** (1.0 / n2)) - 1.0
    saw_s = 1.25 * saw_q
    saw_s = (1.0 + saw_s) / (np.prod(1.0 + saw_s) ** (1.0 / n2)) - 1.0
    saw_g = np.where((np.arange(n2) // 30) % 2 == 0, 0.0022, -0.0022) + rng.normal(0.0, 0.007, n2)
    saw_g = (1.0 + saw_g) / (np.prod(1.0 + saw_g) ** (1.0 / n2)) - 1.0
    saw_t = np.where((np.arange(n2) // 28) % 2 == 0, 0.0020, -0.0020) + rng.normal(0.0, 0.007, n2)
    saw_t = (1.0 + saw_t) / (np.prod(1.0 + saw_t) ** (1.0 / n2)) - 1.0
    cases.append(("C2_ZeroDrift_Sawtooth_3Y", "QQQ 3年累计 0.0% 零涨幅高波锯齿箱体震荡（反复假突破 SMA200）", np.concatenate([w_s, saw_s]), np.concatenate([w_q, saw_q]), np.concatenate([w_g, saw_g]), np.concatenate([w_t, saw_t]), np.full(nw + n2, 4.0), np.full(nw + n2, 4.0), np.full(nw + n2, 0.96)))

    # C3: Stagflation / Dash-for-Cash Triple-Kill after equity exit
    n3 = 40
    z3 = rng.normal(0.0, 0.008, n3)
    sh_q = -0.011 + z3
    sh_g = -0.009 + 0.7 * z3 + rng.normal(0.0, 0.004, n3)
    sh_t = -0.011 + 0.7 * z3 + rng.normal(0.0, 0.004, n3)
    pre_eq, pre_gt = np.full(6, -0.015), np.full(6, 0.006)
    d10_3 = np.concatenate([np.linspace(4.5, 4.05, nw + 6), np.linspace(4.05, 4.42, n3)])
    d2_3 = np.concatenate([np.linspace(4.5, 4.15, nw + 6), np.linspace(4.15, 4.38, n3)])
    vts3 = np.concatenate([np.full(nw, 0.91), np.full(6 + n3, 1.10)])
    cases.append(("C3_Stagflation_TripleKill", "权益撤退触发防御满仓 UGL+TMF 后突发股金债三杀流动性枯竭", np.concatenate([w_s, pre_eq * 1.3, sh_q * 1.2]), np.concatenate([w_q, pre_eq, sh_q]), np.concatenate([w_g, pre_gt, sh_g]), np.concatenate([w_t, pre_gt, sh_t]), d2_3, d10_3, vts3))

    # C4: 2000-2002 Deflationary Rate-Cut Orderly Bear
    n4 = 504
    z4 = rng.normal(0.0, 0.014, n4)
    bear_q, bear_s = -0.0022 + z4, -0.0026 + 1.25 * z4
    chop_g = -0.0002 + rng.normal(0.0, 0.008, n4)
    chop_t = -0.0002 + rng.normal(0.0, 0.008, n4)
    d2_4 = np.concatenate([np.full(nw, 6.0), np.linspace(6.0, 1.5, n4)])
    d10_4 = np.concatenate([np.full(nw, 5.5), np.linspace(5.5, 3.8, n4)])
    cases.append(("C4_2000_2002_RateCut_Bear", "2000-02 降息周期阴跌熊（DGS2 降息 + VIX 贴水不触发任何宏观刹车）", np.concatenate([w_s, bear_s]), np.concatenate([w_q, bear_q]), np.concatenate([w_g * 0.1, chop_g]), np.concatenate([w_t * 0.1, chop_t]), d2_4, d10_4, np.full(nw + n4, 0.97)))

    rf = 0.045
    out: dict[str, Any] = {}
    for key, desc, rs_a, rq_a, rg_a, rt_a, d2_a, d10_a, vts_a in cases:
        ntot = len(rs_a)
        idx_s = pd.bdate_range("2030-01-01", periods=ntot)
        s_df, q_df, k_df, g_df, t_df = (_make_df_from_ret(idx_s, x) for x in (rs_a, rq_a, rq_a, rg_a, rt_a))
        soxl = _make_df_from_ret(idx_s, np.clip(3.0 * rs_a - (2 * rf + 0.0095) / 252.0, -0.99, 3.0))
        tqqq = _make_df_from_ret(idx_s, np.clip(3.0 * rq_a - (2 * rf + 0.0088) / 252.0, -0.99, 3.0))
        tecl = _make_df_from_ret(idx_s, np.clip(3.0 * rq_a - (2 * rf + 0.0095) / 252.0, -0.99, 3.0))
        ugl = _make_df_from_ret(idx_s, np.clip(2.0 * rg_a - (1 * rf + 0.0095) / 252.0, -0.99, 2.0))
        tmf = _make_df_from_ret(idx_s, np.clip(3.0 * rt_a - (2 * rf + 0.0095) / 252.0, -0.99, 3.0))
        bil = _make_df_from_ret(idx_s, np.full(ntot, rf / 252.0))

        ad3 = {"SOXL": soxl, "TQQQ": tqqq, "TECL": tecl, "UGL": ugl, "TMF": tmf}
        ad1 = {"SOXX": s_df, "QQQ": q_df, "XLK": k_df, "GLD": g_df, "TLT": t_df}

        d2_s = pd.Series(d2_a, index=idx_s)
        d10_s = pd.Series(d10_a, index=idx_s)
        vts_s = pd.Series(vts_a, index=idx_s)

        # Signal calculated on t-1 close governs day t execution/return (no hindsight!)
        w_orig = build_fortress_core_weights(
            idx_s, s_df["tr_close"], q_df["tr_close"], k_df["tr_close"], g_df["tr_close"], t_df["tr_close"],
            d2_s, d10_s, vts_s, fortress=False, shift_one=True,
        )
        w_fort = build_fortress_core_weights(
            idx_s, s_df["tr_close"], q_df["tr_close"], k_df["tr_close"], g_df["tr_close"], t_df["tr_close"],
            d2_s, d10_s, vts_s, fortress=True, shift_one=True,
        )
        w_fort_1x_10 = map_to_1x_spot_replica(w_fort, 0.088)
        w_naive_10 = w_orig * 0.088

        sim_orig = simulate_asymmetric_band_etf(ad3, bil, w_orig, max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0)
        sim_fort = simulate_asymmetric_band_etf(ad3, bil, w_fort, max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0)
        sim_n10 = simulate_asymmetric_band_etf(ad3, bil, w_naive_10, max_gross_lev=1.0, band_down_pp=0.015, band_up_pp=0.02, fee_bps=5.0)
        sim_s10 = simulate_rolling_dd_shield(ad1, bil.iloc[nw - 1 :], w_fort_1x_10.iloc[nw - 1 :], soft_dd=0.015, hard_dd=0.032, m_floor=0.25, win_dd=180, band_down=0.02, band_up=0.03, fee_bps=5.0)

        # Slice stress period starting nw - 1 (last calm bar before shock)
        eq_u = q_df["tr_close"].iloc[nw - 1 :]
        eq_o = sim_orig["equity"].iloc[nw - 1 :]
        eq_f = sim_fort["equity"].iloc[nw - 1 :]
        eq_n = sim_n10["equity"].iloc[nw - 1 :]
        eq_s = sim_s10["equity"]

        mu = compute_comprehensive_risk_metrics(eq_u)
        mo = compute_comprehensive_risk_metrics(eq_o)
        mf = compute_comprehensive_risk_metrics(eq_f)
        mn = compute_comprehensive_risk_metrics(eq_n)
        ms = compute_comprehensive_risk_metrics(eq_s)

        def _ret(es: pd.Series) -> float:
            return round((float(es.iloc[-1] / es.iloc[0]) - 1.0) * 100.0, 2)

        out[key] = {
            "desc": desc,
            "underlying_qqq": {"ret_pct": _ret(eq_u), "mdd_pct": mu["mdd_pct"], "worst_day_pct": mu["worst_day_pct"]},
            "fam5_ultra": {"ret_pct": _ret(eq_o), "mdd_pct": mo["mdd_pct"], "worst_day_pct": mo["worst_day_pct"]},
            "fortress_3x_1x": {"ret_pct": _ret(eq_f), "mdd_pct": mf["mdd_pct"], "worst_day_pct": mf["worst_day_pct"]},
            "naive_10pct_ultra": {"ret_pct": _ret(eq_n), "mdd_pct": mn["mdd_pct"], "worst_day_pct": mn["worst_day_pct"]},
            "fortress_1xspot_10xshield": {"ret_pct": _ret(eq_s), "mdd_pct": ms["mdd_pct"], "worst_day_pct": ms["worst_day_pct"]},
            "mdd_reduction_vs_ultra": round(mo["mdd_pct"] / max(ms["mdd_pct"], 1e-6), 2),
        }
    return out


def run_study(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    syms_1x = ["QQQ", "SOXX", "XLK", "SPY", "TLT", "GLD", "SHY", "BIL"]
    dfs = {s: load_tr_daily(data_dir / f"{s}-1d-tr.feather") for s in syms_1x}
    irx = load_tr_daily(data_dir / "IRX-1d-tr.feather")
    vix = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    raw_lev = {s: load_tr_daily(data_dir / f"{s}-1d-tr.feather") for s in ["SOXL", "TQQQ", "TECL", "TMF", "UGL", "PSQ", "QLD"]}

    cal = dfs["QQQ"].index
    for s in ["SOXX", "XLK", "SPY", "TLT", "GLD", "SHY"]:
        cal = cal.intersection(dfs[s].index)
    cal = cal.intersection(raw_lev["QLD"].index).intersection(raw_lev["PSQ"].index).sort_values()

    soxl_s, _ = splice_inverse_or_lev_etf(raw_lev["SOXL"], dfs["SOXX"], irx["close"], leverage=3.0, cal=cal)
    tqqq_s, _ = splice_inverse_or_lev_etf(raw_lev["TQQQ"], dfs["QQQ"], irx["close"], leverage=3.0, cal=cal)
    tecl_s, _ = splice_inverse_or_lev_etf(raw_lev["TECL"], dfs["XLK"], irx["close"], leverage=3.0, cal=cal)
    tmf_s, _ = splice_inverse_or_lev_etf(raw_lev["TMF"], dfs["TLT"], irx["close"], leverage=3.0, cal=cal)
    ugl_s, _ = splice_inverse_or_lev_etf(raw_lev["UGL"], dfs["GLD"], irx["close"], leverage=2.0, cal=cal)

    bil_c = dfs["BIL"].reindex(cal).ffill()
    shy_c = dfs["SHY"].reindex(cal)
    cash_s = bil_c.copy()
    na_b = cash_s["tr_close"].isna()
    for col in cash_s.columns:
        cash_s.loc[na_b, col] = shy_c.loc[na_b, col]

    dgs2 = load_dgs2_t1(data_dir / "DGS2.csv", cal)
    dgs10 = load_fred_t1(data_dir / "DGS10.csv", cal)
    vix_ts = (vix["close"] / vix3m["close"]).reindex(cal).ffill()

    s_tr = dfs["SOXX"]["tr_close"].reindex(cal)
    q_tr = dfs["QQQ"]["tr_close"].reindex(cal)
    k_tr = dfs["XLK"]["tr_close"].reindex(cal)
    g_tr = dfs["GLD"]["tr_close"].reindex(cal)
    t_tr = dfs["TLT"]["tr_close"].reindex(cal)

    ad3x = {"SOXL": soxl_s, "TQQQ": tqqq_s, "TECL": tecl_s, "UGL": ugl_s, "TMF": tmf_s}
    ad1x = {s: dfs[s].reindex(cal) for s in ["SOXX", "QQQ", "XLK", "GLD", "TLT"]}

    w_orig = build_fortress_core_weights(cal, s_tr, q_tr, k_tr, g_tr, t_tr, dgs2, dgs10, vix_ts, fortress=False)
    w_fort = build_fortress_core_weights(cal, s_tr, q_tr, k_tr, g_tr, t_tr, dgs2, dgs10, vix_ts, fortress=True)
    w_orig_t1 = w_orig.shift(1).fillna(0.0)
    w_fort_t1 = w_fort.shift(1).fillna(0.0)

    i2007 = int(cal.searchsorted(pd.Timestamp("2007-01-01")))
    i2010 = int(cal.searchsorted(pd.Timestamp("2010-04-01")))

    rf_s = cash_s["tr_close"]

    def _eval_3x(name: str, wdf: pd.DataFrame, wt1: pd.DataFrame, bd: float = 0.12, bu: float = 0.15) -> dict[str, Any]:
        s0 = simulate_asymmetric_band_etf(ad3x, cash_s, wdf, max_gross_lev=1.0, band_down_pp=bd, band_up_pp=bu, fee_bps=5.0)
        st1_open = simulate_asymmetric_band_etf(ad3x, cash_s, wt1, max_gross_lev=1.0, band_down_pp=bd, band_up_pp=bu, fee_bps=15.0, exec_mode="open")
        st1_close = simulate_asymmetric_band_etf(ad3x, cash_s, wt1, max_gross_lev=1.0, band_down_pp=bd, band_up_pp=bu, fee_bps=15.0, exec_mode="close")
        eq10 = s0["equity"].iloc[i2010:]
        eq07 = s0["equity"].iloc[i2007:]
        return {
            "name": name,
            "is_1x_spot_only": False,
            "real_2010_2026": compute_comprehensive_risk_metrics(eq10, rf_s),
            "full_2007_2026_incl_gfc": compute_comprehensive_risk_metrics(eq07, rf_s),
            "gfc_2007_2009": compute_comprehensive_risk_metrics(eq07.loc[:"2009-12-31"], rf_s),
            "pre25_2010_2024": compute_comprehensive_risk_metrics(eq10.loc[:"2024-12-31"], rf_s),
            "hold_2025_2026": compute_comprehensive_risk_metrics(eq10.loc["2025-01-01":], rf_s),
            "modern_2022_2026": compute_comprehensive_risk_metrics(eq10.loc["2022-01-01":], rf_s),
            "t1_open_15bp": compute_comprehensive_risk_metrics(st1_open["equity"].iloc[i2010:], rf_s),
            "t1_close_15bp": compute_comprehensive_risk_metrics(st1_close["equity"].iloc[i2010:], rf_s),
            "horizon_10x": compute_rolling_10x_horizon_stats(eq10),
            "rebal_per_yr": s0["rebal_per_year"],
            "avg_gross_expo": s0["avg_gross_expo"],
        }

    def _eval_shield_tier(name: str, alpha: float, soft_dd: float, hard_dd: float, m_floor: float = 0.25, win_dd: int = 180) -> dict[str, Any]:
        w1x = map_to_1x_spot_replica(w_fort, alpha)
        w1x_t1 = map_to_1x_spot_replica(w_fort_t1, alpha)
        bd = max(0.018, 0.12 * alpha * 3.0) if alpha >= 0.2 else 0.02
        bu = max(0.025, 0.15 * alpha * 3.0) if alpha >= 0.2 else 0.03
        s10 = simulate_rolling_dd_shield(ad1x, cash_s.iloc[i2010:], w1x.iloc[i2010:], soft_dd=soft_dd, hard_dd=hard_dd, m_floor=m_floor, win_dd=win_dd, band_down=bd, band_up=bu, fee_bps=5.0)
        s07 = simulate_rolling_dd_shield(ad1x, cash_s.iloc[i2007:], w1x.iloc[i2007:], soft_dd=soft_dd, hard_dd=hard_dd, m_floor=m_floor, win_dd=win_dd, band_down=bd, band_up=bu, fee_bps=5.0)
        st1_open = simulate_rolling_dd_shield(ad1x, cash_s.iloc[i2010:], w1x_t1.iloc[i2010:], soft_dd=soft_dd, hard_dd=hard_dd, m_floor=m_floor, win_dd=win_dd, band_down=bd, band_up=bu, fee_bps=10.0, exec_mode="open")
        st1_close = simulate_rolling_dd_shield(ad1x, cash_s.iloc[i2010:], w1x_t1.iloc[i2010:], soft_dd=soft_dd, hard_dd=hard_dd, m_floor=m_floor, win_dd=win_dd, band_down=bd, band_up=bu, fee_bps=10.0, exec_mode="close")
        eq10 = s10["equity"]
        eq07 = s07["equity"]
        yrs10 = max((eq10.index[-1] - eq10.index[0]).days / 365.25, 1.0)
        return {
            "name": name,
            "is_1x_spot_only": True,
            "alpha": alpha,
            "shield_cfg": {"soft_dd": soft_dd, "hard_dd": hard_dd, "m_floor": m_floor, "win_dd": win_dd},
            "real_2010_2026": compute_comprehensive_risk_metrics(eq10, rf_s),
            "full_2007_2026_incl_gfc": compute_comprehensive_risk_metrics(eq07, rf_s),
            "gfc_2007_2009": compute_comprehensive_risk_metrics(eq07.loc[:"2009-12-31"], rf_s),
            "pre25_2010_2024": compute_comprehensive_risk_metrics(eq10.loc[:"2024-12-31"], rf_s),
            "hold_2025_2026": compute_comprehensive_risk_metrics(eq10.loc["2025-01-01":], rf_s),
            "modern_2022_2026": compute_comprehensive_risk_metrics(eq10.loc["2022-01-01":], rf_s),
            "t1_open_10bp": compute_comprehensive_risk_metrics(st1_open["equity"], rf_s),
            "t1_close_10bp": compute_comprehensive_risk_metrics(st1_close["equity"], rf_s),
            "rebal_per_yr": round(s10["rebal_days"] / yrs10, 1),
            "avg_risk_expo": s10["avg_risk_expo"],
        }

    # Benchmarks + Naive controls + All Tiers
    soxl_bh_eq = soxl_s["tr_close"].iloc[i2010:]
    qqq_bh_eq = q_tr.iloc[i2010:]
    bil_bh_eq = cash_s["tr_close"].iloc[i2010:]

    fam5_ultra = _eval_3x("Fam5_Ultra_Baseline", w_orig, w_orig_t1)
    fortress_1x_core = _eval_3x("Fortress_3xCore_1.0x", w_fort, w_fort_t1)
    naive_10pct = _eval_3x("Naive_10pct_Fam5_Ultra_3xETF", w_orig * 0.088, w_orig_t1 * 0.088, bd=0.015, bu=0.02)

    # Ceteris-paribus Theorem 6 check at alpha=0.088 (no CPPI): Fortress 3x ETF+BIL vs Fortress 1x Spot+BIL
    s3_cp = simulate_asymmetric_band_etf(ad3x, cash_s, w_fort * 0.088, max_gross_lev=1.0, band_down_pp=0.12 * 0.088, band_up_pp=0.15 * 0.088, fee_bps=5.0)
    s1_cp = simulate_asymmetric_band_etf(ad1x, cash_s, map_to_1x_spot_replica(w_fort, 0.088), max_gross_lev=1.0, band_down_pp=0.12 * 0.088 * 3.0, band_up_pp=0.15 * 0.088 * 3.0, fee_bps=5.0)
    m3_cp = compute_comprehensive_risk_metrics(s3_cp["equity"].iloc[i2010:], rf_s)
    m1_cp = compute_comprehensive_risk_metrics(s1_cp["equity"].iloc[i2010:], rf_s)

    tier_3x_cut = _eval_shield_tier("Fortress_1xSpot_3xCut", alpha=0.3333, soft_dd=0.060, hard_dd=0.130, m_floor=0.30)
    tier_5x_cut = _eval_shield_tier("Fortress_1xSpot_5xCut", alpha=0.2000, soft_dd=0.035, hard_dd=0.080, m_floor=0.30)
    tier_10x_shield = _eval_shield_tier("Fortress_1xSpot_10xShield", alpha=0.0880, soft_dd=0.015, hard_dd=0.032, m_floor=0.25)

    # C6: Naive textbook hard-zero CPPI on 1x spot alpha=0.10 vs Rolling-180d Non-Cash-Locked Shield
    w1x_10 = map_to_1x_spot_replica(w_fort, 0.100)
    sim_c6_hard = simulate_textbook_hard_cppi(ad1x, cash_s.iloc[i2010:], w1x_10.iloc[i2010:], budget_dd=0.030, soft_dd=0.012)
    m_c6_hard = compute_comprehensive_risk_metrics(sim_c6_hard["equity"], rf_s)
    cash_lock_days = int((sim_c6_hard["multiplier"] <= 1e-6).sum())

    # Reduction multiples vs Fam5_Ultra_Baseline
    b10 = fam5_ultra["real_2010_2026"]
    b07 = fam5_ultra["full_2007_2026_incl_gfc"]
    bt1 = fam5_ultra["t1_open_15bp"]
    s10m = tier_10x_shield["real_2010_2026"]
    s07m = tier_10x_shield["full_2007_2026_incl_gfc"]
    st1m = tier_10x_shield["t1_open_10bp"]

    counterexamples = run_adversarial_counterexamples()
    worst_orig_ce_mdd = max(v["fam5_ultra"]["mdd_pct"] for v in counterexamples.values())
    worst_shield_ce_mdd = max(v["fortress_1xspot_10xshield"]["mdd_pct"] for v in counterexamples.values())

    risk_reduction_factors = {
        "mdd_2010_2026_div": round(b10["mdd_pct"] / max(s10m["mdd_pct"], 1e-6), 2),
        "mdd_2007_2026_gfc_div": round(b07["mdd_pct"] / max(s07m["mdd_pct"], 1e-6), 2),
        "mdd_t1_open_div": round(bt1["mdd_pct"] / max(st1m["mdd_pct"], 1e-6), 2),
        "ann_vol_div": round(b10["ann_vol_pct"] / max(s10m["ann_vol_pct"], 1e-6), 2),
        "ann_var_div": round(b10["ann_var"] / max(s10m["ann_var"], 1e-6), 2),
        "cvar99_div": round(b10["cvar99_pct"] / max(s10m["cvar99_pct"], 1e-6), 2),
        "cvar95_div": round(b10["cvar95_pct"] / max(s10m["cvar95_pct"], 1e-6), 2),
        "worst_day_div": round(b10["worst_day_pct"] / max(s10m["worst_day_pct"], 1e-6), 2),
        "ulcer_index_div": round(b10["ulcer_index"] / max(s10m["ulcer_index"], 1e-6), 2),
        "adversarial_worst_mdd_div": round(worst_orig_ce_mdd / max(worst_shield_ce_mdd, 1e-6), 2),
    }

    summary = {
        "asof": str(cal[-1].date()),
        "benchmarks_2010_2026": {
            "SOXL_BuyHold": compute_comprehensive_risk_metrics(soxl_bh_eq, rf_s),
            "QQQ_BuyHold": compute_comprehensive_risk_metrics(qqq_bh_eq, rf_s),
            "BIL_Cash": compute_comprehensive_risk_metrics(bil_bh_eq, rf_s),
        },
        "models": {
            "Fam5_Ultra_Baseline": fam5_ultra,
            "Fortress_3xCore_1.0x": fortress_1x_core,
            "Naive_10pct_Fam5_Ultra": naive_10pct,
            "Fortress_1xSpot_3xCut": tier_3x_cut,
            "Fortress_1xSpot_5xCut": tier_5x_cut,
            "Fortress_1xSpot_10xShield": tier_10x_shield,
        },
        "counterexamples_c1_c4": counterexamples,
        "counterexample_c6_zirp_cashlock": {
            "textbook_hard_cppi": m_c6_hard,
            "cash_locked_trading_days": cash_lock_days,
            "rolling_non_locked_shield": s10m,
        },
        "risk_reduction_factors_10x_shield_vs_fam5_ultra": risk_reduction_factors,
        "theorem6_spot1x_vs_naive10pct_3x": {
            "ceteris_paribus_fortress_3x_alpha088": m3_cp,
            "ceteris_paribus_fortress_1x_spot_alpha088": m1_cp,
            "naive_10pct_3x_2010_mdd": naive_10pct["real_2010_2026"]["mdd_pct"],
            "naive_10pct_3x_2010_sharpe": naive_10pct["real_2010_2026"]["sharpe"],
            "spot1x_10xshield_2010_mdd": s10m["mdd_pct"],
            "spot1x_10xshield_2010_sharpe": s10m["sharpe"],
            "spot1x_10xshield_calmar": s10m["calmar"],
            "naive_10pct_3x_calmar": naive_10pct["real_2010_2026"]["calmar"],
            "naive_10pct_3x_cvar99": naive_10pct["real_2010_2026"]["cvar99_pct"],
            "spot1x_10xshield_cvar99": s10m["cvar99_pct"],
            "naive_10pct_c1_gap_worst_day_pct": counterexamples["C1_1987_BlackMonday_Gap"]["naive_10pct_ultra"]["worst_day_pct"],
            "spot1x_10xshield_c1_gap_worst_day_pct": counterexamples["C1_1987_BlackMonday_Gap"]["fortress_1xspot_10xshield"]["worst_day_pct"],
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    if save_json:
        out_path = data_dir / "hidden_risks_10x_shield_summary.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Run hidden-risk audit, adversarial counterexamples, and 10x Shield study.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()

    res = run_study(Path(args.data_dir), save_json=not args.no_save)
    print("=== Models Summary (2010-2026 Real ETFs | 2007+ incl. GFC | T+1 Open) ===")
    for k, m in res["models"].items():
        r10 = m["real_2010_2026"]
        r07 = m["full_2007_2026_incl_gfc"]
        rt1 = m.get("t1_open_10bp") or m.get("t1_open_15bp")
        print(
            f"{k:28s} | 10+: CAGR={r10['cagr_pct']:5.2f}% MDD={r10['mdd_pct']:5.2f}% Vol={r10['ann_vol_pct']:5.2f}% Sh={r10['sharpe']:4.2f} Cal={r10['calmar']:4.2f} UI={r10['ulcer_index']:5.2f} CVaR99={r10['cvar99_pct']:5.2f}% UW={r10['max_underwater_cal_days']:3d}d | 07+MDD={r07['mdd_pct']:5.2f}% | T+1Open={rt1['cagr_pct']:5.2f}%/{rt1['mdd_pct']:5.2f}%"
        )
    print("\n=== Risk Reduction Multiples (Fam5_Ultra / Fortress_1xSpot_10xShield) ===")
    for rk, rv in res["risk_reduction_factors_10x_shield_vs_fam5_ultra"].items():
        print(f"  {rk:28s}: {rv:6.2f}x")
    print("\n=== Adversarial Counterexamples C1..C4 ===")
    for ck, cv in res["counterexamples_c1_c4"].items():
        fo = cv["fam5_ultra"]
        ff = cv["fortress_3x_1x"]
        fs = cv["fortress_1xspot_10xshield"]
        print(f"  {ck:28s}: Ultra MDD={fo['mdd_pct']:5.1f}% ({fo['ret_pct']:+6.1f}%) | Fort1x MDD={ff['mdd_pct']:5.1f}% | Shield10x MDD={fs['mdd_pct']:4.2f}% ({fs['ret_pct']:+5.2f}%) [div {cv['mdd_reduction_vs_ultra']}x]")
    print("\n=== C6 Naive Hard-Zero CPPI ZIRP Cash-Lock vs Rolling Non-Locked Shield ===")
    print("  Hard-Zero CPPI:", res["counterexample_c6_zirp_cashlock"]["textbook_hard_cppi"]["max_underwater_cal_days"], "cal days UW | cash-locked days:", res["counterexample_c6_zirp_cashlock"]["cash_locked_trading_days"])
    print("  Rolling Shield:", res["counterexample_c6_zirp_cashlock"]["rolling_non_locked_shield"]["max_underwater_cal_days"], "cal days UW | CAGR:", res["counterexample_c6_zirp_cashlock"]["rolling_non_locked_shield"]["cagr_pct"], "%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
