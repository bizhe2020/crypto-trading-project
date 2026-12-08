"""2.0x 杠杆 + 4% 融资利率下 QQQ/SHY 策略族参数搜索与样本外（Walk-Forward）审计。

目标：检验类似 chunneng liu 邮件中的策略族（SMA200 迟滞带 + 短期波动率目标 + FRED DGS2
利率冲击过滤 + 宽再平衡死区）在 max_lev=2.0x、融资利率 4.0%、单边 5bp 手续费下，
经严格无前视（t 收盘 → t+1 开盘、DGS2 T-1 滞后）和样本外/Walk-Forward 校验后，
能否真正稳定超越用户当前策略（OKX 实盘口径 & 同 4% 美股 ETF 现货/融资迁移版）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
    period_metrics,
    run_okx_benchmark,
    simulate_us_etf_basket,
)
from strategy.trend_vote import signal_target, vote_target  # noqa: E402


def load_dgs2_t1(path: Path, index: pd.DatetimeIndex) -> pd.Series:
    """加载 FRED DGS2 并对齐到交易日，滞后 1 个交易日（T-1）确保严格无前视。"""
    df = pd.read_csv(path)
    df["day"] = pd.to_datetime(df["observation_date"])
    df["val"] = pd.to_numeric(df["DGS2"], errors="coerce")
    s = df.dropna(subset=["val"]).drop_duplicates("day", keep="last").set_index("day")["val"].sort_index()
    union_idx = index.union(s.index).sort_values()
    aligned = s.reindex(union_idx).ffill().reindex(index)
    return aligned.shift(1)


def _sma200_hysteresis_off(close: pd.Series, sma_buf: float) -> np.ndarray:
    """返回 bool 数组：True 表示处于 SMA200 减仓/风控状态（含预热期）。"""
    c = close.to_numpy(dtype=float)
    sma = close.rolling(200).mean().to_numpy(dtype=float)
    if sma_buf <= 0.0:
        return np.isnan(sma) | (c <= sma)
    out = np.ones(len(c), dtype=bool)
    state_off = True
    hi_mult = 1.0 + float(sma_buf)
    lo_mult = 1.0 - float(sma_buf)
    for i in range(len(c)):
        if np.isnan(sma[i]):
            out[i] = True
            continue
        if state_off and c[i] > sma[i] * hi_mult:
            state_off = False
        elif (not state_off) and c[i] < sma[i] * lo_mult:
            state_off = True
        out[i] = state_off
    return out


def build_qqq_shy_weights(
    qqq_tr_close: pd.Series,
    dgs_t1: pd.Series | None,
    *,
    max_lev: float = 2.0,
    sma_buf: float = 0.0,
    off_mult: float = 0.0,
    rv_win: int | None = None,
    target_vol: float | None = None,
    dgs_win: int = 105,
    dgs_bp: float | None = None,
    dgs_mode: str = "and",
) -> pd.Series:
    """构造 t 收盘算得、并已 shift(1) 到 t+1 开盘生效的 QQQ 目标权重序列。"""
    sma200 = qqq_tr_close.rolling(200).mean()
    sma_na = sma200.isna().to_numpy(dtype=bool)
    risk_off = _sma200_hysteresis_off(qqq_tr_close, sma_buf)

    if target_vol is None or rv_win is None:
        base_w = np.where(sma_na, 0.0, float(max_lev))
    else:
        rv = (qqq_tr_close.pct_change().rolling(int(rv_win)).std(ddof=1) * np.sqrt(252.0)).to_numpy(dtype=float)
        valid = (~sma_na) & (~np.isnan(rv)) & (rv > 0.0)
        raw_w = np.where(valid, float(target_vol) / np.where(valid, rv, 1.0), 0.0)
        base_w = np.clip(raw_w, 0.0, float(max_lev))

    w = np.where(risk_off, base_w * float(off_mult), base_w)

    if dgs_bp is not None and dgs_t1 is not None:
        dgs_aligned = dgs_t1.reindex(qqq_tr_close.index)
        shock = ((dgs_aligned - dgs_aligned.shift(int(dgs_win))) * 100.0) > float(dgs_bp)
        shock_arr = shock.fillna(False).to_numpy(dtype=bool)
        if dgs_mode == "and":
            w = np.where(shock_arr & risk_off, 0.0, w)
        elif dgs_mode == "or":
            w = np.where(shock_arr, 0.0, w)
        else:
            raise ValueError(f"unknown dgs_mode: {dgs_mode}")

    return pd.Series(w, index=qqq_tr_close.index, dtype=float).shift(1).fillna(0.0)


def simulate_qqq_shy(
    qqq_df: pd.DataFrame,
    shy_df: pd.DataFrame,
    weights_shifted: pd.Series,
    *,
    band_pp: float = 0.10,
    fee_bps: float = 5.0,
    margin_rate: float = 0.04,
    maint_margin_frac: float = 0.25,
    clear_on_zero: bool = True,
) -> dict[str, Any]:
    """高性能 QQQ/SHY 单资产+短债现金扫尾日频模拟器（严格 t+1 开盘成交）。"""
    cal = qqq_df.index.intersection(shy_df.index).sort_values()
    if len(cal) == 0:
        raise ValueError("empty common trading calendar")

    qo_arr = qqq_df["tr_open"].reindex(cal).to_numpy(dtype=float)
    ql_arr = qqq_df["tr_low"].reindex(cal).to_numpy(dtype=float)
    qc_arr = qqq_df["tr_close"].reindex(cal).to_numpy(dtype=float)
    so_arr = shy_df["tr_open"].reindex(cal).to_numpy(dtype=float)
    sl_arr = shy_df["tr_low"].reindex(cal).to_numpy(dtype=float)
    sc_arr = shy_df["tr_close"].reindex(cal).to_numpy(dtype=float)
    w_arr = np.maximum(0.0, weights_shifted.reindex(cal).fillna(0.0).to_numpy(dtype=float))

    cal_s = pd.Series(cal, index=cal)
    gaps = (cal_s.shift(-1) - cal_s).dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).to_numpy(dtype=float)
    day_strs = [str(d.date()) for d in cal]

    fee_rate = float(fee_bps) * 1e-4
    daily_rate = float(margin_rate) / 365.0

    cash = 1.0
    q_sh = 0.0
    s_sh = 0.0
    rebal_days = 0
    cum_interest = 0.0
    cum_fees = 0.0
    mc25: list[str] = []
    mc30: list[str] = []

    n = len(cal)
    eq_arr = np.empty(n, dtype=float)
    gross_expo_arr = np.empty(n, dtype=float)
    borrowed_ratio_arr = np.empty(n, dtype=float)

    for i in range(n):
        qo, ql, qc = qo_arr[i], ql_arr[i], qc_arr[i]
        so, sl, sc = so_arr[i], sl_arr[i], sc_arr[i]

        eq_open = cash + q_sh * qo + s_sh * so
        cur_w = (q_sh * qo / eq_open) if eq_open > 0.0 else 0.0
        tgt_w = w_arr[i]

        need_clear = tgt_w <= 0.0 and q_sh > 0.0 and (clear_on_zero or cur_w > band_pp)
        need_rebal = tgt_w > 0.0 and abs(tgt_w - cur_w) > band_pp

        if need_clear or need_rebal:
            rebal_days += 1
            target_notional = tgt_w * max(eq_open, 0.0) if tgt_w > 0.0 else 0.0
            cur_notional = q_sh * qo
            delta_q = target_notional - cur_notional
            fee_q = abs(delta_q) * fee_rate
            cash -= delta_q + fee_q
            cum_fees += fee_q
            q_sh = (target_notional / qo) if (target_notional > 0.0 and qo > 0.0) else 0.0

            shy_target = max(0.0, eq_open - q_sh * qo)
            cur_shy = s_sh * so
            if shy_target <= 1e-12:
                if s_sh > 0.0:
                    fee_s = cur_shy * fee_rate
                    cash += cur_shy - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0
            else:
                delta_s = shy_target - cur_shy
                if delta_s > 1e-12:
                    buy_s = min(delta_s, max(0.0, cash / (1.0 + fee_rate)))
                    if buy_s > 1e-12 and so > 0.0:
                        fee_s = buy_s * fee_rate
                        cash -= buy_s + fee_s
                        cum_fees += fee_s
                        s_sh += buy_s / so
                elif delta_s < -1e-12:
                    sell_s = min(-delta_s, cur_shy)
                    if sell_s > 1e-12 and so > 0.0:
                        fee_s = sell_s * fee_rate
                        cash += sell_s - fee_s
                        cum_fees += fee_s
                        s_sh = 0.0 if sell_s >= cur_shy - 1e-12 else max(0.0, s_sh - sell_s / so)

            # 确保绝不一边持有 SHY 一边支付融资利息
            if cash < -1e-12 and s_sh > 0.0 and so > 0.0:
                cur_shy_now = s_sh * so
                sell_needed = min(cur_shy_now, -cash / max(1.0 - fee_rate, 1e-9))
                if sell_needed > 1e-12:
                    fee_s = sell_needed * fee_rate
                    cash += sell_needed - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0 if sell_needed >= cur_shy_now - 1e-12 else max(0.0, s_sh - sell_needed / so)

        if abs(cash) < 1e-12:
            cash = 0.0
        borrowed = max(0.0, -cash)

        if borrowed > 0.0:
            mv_low = q_sh * ql + s_sh * sl
            eq_low = cash + mv_low
            if mv_low > 0.0:
                mr = eq_low / mv_low
                if mr < maint_margin_frac:
                    mc25.append(day_strs[i])
                if mr < 0.30:
                    mc30.append(day_strs[i])

            interest = borrowed * daily_rate * gaps[i]
            cash -= interest
            cum_interest += interest

        mv_close = q_sh * qc + s_sh * sc
        eq_close = cash + mv_close
        eq_arr[i] = eq_close
        gross_expo_arr[i] = (mv_close / eq_close) if eq_close > 0.0 else 0.0
        borrowed_ratio_arr[i] = (borrowed / eq_close) if eq_close > 0.0 else 0.0

    eq_s = pd.Series(eq_arr, index=cal, name="equity")
    return {
        "equity": eq_s,
        "rebal_days": rebal_days,
        "rebal_per_year": round(rebal_days / max((cal[-1] - cal[0]).days / 365.25, 1e-9), 1),
        "avg_gross_expo": round(float(gross_expo_arr.mean()), 2),
        "avg_borrowed_ratio": round(float(borrowed_ratio_arr.mean()), 2),
        "max_borrowed_ratio": round(float(borrowed_ratio_arr.max()), 2),
        "cum_interest": round(cum_interest, 3),
        "cum_fees": round(cum_fees, 3),
        "margin_calls_25": mc25,
        "margin_calls_30": mc30,
    }


def _config_label(cfg: dict[str, Any]) -> str:
    rv_str = f"rv{cfg['rv_win']}@{cfg['target_vol']}" if cfg["target_vol"] is not None else "noVol"
    dgs_str = (
        f"dgs{cfg['dgs_win']}>{cfg['dgs_bp']}({cfg['dgs_mode']})"
        if cfg["dgs_bp"] is not None
        else "noDGS"
    )
    return (
        f"buf{int(round(cfg['sma_buf'] * 100))}%_off{cfg['off_mult']}_"
        f"{rv_str}_{dgs_str}_band{cfg['band_pp']*100:.1f}%"
    )


def _eval_windows(eq: pd.Series, mc25: list[str] | None = None) -> dict[str, Any]:
    wins = {
        "2007+": ("2007-01-01", None),
        "2007-13": ("2007-01-01", "2013-12-31"),
        "2014-20": ("2014-01-01", "2020-12-31"),
        "2021+": ("2021-01-01", None),
        "2014+WF": ("2014-01-01", None),
        "2019+Test": ("2019-01-01", None),
        "2007-18Train": ("2007-01-01", "2018-12-31"),
        "2026-05+": ("2026-05-01", "2026-12-04"),
    }
    out = {k: period_metrics(eq, st, ed) for k, (st, ed) in wins.items()}
    if mc25 is not None:
        out["mc25_total"] = len(mc25)
    return out


def build_grid_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    rv_specs = [(None, None), (12, 0.30), (12, 0.40), (20, 0.30), (20, 0.40)]
    dgs_specs = [(None, None, "and"), (105, 55, "and"), (105, 55, "or"), (105, 80, "or"), (60, 55, "or")]

    for sma_buf in (0.0, 0.02, 0.03):
        for off_mult in (0.0, 0.5):
            for rv_win, tv in rv_specs:
                for dgs_win, dgs_bp, dgs_mode in dgs_specs:
                    # off_mult==0 时 risk_off 已把仓位归零，dgs_mode=="and" 与无 DGS 完全等价
                    if off_mult == 0.0 and dgs_bp is not None and dgs_mode == "and":
                        continue
                    for band_pp in (0.10, 0.20, 0.325):
                        key = (sma_buf, off_mult, rv_win, tv, dgs_win, dgs_bp, dgs_mode if dgs_bp else None, band_pp)
                        if key in seen:
                            continue
                        seen.add(key)
                        configs.append(
                            {
                                "sma_buf": sma_buf,
                                "off_mult": off_mult,
                                "rv_win": rv_win,
                                "target_vol": tv,
                                "dgs_win": dgs_win if dgs_bp is not None else None,
                                "dgs_bp": dgs_bp,
                                "dgs_mode": dgs_mode,
                                "band_pp": band_pp,
                            }
                        )

    # 补充 chunneng 邻域细扫（target_vol 在 0.30~0.50 间）
    for tv in (0.30, 0.35, 0.40, 0.415, 0.45, 0.50):
        for dgs_mode in ("and", "or"):
            key = (0.03, 0.5, 12, tv, 105, 55, dgs_mode, 0.325)
            if key not in seen:
                seen.add(key)
                configs.append(
                    {
                        "sma_buf": 0.03,
                        "off_mult": 0.5,
                        "rv_win": 12,
                        "target_vol": tv,
                        "dgs_win": 105,
                        "dgs_bp": 55,
                        "dgs_mode": dgs_mode,
                        "band_pp": 0.325,
                    }
                )
    return configs


def run_param_search(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    qqq = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    gld = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    shy = load_tr_daily(data_dir / "SHY-1d-tr.feather")
    bil = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    dgs_t1 = load_dgs2_t1(data_dir / "DGS2.csv", qqq.index)

    # 验证 DGS2_T-1 105 日差值与邮件是否一致
    dgs_diff_105 = (dgs_t1 - dgs_t1.shift(105)) * 100.0
    sanity = {}
    for dt_str in ("2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"):
        ts = pd.Timestamp(dt_str)
        if ts in dgs_t1.index:
            sanity[dt_str] = {
                "dgs_t1": round(float(dgs_t1.at[ts]), 2),
                "diff_105td_bp": round(float(dgs_diff_105.at[ts]), 1),
            }

    # A. 基准组
    baselines: list[dict[str, Any]] = []
    okx = run_okx_benchmark(qqq, gld)
    baselines.append({"name": "Current OKX Perp: QQQ1.5+GLD0.6 (5.2%/9.6%, 8bp)", "windows": _eval_windows(okx["equity"], [])})

    v_qqq_tr = signal_target(qqq["tr_close"], "sma200").shift(1).fillna(0.0)
    v_gld_tr = vote_target(gld["tr_close"]).shift(1).fillna(0.0)

    us_cur_21 = simulate_us_etf_basket(
        {"QQQ": qqq, "GLD": gld},
        {"QQQ": v_qqq_tr, "GLD": v_gld_tr},
        shy,
        {"QQQ": 0.7143, "GLD": 0.2857},
        multiplier=2.1,
        fee_bps=5.0,
        margin_rate_series=0.04,
    )
    baselines.append(
        {
            "name": "Current Basket on US ETF @ 4%: QQQ1.5+GLD0.6+SHY (5bp)",
            "windows": _eval_windows(us_cur_21["equity"], us_cur_21["margin_calls_25"]),
            "rebal_per_year": round(us_cur_21["rebal_days"] / us_cur_21["years_total"], 1),
        }
    )

    us_cur_15 = simulate_us_etf_basket(
        {"QQQ": qqq, "GLD": gld},
        {"QQQ": v_qqq_tr, "GLD": v_gld_tr},
        shy,
        {"QQQ": 0.7, "GLD": 0.3},
        multiplier=1.5,
        fee_bps=5.0,
        margin_rate_series=0.04,
    )
    baselines.append(
        {
            "name": "Current Basket 1.5x on US ETF @ 4%: QQQ1.05+GLD0.45+SHY (5bp)",
            "windows": _eval_windows(us_cur_15["equity"], us_cur_15["margin_calls_25"]),
            "rebal_per_year": round(us_cur_15["rebal_days"] / us_cur_15["years_total"], 1),
        }
    )

    w_simple_2x = build_qqq_shy_weights(qqq["tr_close"], dgs_t1, max_lev=2.0, sma_buf=0.0, off_mult=0.0)
    sim_simple_2x = simulate_qqq_shy(qqq, shy, w_simple_2x, band_pp=0.10, fee_bps=5.0, margin_rate=0.04)
    baselines.append(
        {
            "name": "Simple QQQ 2.0x SMA200 + SHY @ 4% (buf=0, off=0, 5bp)",
            "windows": _eval_windows(sim_simple_2x["equity"], sim_simple_2x["margin_calls_25"]),
            "rebal_per_year": sim_simple_2x["rebal_per_year"],
        }
    )

    qqq_bh = qqq["tr_close"] / qqq["tr_close"].iloc[0]
    baselines.append({"name": "QQQ 1x Buy & Hold (Total Return)", "windows": _eval_windows(qqq_bh, [])})

    # B. 逐层消融
    ablation_specs = [
        ("L0: Base QQQ 2.0x SMA200 (buf=0, off=0, band=10%)", dict(sma_buf=0.0, off_mult=0.0, rv_win=None, target_vol=None, dgs_bp=None, dgs_mode="and"), 0.10),
        ("L1a: + Hysteresis buf=2% (off=0)", dict(sma_buf=0.02, off_mult=0.0, rv_win=None, target_vol=None, dgs_bp=None, dgs_mode="and"), 0.10),
        ("L1b: + Hysteresis buf=3% (off=0)", dict(sma_buf=0.03, off_mult=0.0, rv_win=None, target_vol=None, dgs_bp=None, dgs_mode="and"), 0.10),
        ("L1c: + Hysteresis buf=3% + half off_mult=0.5", dict(sma_buf=0.03, off_mult=0.5, rv_win=None, target_vol=None, dgs_bp=None, dgs_mode="and"), 0.10),
        ("L2a: + VolTarget rv12 tv=0.30 (buf=0, off=0)", dict(sma_buf=0.0, off_mult=0.0, rv_win=12, target_vol=0.30, dgs_bp=None, dgs_mode="and"), 0.10),
        ("L2b: + VolTarget rv12 tv=0.40 (buf=0, off=0)", dict(sma_buf=0.0, off_mult=0.0, rv_win=12, target_vol=0.40, dgs_bp=None, dgs_mode="and"), 0.10),
        ("L2c: + VolTarget rv20 tv=0.35 (buf=0, off=0)", dict(sma_buf=0.0, off_mult=0.0, rv_win=20, target_vol=0.35, dgs_bp=None, dgs_mode="and"), 0.10),
        ("L3a: + DGS2 105d>55bp OR (buf=0, off=0)", dict(sma_buf=0.0, off_mult=0.0, rv_win=None, target_vol=None, dgs_win=105, dgs_bp=55, dgs_mode="or"), 0.10),
        ("L3b: + DGS2 105d>55bp AND (buf=3%, off=0.5)", dict(sma_buf=0.03, off_mult=0.5, rv_win=None, target_vol=None, dgs_win=105, dgs_bp=55, dgs_mode="and"), 0.10),
        ("L4a: + Wide band 32.5% (buf=0, off=0, noVol)", dict(sma_buf=0.0, off_mult=0.0, rv_win=None, target_vol=None, dgs_bp=None, dgs_mode="and"), 0.325),
        ("L4b: Chunneng-Zone (buf=3%,off=0.5,rv12@0.40,dgs105>55 and,band=32.5%)", dict(sma_buf=0.03, off_mult=0.5, rv_win=12, target_vol=0.40, dgs_win=105, dgs_bp=55, dgs_mode="and"), 0.325),
        ("L4c: Chunneng-Zone OR (buf=3%,off=0.5,rv12@0.40,dgs105>55 or,band=32.5%)", dict(sma_buf=0.03, off_mult=0.5, rv_win=12, target_vol=0.40, dgs_win=105, dgs_bp=55, dgs_mode="or"), 0.325),
    ]
    ablation_rows: list[dict[str, Any]] = []
    for label, kw, band_pp in ablation_specs:
        w = build_qqq_shy_weights(qqq["tr_close"], dgs_t1, max_lev=2.0, **kw)
        sim = simulate_qqq_shy(qqq, shy, w, band_pp=band_pp, fee_bps=5.0, margin_rate=0.04)
        ablation_rows.append(
            {
                "name": label,
                "windows": _eval_windows(sim["equity"], sim["margin_calls_25"]),
                "rebal_per_year": sim["rebal_per_year"],
                "avg_gross_expo": sim["avg_gross_expo"],
            }
        )

    # C. 网格搜索 + 样本外分割 + 平台稳定性 + Walk-Forward
    grid_configs = build_grid_configs()
    grid_records: list[dict[str, Any]] = []
    eq_by_idx: list[pd.Series] = []
    mc_by_idx: list[list[str]] = []

    for idx, cfg in enumerate(grid_configs):
        w = build_qqq_shy_weights(
            qqq["tr_close"],
            dgs_t1,
            max_lev=2.0,
            sma_buf=cfg["sma_buf"],
            off_mult=cfg["off_mult"],
            rv_win=cfg["rv_win"],
            target_vol=cfg["target_vol"],
            dgs_win=cfg["dgs_win"] or 105,
            dgs_bp=cfg["dgs_bp"],
            dgs_mode=cfg["dgs_mode"],
        )
        sim = simulate_qqq_shy(qqq, shy, w, band_pp=cfg["band_pp"], fee_bps=5.0, margin_rate=0.04)
        eq = sim["equity"]
        mc = sim["margin_calls_25"]
        eq_by_idx.append(eq)
        mc_by_idx.append(mc)
        grid_records.append(
            {
                "idx": idx,
                "label": _config_label(cfg),
                "cfg": cfg,
                "windows": _eval_windows(eq, mc),
                "rebal_per_year": sim["rebal_per_year"],
                "avg_gross_expo": sim["avg_gross_expo"],
                "margin_calls_30": len(sim["margin_calls_30"]),
            }
        )

    # 筛选零强平告警的候选（如全部有则放宽）
    safe_recs = [r for r in grid_records if r["windows"]["mc25_total"] == 0] or grid_records
    top5_calmar = sorted(safe_recs, key=lambda r: r["windows"]["2007+"]["calmar"] or -99.0, reverse=True)[:5]
    top3_cagr = sorted(safe_recs, key=lambda r: r["windows"]["2007+"]["cagr_pct"] or -99.0, reverse=True)[:3]

    # Train (2007-2018) -> Test (2019-2026) 严格切分
    train_safe = [
        r for r in grid_records
        if sum(1 for d in mc_by_idx[r["idx"]] if "2007-01-01" <= d <= "2018-12-31") == 0
    ] or grid_records
    train_sorted = sorted(train_safe, key=lambda r: r["windows"]["2007-18Train"]["calmar"] or -99.0, reverse=True)
    train_top1 = train_sorted[0]
    train_top5 = train_sorted[:5]

    # 平台占比检查
    cur_us_calmar_07 = baselines[1]["windows"]["2007+"]["calmar"]
    cur_us_calmar_19 = baselines[1]["windows"]["2019+Test"]["calmar"]
    okx_calmar_07 = baselines[0]["windows"]["2007+"]["calmar"]
    okx_calmar_19 = baselines[0]["windows"]["2019+Test"]["calmar"]

    beat_us_07 = sum(1 for r in grid_records if (r["windows"]["2007+"]["calmar"] or -99) > cur_us_calmar_07)
    beat_us_19 = sum(1 for r in grid_records if (r["windows"]["2019+Test"]["calmar"] or -99) > cur_us_calmar_19)
    beat_okx_07 = sum(1 for r in grid_records if (r["windows"]["2007+"]["calmar"] or -99) > okx_calmar_07)
    beat_okx_19 = sum(1 for r in grid_records if (r["windows"]["2019+Test"]["calmar"] or -99) > okx_calmar_19)
    beat_simple_19 = sum(
        1 for r in grid_records
        if (r["windows"]["2019+Test"]["calmar"] or -99) > baselines[3]["windows"]["2019+Test"]["calmar"]
    )

    # D. 扩展窗口 Walk-Forward (2014..2026)
    rets_list = [eq.pct_change().fillna(0.0) for eq in eq_by_idx]
    wf_daily_rets = []
    wf_picks = []
    for yr in range(2014, 2027):
        train_end = f"{yr - 1}-12-31"
        best_idx = None
        best_calmar = -999.0
        for r in grid_records:
            i = r["idx"]
            mc_train = sum(1 for d in mc_by_idx[i] if "2007-01-01" <= d <= train_end)
            if mc_train > 0:
                continue
            m = period_metrics(eq_by_idx[i], "2007-01-01", train_end)
            cal_val = m["calmar"] if m["calmar"] is not None else -999.0
            if cal_val > best_calmar:
                best_calmar = cal_val
                best_idx = i
        if best_idx is None:
            best_idx = 0
        yr_mask = (eq_by_idx[best_idx].index >= f"{yr}-01-01") & (eq_by_idx[best_idx].index <= f"{yr}-12-31")
        yr_rets = rets_list[best_idx][yr_mask]
        if len(yr_rets) > 0:
            wf_daily_rets.append(yr_rets)
            wf_picks.append({"year": yr, "picked": grid_records[best_idx]["label"], "train_calmar": best_calmar})

    wf_rets_all = pd.concat(wf_daily_rets).sort_index()
    wf_eq = (1.0 + wf_rets_all).cumprod()
    wf_metrics = {
        "2014+WF": period_metrics(wf_eq, "2014-01-01", None),
        "2014-20": period_metrics(wf_eq, "2014-01-01", "2020-12-31"),
        "2021+": period_metrics(wf_eq, "2021-01-01", None),
        "2019+Test": period_metrics(wf_eq, "2019-01-01", None),
        "2026-05+": period_metrics(wf_eq, "2026-05-01", "2026-12-04"),
    }

    # E. 对前排稳健候选做利率 / 手续费 / BIL 敏感性测试
    sens_targets = [
        ("Simple_2x_SMA200", dict(sma_buf=0.0, off_mult=0.0, rv_win=None, target_vol=None, dgs_win=105, dgs_bp=None, dgs_mode="and", band_pp=0.10)),
        ("TrainTop1_" + train_top1["label"], train_top1["cfg"]),
        ("InSampleTop1_" + top5_calmar[0]["label"], top5_calmar[0]["cfg"]),
        ("ChunnengZone_tv0.40_and", dict(sma_buf=0.03, off_mult=0.5, rv_win=12, target_vol=0.40, dgs_win=105, dgs_bp=55, dgs_mode="and", band_pp=0.325)),
    ]
    sensitivity: list[dict[str, Any]] = []
    for name, cfg in sens_targets:
        w = build_qqq_shy_weights(
            qqq["tr_close"],
            dgs_t1,
            max_lev=2.0,
            sma_buf=cfg["sma_buf"],
            off_mult=cfg["off_mult"],
            rv_win=cfg["rv_win"],
            target_vol=cfg["target_vol"],
            dgs_win=cfg["dgs_win"] or 105,
            dgs_bp=cfg["dgs_bp"],
            dgs_mode=cfg["dgs_mode"],
        )
        rows = {}
        for mr in (0.04, 0.058, 0.075):
            for fb in (2.0, 5.0):
                sim = simulate_qqq_shy(qqq, shy, w, band_pp=cfg["band_pp"], fee_bps=fb, margin_rate=mr)
                rows[f"rate{mr*100:.1f}%_fee{int(fb)}bp"] = {
                    "2007+": period_metrics(sim["equity"], "2007-01-01"),
                    "2021+": period_metrics(sim["equity"], "2021-01-01"),
                }
        sim_bil = simulate_qqq_shy(qqq, bil, w, band_pp=cfg["band_pp"], fee_bps=5.0, margin_rate=0.04)
        sim_shy08 = simulate_qqq_shy(qqq, shy, w, band_pp=cfg["band_pp"], fee_bps=5.0, margin_rate=0.04)
        rows["BIL_vs_SHY_rate4_fee5bp"] = {
            "BIL_2008+": period_metrics(sim_bil["equity"], "2008-01-01"),
            "SHY_2008+": period_metrics(sim_shy08["equity"], "2008-01-01"),
            "BIL_2021+": period_metrics(sim_bil["equity"], "2021-01-01"),
            "SHY_2021+": period_metrics(sim_shy08["equity"], "2021-01-01"),
        }
        sensitivity.append({"name": name, "runs": rows})

    summary = {
        "data_end": str(qqq.index[-1].date()),
        "dgs2_sanity_check": sanity,
        "grid_count": len(grid_records),
        "baselines": baselines,
        "ablation": ablation_rows,
        "top5_calmar_insample": top5_calmar,
        "top3_cagr_insample": top3_cagr,
        "train_top1_oos": train_top1,
        "train_top5_oos_median": {
            "2007-18Train_calmar": round(float(np.median([r["windows"]["2007-18Train"]["calmar"] for r in train_top5])), 2),
            "2019+Test_cagr": round(float(np.median([r["windows"]["2019+Test"]["cagr_pct"] for r in train_top5])), 2),
            "2019+Test_mdd": round(float(np.median([r["windows"]["2019+Test"]["mdd_pct"] for r in train_top5])), 2),
            "2019+Test_calmar": round(float(np.median([r["windows"]["2019+Test"]["calmar"] for r in train_top5])), 2),
        },
        "plateau": {
            "total": len(grid_records),
            "beat_us4_2007_calmar": beat_us_07,
            "beat_us4_2019test_calmar": beat_us_19,
            "beat_okx_2007_calmar": beat_okx_07,
            "beat_okx_2019test_calmar": beat_okx_19,
            "beat_simple2x_2019test_calmar": beat_simple_19,
        },
        "walk_forward_2014_2026": {
            "metrics": wf_metrics,
            "yearly_picks": wf_picks,
        },
        "sensitivity": sensitivity,
    }

    if save_json:
        out_path = data_dir / "param_search_summary.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary


def _fmt(m: dict[str, Any]) -> str:
    if not m or m.get("cagr_pct") is None:
        return "N/A".center(18)
    return f"{m['cagr_pct']:5.1f}%/{m['mdd_pct']:4.1f}%/{m['calmar']:4.2f}"


def print_summary(summary: dict[str, Any]) -> None:
    print(f"Data end: {summary['data_end']} | Grid configs tested: {summary['grid_count']}")
    print("DGS2 T-1 105-TD diff sanity check:", summary["dgs2_sanity_check"])

    print("\n=== A. BASELINES (CAGR / MDD / Calmar) ===")
    hdr = f"{'Strategy':58s} {'2007+':>18s}  {'2014+WF':>18s}  {'2019+Test':>18s}  {'2021+':>18s}  {'26-05+':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for r in summary["baselines"]:
        w = r["windows"]
        m26 = w["2026-05+"]
        s26 = f"{m26['total_ret_pct']:+5.1f}%/{m26['mdd_pct']:4.1f}%"
        print(f"{r['name']:58s} {_fmt(w['2007+']):>18s}  {_fmt(w['2014+WF']):>18s}  {_fmt(w['2019+Test']):>18s}  {_fmt(w['2021+']):>18s}  {s26:>12s}")

    print("\n=== B. LAYER-BY-LAYER ABLATION (2.0x @ 4%, 5bp, 3 independent eras) ===")
    hdr_b = f"{'Layer':68s} {'2007+':>17s}  {'2007-13':>17s}  {'2014-20':>17s}  {'2021+':>17s}  {'Reb':>5s} {'MC':>3s}"
    print(hdr_b)
    print("-" * len(hdr_b))
    for r in summary["ablation"]:
        w = r["windows"]
        print(f"{r['name']:68s} {_fmt(w['2007+']):>17s}  {_fmt(w['2007-13']):>17s}  {_fmt(w['2014-20']):>17s}  {_fmt(w['2021+']):>17s}  {r['rebal_per_year']:5.1f} {w['mc25_total']:3d}")

    print("\n=== C1. IN-SAMPLE TOP-5 BY CALMAR (2007+, UPPER BOUND ONLY) ===")
    for rank, r in enumerate(summary["top5_calmar_insample"], 1):
        w = r["windows"]
        print(f"  #{rank} {r['label']:48s} 07+ {_fmt(w['2007+'])} | 19+Test {_fmt(w['2019+Test'])} | 26-05+ {w['2026-05+']['total_ret_pct']:+5.1f}% | Reb {r['rebal_per_year']}/yr")

    print("\n=== C2. TRAIN (2007-2018) TOP-1 -> STRICT TEST (2019-2026) ===")
    t1 = summary["train_top1_oos"]
    w1 = t1["windows"]
    print(f"  TrainTop1: {t1['label']} | Train {_fmt(w1['2007-18Train'])} -> Test {_fmt(w1['2019+Test'])} | Full07+ {_fmt(w1['2007+'])} | 26-05+ {w1['2026-05+']['total_ret_pct']:+5.1f}%")
    print(f"  TrainTop5 OOS Median (2019+Test): {summary['train_top5_oos_median']}")

    p = summary["plateau"]
    print(
        f"\n=== C3. PARAMETER PLATEAU ({p['total']} configs) ===\n"
        f"  Beat Current US@4% (Calmar): 2007+ = {p['beat_us4_2007_calmar']}/{p['total']} ({p['beat_us4_2007_calmar']/p['total']*100:.1f}%), "
        f"2019+Test = {p['beat_us4_2019test_calmar']}/{p['total']} ({p['beat_us4_2019test_calmar']/p['total']*100:.1f}%)\n"
        f"  Beat OKX Perp (Calmar):      2007+ = {p['beat_okx_2007_calmar']}/{p['total']} ({p['beat_okx_2007_calmar']/p['total']*100:.1f}%), "
        f"2019+Test = {p['beat_okx_2019test_calmar']}/{p['total']} ({p['beat_okx_2019test_calmar']/p['total']*100:.1f}%)\n"
        f"  Beat Simple 2x SMA200 (2019+Test Calmar): {p['beat_simple2x_2019test_calmar']}/{p['total']} ({p['beat_simple2x_2019test_calmar']/p['total']*100:.1f}%)"
    )

    print("\n=== D. WALK-FORWARD OOS (2014-2026) ===")
    wf_m = summary["walk_forward_2014_2026"]["metrics"]
    print(f"  Walk-Forward OOS : 2014+ {_fmt(wf_m['2014+WF'])} | 14-20 {_fmt(wf_m['2014-20'])} | 21+ {_fmt(wf_m['2021+'])} | 19+ {_fmt(wf_m['2019+Test'])} | 26-05+ {wf_m['2026-05+']['total_ret_pct']:+5.1f}%")
    print(f"  Current US@4%    : 2014+ {_fmt(summary['baselines'][1]['windows']['2014+WF'])}")
    print(f"  Simple 2x SMA200 : 2014+ {_fmt(summary['baselines'][3]['windows']['2014+WF'])}")
    print(f"  Current OKX Perp : 2014+ {_fmt(summary['baselines'][0]['windows']['2014+WF'])}")
    print(f"  QQQ 1x B&H       : 2014+ {_fmt(summary['baselines'][4]['windows']['2014+WF'])}")
    print("  Yearly WF picks:")
    for pk in summary["walk_forward_2014_2026"]["yearly_picks"]:
        print(f"    {pk['year']}: {pk['picked']} (train_calmar={pk['train_calmar']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search 2.0x/4% QQQ/SHY parameters with walk-forward validation.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    summary = run_param_search(Path(args.data_dir), save_json=not args.no_save)
    print_summary(summary)


if __name__ == "__main__":
    main()
