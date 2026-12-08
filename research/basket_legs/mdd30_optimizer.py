"""以全周期 MDD <= 30% 为基线，在 4 个不同模型族上优化年化收益率，并审计样本外稳健性与 2026-05 以来表现。

严格风控与反过拟合口径：
  * 默认执行：t 日收盘出信号 → t+1 日开盘（tr_open）成交；FRED（DGS2 / DGS10）全部滞后 T-1。
  * 默认约束：max_gross_lev <= 2.0x，融资年化利率 4.0%，单边交易费 5bp，总回报 adjclose 口径。
  * 三段严格时间切分（不偷看 2025-2026 选参）：
      Train = 2007-01-01 ~ 2018-12-31
      Val   = 2019-01-01 ~ 2024-12-31
      Holdout = 2025-01-01 ~ 2026-12-04（含 2026-05-01 ~ 12-04 对标邮件 +23.20%）
  * 扩展窗口 Walk-Forward (2014-2026)：每年只用截止上年年底的数据选 MDD <= 28%（2pp 安全垫）且零追保的最大年化候选。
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

from research.basket_legs.qqq_shy_param_search import (  # noqa: E402
    _sma200_hysteresis_off,
    load_dgs2_t1,
)
from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
    period_metrics,
    run_okx_benchmark,
    simulate_us_etf_basket,
)
from strategy.trend_vote import signal_target, vote_target  # noqa: E402


def load_fred_t1(path: Path, index: pd.DatetimeIndex) -> pd.Series:
    """读取 FRED 两列 CSV 并对齐到交易日，滞后 T-1 以确保无前视。"""
    df = pd.read_csv(path)
    date_col = df.columns[0]
    val_col = df.columns[1]
    df["day"] = pd.to_datetime(df[date_col])
    df["val"] = pd.to_numeric(df[val_col], errors="coerce")
    s = df.dropna(subset=["val"]).drop_duplicates("day", keep="last").set_index("day")["val"].sort_index()
    union_idx = index.union(s.index).sort_values()
    return s.reindex(union_idx).ffill().reindex(index).shift(1)


def compute_vol(close: pd.Series, vol_kind: str) -> pd.Series:
    """计算年化波动率：rv12 / rv20（样本标准差）或 dv20（下行波动率）。"""
    rets = close.pct_change()
    if vol_kind == "rv12":
        return rets.rolling(12).std(ddof=1) * np.sqrt(252.0)
    if vol_kind == "rv20":
        return rets.rolling(20).std(ddof=1) * np.sqrt(252.0)
    if vol_kind == "dv20":
        neg_sq = (rets.clip(upper=0.0) ** 2).rolling(20).mean()
        return np.sqrt(neg_sq) * np.sqrt(252.0) * np.sqrt(2.0)
    raise ValueError(f"unknown vol_kind: {vol_kind}")


def dual_speed_trend(close: pd.Series) -> pd.Series:
    """双速均线趋势：0.5*(c>SMA50) + 0.5*(c>SMA200)。"""
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    s1 = (close > sma50).astype(float).where(sma50.notna(), 0.0)
    s2 = (close > sma200).astype(float).where(sma200.notna(), 0.0)
    return 0.5 * s1 + 0.5 * s2


def precompute_sim_prices(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    cal: pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """预对齐并提取纯 Python 浮点列表，避免批量搜索中重复索引和 NumPy 微调用开销。"""
    if cal is None:
        cal = cash_df.index
        for df in asset_dfs.values():
            cal = cal.intersection(df.index)
        cal = cal.sort_values()
    if len(cal) == 0:
        raise ValueError("empty common calendar")

    cal_s = pd.Series(cal, index=cal)
    gaps = (cal_s.shift(-1) - cal_s).dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).tolist()
    day_strs = [str(d.date()) for d in cal]

    assets: dict[str, dict[str, list[float]]] = {}
    for a, df in asset_dfs.items():
        r = df.reindex(cal)
        assets[a] = {
            "open": r["tr_open"].to_numpy(dtype=float).tolist(),
            "low": r["tr_low"].to_numpy(dtype=float).tolist(),
            "close": r["tr_close"].to_numpy(dtype=float).tolist(),
        }
    cr = cash_df.reindex(cal)
    return {
        "cal": cal,
        "gaps": gaps,
        "day_strs": day_strs,
        "assets": assets,
        "cash": {
            "open": cr["tr_open"].to_numpy(dtype=float).tolist(),
            "low": cr["tr_low"].to_numpy(dtype=float).tolist(),
            "close": cr["tr_close"].to_numpy(dtype=float).tolist(),
        },
        "_tuple_cache": {},
    }


def simulate_multi_asset_etf(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    *,
    max_gross_lev: float = 2.0,
    band_pp: float = 0.10,
    fee_bps: float = 5.0,
    margin_rate: float = 0.04,
    maint_margin_frac: float = 0.25,
    exec_mode: str = "open",
    dd_throttle: tuple[float, float] | None = None,
    record_trades: bool = False,
    pre_prices: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """多资产 ETF 现货/融资组合日频模拟器。

    weights_df 在 exec_mode='open' 下须已在外部 shift(1)（t 收盘信号 → t+1 开盘执行）。
    exec_mode='close' 仅作诊断对照（模拟收盘/15:55 执行）。
    """
    assets = list(asset_dfs.keys())
    if not assets:
        raise ValueError("asset_dfs cannot be empty")
    if exec_mode not in {"open", "close"}:
        raise ValueError(f"exec_mode must be open or close, got {exec_mode}")

    px_cache = pre_prices if pre_prices is not None else precompute_sim_prices(asset_dfs, cash_df)
    cal = px_cache["cal"]
    n_days = len(cal)
    n_assets = len(assets)

    cache = px_cache.setdefault("_tuple_cache", {})
    tkey = (tuple(assets), exec_mode)
    if tkey not in cache:
        tr_field = "open" if exec_mode == "open" else "close"
        apx = px_cache["assets"]
        cache[tkey] = (
            list(zip(*(apx[a][tr_field] for a in assets))),
            list(zip(*(apx[a]["low"] for a in assets))),
            list(zip(*(apx[a]["close"] for a in assets))),
        )
    trade_rows, low_rows, close_rows = cache[tkey]

    s_trade_list: list[float] = px_cache["cash"]["open" if exec_mode == "open" else "close"]
    sl_list: list[float] = px_cache["cash"]["low"]
    sc_list: list[float] = px_cache["cash"]["close"]
    gaps: list[float] = px_cache["gaps"]
    day_strs: list[str] = px_cache["day_strs"]

    w_arr = (
        weights_df[assets].to_numpy(dtype=float, copy=True)
        if weights_df.index.equals(cal)
        else weights_df[assets].reindex(cal).fillna(0.0).to_numpy(dtype=float)
    )
    w_arr = np.nan_to_num(w_arr, nan=0.0)
    np.maximum(w_arr, 0.0, out=w_arr)
    row_sums = w_arr.sum(axis=1)
    max_lev_f = float(max_gross_lev)
    over = row_sums > max_lev_f
    if np.any(over):
        w_arr[over] *= max_lev_f / row_sums[over, None]
    w_rows: list[list[float]] = w_arr.tolist()

    fee_rate = float(fee_bps) * 1e-4
    daily_rate = float(margin_rate) / 365.0
    dd_thresh = dd_throttle[0] if dd_throttle is not None else 0.0
    dd_scale = dd_throttle[1] if dd_throttle is not None else 1.0

    cash = 1.0
    shares = [0.0] * n_assets
    s_sh = 0.0
    prev_eq = 1.0
    prev_peak = 1.0
    rebal_days = 0
    cum_interest = 0.0
    cum_fees = 0.0
    mc25: list[str] = []
    mc30: list[str] = []
    mc25_idx: list[int] = []
    mc30_idx: list[int] = []
    trades: list[dict[str, Any]] = []

    eq_vals = [0.0] * n_days
    gross_sum = 0.0
    borrowed_sum = 0.0
    max_borrowed_ratio = 0.0

    for i in range(n_days):
        px_tr = trade_rows[i]
        s_tr = s_trade_list[i]

        risk_mv_tr = 0.0
        for j in range(n_assets):
            risk_mv_tr += shares[j] * px_tr[j]
        cur_shy = (s_sh * s_tr) if s_sh > 0.0 else 0.0
        eq_trade = cash + risk_mv_tr + cur_shy

        w_row = w_rows[i]
        dd_mult = 1.0
        if dd_throttle is not None and prev_peak > 0.0:
            if (1.0 - prev_eq / prev_peak) >= dd_thresh:
                dd_mult = dd_scale

        risk_traded = False
        for j in range(n_assets):
            tj = w_row[j] * dd_mult
            sj = shares[j]
            if tj <= 0.0:
                if sj > 0.0:
                    risk_traded = True
                    break
            else:
                cw = (sj * px_tr[j] / eq_trade) if eq_trade > 0.0 else 0.0
                if abs(tj - cw) > band_pp:
                    risk_traded = True
                    break

        if risk_traded:
            rebal_days += 1
            pos_eq = eq_trade if eq_trade > 0.0 else 0.0
            rebal_mask = [False] * n_assets
            deltas = [0.0] * n_assets
            cur_notional = [0.0] * n_assets
            for j in range(n_assets):
                pj = px_tr[j]
                sj = shares[j]
                cn = sj * pj
                cur_notional[j] = cn
                tj = w_row[j] * dd_mult
                cw = (cn / eq_trade) if eq_trade > 0.0 else 0.0
                if (tj <= 0.0 and sj > 0.0) or (tj > 0.0 and abs(tj - cw) > band_pp):
                    rebal_mask[j] = True
                    deltas[j] = tj * pos_eq - cn

            # 先卖后买
            buy_indices: list[int] = []
            for j in range(n_assets):
                if not rebal_mask[j]:
                    continue
                dj = deltas[j]
                if dj < -1e-12:
                    cn = cur_notional[j]
                    sell_amt = -dj if -dj < cn else cn
                    fee = sell_amt * fee_rate
                    cash += sell_amt - fee
                    cum_fees += fee
                    pj = px_tr[j]
                    if sell_amt >= cn - 1e-12 or pj <= 0.0:
                        shares[j] = 0.0
                    else:
                        rem = shares[j] - sell_amt / pj
                        shares[j] = rem if rem > 0.0 else 0.0
                    if record_trades:
                        trades.append({"date": day_strs[i], "asset": assets[j], "side": "SELL", "notional_pct": round(sell_amt / max(eq_trade, 1e-9) * 100.0, 1)})
                elif dj > 1e-12 and px_tr[j] > 0.0:
                    buy_indices.append(j)

            # 若不加杠杆且现金不足（如多腿同时买入时扣手续费），按可用资金微调买单避免虚假负现金
            if buy_indices:
                if max_lev_f <= 1.0 + 1e-12:
                    total_buy = 0.0
                    for j in buy_indices:
                        total_buy += deltas[j]
                    avail_cash = cash + ((s_sh * s_tr * (1.0 - fee_rate)) if s_sh > 0.0 else 0.0)
                    need_cash = total_buy * (1.0 + fee_rate)
                    scale = min(1.0, max(0.0, avail_cash) / need_cash) if need_cash > 0.0 else 1.0
                else:
                    scale = 1.0

                for j in buy_indices:
                    buy_amt = deltas[j] * scale
                    if buy_amt <= 1e-12:
                        continue
                    fee = buy_amt * fee_rate
                    cash -= buy_amt + fee
                    cum_fees += fee
                    shares[j] += buy_amt / px_tr[j]
                    if record_trades:
                        trades.append({"date": day_strs[i], "asset": assets[j], "side": "BUY", "notional_pct": round(buy_amt / max(eq_trade, 1e-9) * 100.0, 1)})

            risk_after = 0.0
            for j in range(n_assets):
                risk_after += shares[j] * px_tr[j]
        else:
            risk_after = risk_mv_tr

        # 闲置资金扫入现金 ETF（绝不一边持现金 ETF 一边付融资息）
        shy_target = max(0.0, eq_trade - risk_after)
        cur_shy = (s_sh * s_tr) if s_sh > 0.0 else 0.0

        if shy_target <= 1e-12 and s_sh > 0.0:
            fee_s = cur_shy * fee_rate
            cash += cur_shy - fee_s
            cum_fees += fee_s
            s_sh = 0.0
        elif cash < -1e-12 and s_sh > 0.0 and s_tr > 0.0:
            sell_to_zero = -cash / max(1.0 - fee_rate, 1e-9)
            sell_to_target = max(0.0, cur_shy - shy_target) if (risk_traded or abs(shy_target - cur_shy) > 0.02 * max(eq_trade, 1e-9)) else 0.0
            sell_s = min(cur_shy, max(sell_to_zero, sell_to_target))
            if sell_s > 1e-12:
                fee_s = sell_s * fee_rate
                cash += sell_s - fee_s
                cum_fees += fee_s
                s_sh = 0.0 if sell_s >= cur_shy - 1e-12 else max(0.0, s_sh - sell_s / s_tr)
        elif shy_target > 1e-12 and s_tr > 0.0 and (
            risk_traded
            or (s_sh == 0.0 and shy_target > 0.02 * max(eq_trade, 1e-9))
            or abs(shy_target - cur_shy) > 0.02 * max(eq_trade, 1e-9)
        ):
            delta_s = shy_target - cur_shy
            if delta_s > 1e-12:
                buy_s = min(delta_s, max(0.0, cash / (1.0 + fee_rate)))
                if buy_s > 1e-12:
                    fee_s = buy_s * fee_rate
                    cash -= buy_s + fee_s
                    cum_fees += fee_s
                    s_sh += buy_s / s_tr
            elif delta_s < -1e-12:
                sell_s = min(-delta_s, cur_shy)
                if sell_s > 1e-12:
                    fee_s = sell_s * fee_rate
                    cash += sell_s - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0 if sell_s >= cur_shy - 1e-12 else max(0.0, s_sh - sell_s / s_tr)

        if abs(cash) < 1e-12:
            cash = 0.0
        borrowed = -cash if cash < 0.0 else 0.0

        if borrowed > 0.0:
            px_lo = low_rows[i]
            mv_low = (s_sh * sl_list[i]) if s_sh > 0.0 else 0.0
            for j in range(n_assets):
                mv_low += shares[j] * px_lo[j]
            eq_low = cash + mv_low
            if mv_low > 0.0:
                mr = eq_low / mv_low
                if mr < maint_margin_frac:
                    mc25.append(day_strs[i])
                    mc25_idx.append(i)
                if mr < 0.30:
                    mc30.append(day_strs[i])
                    mc30_idx.append(i)

            interest = borrowed * daily_rate * gaps[i]
            cash -= interest
            cum_interest += interest

        px_cl = close_rows[i]
        mv_close = (s_sh * sc_list[i]) if s_sh > 0.0 else 0.0
        for j in range(n_assets):
            mv_close += shares[j] * px_cl[j]
        eq_close = cash + mv_close
        eq_vals[i] = eq_close
        if eq_close > 0.0:
            gross_sum += mv_close / eq_close
            if borrowed > 0.0:
                br = borrowed / eq_close
                borrowed_sum += br
                if br > max_borrowed_ratio:
                    max_borrowed_ratio = br
        prev_eq = eq_close
        if eq_close > prev_peak:
            prev_peak = eq_close

    eq_arr = np.asarray(eq_vals, dtype=float)
    eq_s = pd.Series(eq_arr, index=cal, name="equity")
    out: dict[str, Any] = {
        "equity": eq_s,
        "equity_arr": eq_arr,
        "rebal_days": rebal_days,
        "rebal_per_year": round(rebal_days / max((cal[-1] - cal[0]).days / 365.25, 1e-9), 1),
        "avg_gross_expo": round(gross_sum / n_days, 2),
        "avg_borrowed_ratio": round(borrowed_sum / n_days, 2),
        "max_borrowed_ratio": round(max_borrowed_ratio, 2),
        "cum_interest": round(cum_interest, 3),
        "cum_fees": round(cum_fees, 3),
        "margin_calls_25": mc25,
        "margin_calls_30": mc30,
        "mc25_idx": mc25_idx,
        "mc30_idx": mc30_idx,
    }
    if record_trades:
        out["trades"] = trades
    return out


SPLIT_KEYS = (
    "2007-24Pre",
    "2007-18Train",
    "2019-24Val",
    "2025-26Hold",
    "2007+All",
    "2014+WF",
    "2021+",
    "2026-YTD",
    "2026-04-30+",
    "2026-05-01+",
)


def precompute_window_bounds(cal: pd.DatetimeIndex) -> dict[str, tuple[int, int, int]]:
    """预计算评估窗口及 Walk-Forward 年份在公共日历中的切片区间与日历天数。"""
    wins: dict[str, tuple[str, str | None]] = {
        "2007-24Pre": ("2007-01-01", "2024-12-31"),
        "2007-18Train": ("2007-01-01", "2018-12-31"),
        "2019-24Val": ("2019-01-01", "2024-12-31"),
        "2025-26Hold": ("2025-01-01", None),
        "2007+All": ("2007-01-01", None),
        "2014+WF": ("2014-01-01", None),
        "2021+": ("2021-01-01", None),
        "2026-YTD": ("2026-01-01", "2026-12-04"),
        "2026-04-30+": ("2026-04-30", "2026-12-04"),
        "2026-05-01+": ("2026-05-01", "2026-12-04"),
    }
    for yr in range(2014, 2027):
        wins[f"wf_train_{yr}"] = ("2007-01-01", f"{yr - 1}-12-31")
        wins[f"wf_test_{yr}"] = (f"{yr}-01-01", f"{yr}-12-31")

    bounds: dict[str, tuple[int, int, int]] = {}
    for k, (st, ed) in wins.items():
        i0 = int(cal.searchsorted(pd.Timestamp(st), side="left"))
        i1 = int(cal.searchsorted(pd.Timestamp(ed), side="right")) if ed is not None else len(cal)
        cal_days = max((cal[i1 - 1] - cal[i0]).days, 1) if i1 - i0 >= 2 else 1
        bounds[k] = (i0, i1, cal_days)
    return bounds


def fast_period_metrics(
    eq_arr: np.ndarray,
    i0: int,
    i1: int,
    cal_days: int,
    *,
    with_sharpe: bool = True,
) -> dict[str, Any]:
    """基于 NumPy 切片的快速指标计算，与 period_metrics 严格保持一致。"""
    if i1 - i0 < 2:
        return {"total_ret_pct": None, "cagr_pct": None, "mdd_pct": None, "calmar": None, "sharpe": None}
    sub = eq_arr[i0:i1]
    base = float(sub[0])
    if not np.isfinite(base) or base <= 0.0:
        return {"total_ret_pct": None, "cagr_pct": None, "mdd_pct": None, "calmar": None, "sharpe": None}
    norm = sub / base
    end_val = float(norm[-1])
    years = cal_days / 365.25
    total_ret = end_val - 1.0
    cagr = end_val ** (1.0 / years) - 1.0 if end_val > 0.0 else -1.0
    peaks = np.maximum.accumulate(norm)
    mdd = float(np.max(1.0 - norm / peaks))
    sharpe = None
    if with_sharpe and len(norm) >= 3:
        rets = norm[1:] / norm[:-1] - 1.0
        std = float(np.std(rets, ddof=1))
        if std > 0.0:
            sharpe = float(np.mean(rets) / std * np.sqrt(252.0))
    return {
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(cagr / mdd, 2) if mdd > 0.0 else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
    }


def fast_eval_splits(
    eq_arr: np.ndarray,
    mc25_idx: list[int],
    mc30_idx: list[int],
    bounds: dict[str, tuple[int, int, int]],
) -> dict[str, Any]:
    """用预计算边界索引快速评估三段切分与近期窗口表现。"""
    res = {k: fast_period_metrics(eq_arr, *bounds[k], with_sharpe=True) for k in SPLIT_KEYS}
    res["mc25_total"] = len(mc25_idx)
    res["mc30_total"] = len(mc30_idx)
    p0, p1, _ = bounds["2007-24Pre"]
    res["mc25_pre25"] = sum(1 for idx in mc25_idx if p0 <= idx < p1)
    return res


def top_drawdown_episodes(
    eq: pd.Series,
    start: str = "2007-01-01",
    top_n: int = 4,
) -> list[dict[str, Any]]:
    """提取指定起点之后互不重叠的 Top-N 峰值到谷底回撤区间。"""
    s = eq[eq.index >= pd.Timestamp(start)].dropna()
    if len(s) < 2:
        return []
    episodes: list[dict[str, Any]] = []
    cur_dd = 1.0 - s / s.cummax()
    for _ in range(top_n):
        t_idx = cur_dd.idxmax()
        val = float(cur_dd.loc[t_idx])
        if val <= 1e-6:
            break
        p_idx = s.loc[:t_idx].idxmax()
        rec = s.loc[t_idx:]
        rec_hit = rec[rec >= s.loc[p_idx]]
        end_idx = rec_hit.index[0] if len(rec_hit) else s.index[-1]
        episodes.append({
            "mdd_pct": round(val * 100.0, 2),
            "peak_date": str(p_idx.date()),
            "trough_date": str(t_idx.date()),
            "recovery_date": str(rec_hit.index[0].date()) if len(rec_hit) else None,
        })
        cur_dd.loc[p_idx:end_idx] = 0.0
    return episodes


def eval_splits(eq: pd.Series, mc25: list[str], mc30: list[str]) -> dict[str, Any]:
    """计算严格三段切分 + 近期基准窗表现。"""
    wins = {
        "2007-24Pre": ("2007-01-01", "2024-12-31"),
        "2007-18Train": ("2007-01-01", "2018-12-31"),
        "2019-24Val": ("2019-01-01", "2024-12-31"),
        "2025-26Hold": ("2025-01-01", None),
        "2007+All": ("2007-01-01", None),
        "2014+WF": ("2014-01-01", None),
        "2021+": ("2021-01-01", None),
        "2026-YTD": ("2026-01-01", "2026-12-04"),
        "2026-04-30+": ("2026-04-30", "2026-12-04"),
        "2026-05-01+": ("2026-05-01", "2026-12-04"),
    }
    res = {k: period_metrics(eq, st, ed) for k, (st, ed) in wins.items()}
    res["mc25_total"] = len(mc25)
    res["mc30_total"] = len(mc30)
    res["mc25_pre25"] = sum(1 for d in mc25 if "2007-01-01" <= d <= "2024-12-31")
    return res


def _build_macro_brakes(
    qqq_idx: pd.DatetimeIndex,
    dgs_t1: pd.Series,
    dgs10_t1: pd.Series | None,
    vix_ts: pd.Series,
) -> dict[str | None, pd.Series]:
    """构造 20 年全覆盖无前视宏观风控刹车信号。"""
    d60 = (dgs_t1 - dgs_t1.shift(60)) * 100.0 > 55.0
    d105 = (dgs_t1 - dgs_t1.shift(105)) * 100.0 > 55.0
    vts_105 = (vix_ts.reindex(qqq_idx) > 1.05).fillna(False)
    vts_100 = (vix_ts.reindex(qqq_idx) > 1.00).fillna(False)
    brakes: dict[str | None, pd.Series] = {
        None: pd.Series(False, index=qqq_idx),
        "dgs60>55_or": d60.fillna(False),
        "dgs105>55_or": d105.fillna(False),
        "dgs60>55_or+vixTS>1.05": (d60.fillna(False) | vts_105),
        "dgs60>55_or+vixTS>1.00": (d60.fillna(False) | vts_100),
        "dgs105>55_or+vixTS>1.00": (d105.fillna(False) | vts_100),
    }
    if dgs10_t1 is not None:
        d10_60 = ((dgs10_t1 - dgs10_t1.shift(60)) * 100.0 > 55.0).fillna(False)
        brakes["dgs10_60>55_or"] = d10_60
        brakes["dgs60>55_or+dgs10_60>55"] = d60.fillna(False) | d10_60
    return brakes


def build_family_weights(
    family: str,
    params: dict[str, Any],
    pre: dict[str, Any],
    *,
    shift_one: bool = True,
    max_gross_lev: float = 2.0,
) -> pd.DataFrame:
    """根据预计算信号字典构造指定模型族的目标权重 DataFrame。"""
    idx = pre["index"]

    if family == "F1_QQQ_Enhanced":
        rv = pre["vols"]["QQQ"][params["vol_kind"]]
        sma_off = pre["qqq_off"][params["sma_buf"]]
        sma_na = pre["qqq_sma_na"]
        raw = np.where((~sma_na) & (rv > 0), params["target_vol"] / np.where(rv > 0, rv, 1.0), 0.0)
        base = np.clip(raw, 0.0, float(max_gross_lev))
        w = np.where(sma_off, base * params["off_mult"], base)
        brake = pre["brakes"][params["macro"]].to_numpy(dtype=bool)
        w = np.where(brake, 0.0, w)
        df = pd.DataFrame({"QQQ": w}, index=idx)

    elif family == "F2_QQQ_GLD_Upgraded":
        vk = params.get("vol_kind", "rv12")
        rv_q = pre["vols"]["QQQ"][vk]
        sma_off = pre["qqq_off"][params["sma_buf"]]
        sma_na = pre["qqq_sma_na"]
        raw_q = np.where((~sma_na) & (rv_q > 0), params["qqq_tv"] / np.where(rv_q > 0, rv_q, 1.0), 0.0)
        base_q = np.clip(raw_q, 0.0, float(max_gross_lev))
        wq = np.where(sma_off, base_q * params["off_mult"], base_q)
        brake = pre["brakes"][params["qqq_macro"]].to_numpy(dtype=bool)
        wq = np.where(brake, 0.0, wq)

        gld_sig = pre["gld_sig"][params["gld_rule"]].to_numpy(dtype=float)
        g_kind, g_val = params["gld_spec"]
        if g_kind == "fixed":
            wg = g_val * gld_sig
        else:
            rv_g = pre["vols"]["GLD"]["rv20"]
            wg_raw = np.where(rv_g > 0, g_val / np.where(rv_g > 0, rv_g, 1.0), 0.0)
            wg = np.clip(wg_raw, 0.0, 1.0) * gld_sig

        if params["rotate_gld"]:
            # QQQ 退潮（< 0.5x）时，把闲置风险预算适度轮动给黄金（最多 1.2x）
            boost = np.where(wq < 0.5, np.minimum(1.2, np.maximum(0.0, float(max_gross_lev) - wq) * 0.6) * gld_sig, wg)
            wg = np.maximum(wg, boost)

        tot = wq + wg
        over = tot > float(max_gross_lev)
        if np.any(over):
            scale = float(max_gross_lev) / tot[over]
            wq = wq.copy()
            wg = wg.copy()
            wq[over] *= scale
            wg[over] *= scale
        df = pd.DataFrame({"QQQ": wq, "GLD": wg}, index=idx)

    elif family == "F2C_QQQ_GLD_Cov":
        rv_q = pre["vols"]["QQQ"][params["vol_kind"]]
        rv_g = pre["vols"]["GLD"]["rv20"]
        sma_off = pre["qqq_off"][params["sma_buf"]]
        sma_na = pre["qqq_sma_na"]
        brake = pre["brakes"][params["qqq_macro"]].to_numpy(dtype=bool)
        qs = np.where(sma_na | brake, 0.0, np.where(sma_off, params["off_mult"], 1.0))
        gs = pre["gld_sig"]["v5"].to_numpy(dtype=float)

        cov = pre["cov_qg"]
        cov_qq, cov_gg, cov_qg = cov["qq"], cov["gg"], cov["qg"]
        q_sh = float(params["q_share"])
        ptv = float(params["port_tv"])
        gld_cap = float(params.get("gld_cap", 1.0))

        if params["cov_mode"] == "conviction":
            rq_raw = np.where(rv_q > 0, q_sh * qs / np.where(rv_q > 0, rv_q, 1.0), 0.0)
            rg_raw = np.where(rv_g > 0, (1.0 - q_sh) * gs / np.where(rv_g > 0, rv_g, 1.0), 0.0)
            pvar = rq_raw ** 2 * cov_qq + rg_raw ** 2 * cov_gg + 2.0 * rq_raw * rg_raw * cov_qg
            pvol = np.sqrt(np.maximum(pvar, 0.0))
            eff_tv = ptv * np.maximum(qs, gs)
            sc = np.where(pvol > 1e-6, eff_tv / np.where(pvol > 1e-6, pvol, 1.0), 0.0)
            wq = np.clip(rq_raw * sc, 0.0, float(max_gross_lev))
            wg = np.clip(rg_raw * sc, 0.0, gld_cap)
        elif params["cov_mode"] == "static":
            rq_full = np.where(rv_q > 0, q_sh / np.where(rv_q > 0, rv_q, 1.0), 0.0)
            rg_full = np.where(rv_g > 0, (1.0 - q_sh) / np.where(rv_g > 0, rv_g, 1.0), 0.0)
            pvar = rq_full ** 2 * cov_qq + rg_full ** 2 * cov_gg + 2.0 * rq_full * rg_full * cov_qg
            pvol = np.sqrt(np.maximum(pvar, 0.0))
            sc = np.where(pvol > 1e-6, ptv / np.where(pvol > 1e-6, pvol, 1.0), 0.0)
            wq = np.clip(rq_full * sc * qs, 0.0, float(max_gross_lev))
            wg = np.clip(rg_full * sc * gs, 0.0, gld_cap)
        else:
            raise ValueError(f"unknown cov_mode: {params['cov_mode']}")

        tot = wq + wg
        over = tot > float(max_gross_lev)
        if np.any(over):
            scale = float(max_gross_lev) / tot[over]
            wq = wq.copy()
            wg = wg.copy()
            wq[over] *= scale
            wg[over] *= scale
        df = pd.DataFrame({"QQQ": wq, "GLD": wg}, index=idx)

    elif family == "F3A_MultiAsset_RiskBudget":
        alt = params["alt"]
        assets = ["QQQ", "GLD", "TLT", alt]
        q_on = ~pre["qqq_off"][params.get("sma_buf", 0.0)]
        brake = pre["brakes"][params["qqq_macro"]].to_numpy(dtype=bool)
        q_tr = np.where(q_on & (~brake), 1.0, 0.0)

        trends = {
            "QQQ": q_tr,
            "GLD": pre["gld_sig"]["v5"].to_numpy(dtype=float),
            "TLT": pre["trends"]["TLT"]["sma200"].to_numpy(dtype=float),
            alt: pre["trends"][alt]["dual"].to_numpy(dtype=float),
        }
        tilts = {"QQQ": params["qqq_tilt"], "GLD": 1.0, "TLT": 1.0, alt: 1.0}
        raw_cols = {}
        for a in assets:
            rv_a = pre["vols"][a]["rv20"]
            inv_v = np.where(rv_a > 0, (params["port_tv"] / 4.0) * tilts[a] / np.where(rv_a > 0, rv_a, 1.0), 0.0)
            raw_cols[a] = np.clip(inv_v * trends[a], 0.0, 1.5 if a == "QQQ" else 0.8)
        mat = np.column_stack([raw_cols[a] for a in assets])
        s = mat.sum(axis=1)
        over = s > float(max_gross_lev)
        if np.any(over):
            mat[over] *= float(max_gross_lev) / s[over, None]
        df = pd.DataFrame(mat, index=idx, columns=assets)

    elif family == "F3B_Regime_Rotation":
        alt = params["alt"]
        assets = ["QQQ", "GLD", "TLT", alt]
        rv_q = pre["vols"]["QQQ"]["rv12"]
        q_on = (~pre["qqq_off"][0.03]) & (~pre["brakes"][params["qqq_macro"]].to_numpy(dtype=bool)) & (~pre["qqq_sma_na"])
        wq = np.where(q_on & (rv_q > 0), params["qqq_tv"] / np.where(rv_q > 0, rv_q, 1.0), 0.0)
        wq = np.clip(wq, 0.0, float(max_gross_lev))

        # 次级/防御资产按逆波动率权重分配
        defs = ["GLD", "TLT", alt]
        def_tr = {
            "GLD": pre["gld_sig"]["v5"].to_numpy(dtype=float),
            "TLT": pre["trends"]["TLT"]["dual"].to_numpy(dtype=float),
            alt: pre["trends"][alt]["dual"].to_numpy(dtype=float),
        }
        inv_vols = {}
        for a in defs:
            rv_a = pre["vols"][a]["rv20"]
            inv_vols[a] = np.where(rv_a > 0, def_tr[a] / np.where(rv_a > 0, rv_a, 1.0), 0.0)
        inv_sum = inv_vols["GLD"] + inv_vols["TLT"] + inv_vols[alt]

        sec_budget = np.where(q_on, np.minimum(params["sec_cap"], np.maximum(0.0, float(max_gross_lev) - wq)), params["def_cap"])
        # 每个防御腿单独上限 0.9x，防止单品种低波集中过度
        def_cols = {}
        for a in defs:
            share = np.where(inv_sum > 0, inv_vols[a] / np.where(inv_sum > 0, inv_sum, 1.0), 0.0)
            def_cols[a] = np.clip(sec_budget * share, 0.0, 0.9)

        mat = np.column_stack([wq, def_cols["GLD"], def_cols["TLT"], def_cols[alt]])
        s = mat.sum(axis=1)
        over = s > float(max_gross_lev)
        if np.any(over):
            mat[over] *= float(max_gross_lev) / s[over, None]
        df = pd.DataFrame(mat, index=idx, columns=assets)
    else:
        raise ValueError(f"unknown family: {family}")

    return df.shift(1).fillna(0.0) if shift_one else df.fillna(0.0)


def _format_label(family: str, params: dict[str, Any]) -> str:
    if family == "F1_QQQ_Enhanced":
        dd_s = f"_dd{int(params['dd_throttle'][0]*100)}x{params['dd_throttle'][1]}" if params.get("dd_throttle") else ""
        return (
            f"F1:{params['vol_kind']}@{params['target_vol']}_buf{int(params['sma_buf']*100)}_"
            f"off{params['off_mult']}_{params['macro'] or 'noMac'}_b{int(params['band_pp']*100)}{dd_s}"
        )
    if family == "F2_QQQ_GLD_Upgraded":
        gk, gv = params["gld_spec"]
        vk = params.get("vol_kind", "rv12")
        return (
            f"F2:{vk}@q{params['qqq_tv']}_g({gk}:{gv},{params['gld_rule']})_rot{int(params['rotate_gld'])}_"
            f"off{params['off_mult']}_{params['qqq_macro'] or 'noMac'}_b{int(params['band_pp']*100)}"
        )
    if family == "F2C_QQQ_GLD_Cov":
        return (
            f"F2C:{params['cov_mode'][:4]}_{params['vol_kind']}_q{int(params['q_share']*100)}_ptv{params['port_tv']}_"
            f"off{params['off_mult']}_{params['qqq_macro'] or 'noMac'}_b{int(params['band_pp']*100)}"
        )
    if family == "F3A_MultiAsset_RiskBudget":
        return f"F3A:{params['alt']}_ptv{params['port_tv']}_qtilt{params['qqq_tilt']}_{params['qqq_macro'] or 'noMac'}_b{int(params['band_pp']*100)}"
    if family == "F3B_Regime_Rotation":
        return f"F3B:{params['alt']}_qtv{params['qqq_tv']}_sec{params['sec_cap']}_def{params['def_cap']}_{params['qqq_macro'] or 'noMac'}_b{int(params['band_pp']*100)}"
    return family


def _run_walk_forward(
    subset_records: list[dict[str, Any]],
    eq_arr_list: list[np.ndarray],
    mc25_idx_list: list[list[int]],
    win_bounds: dict[str, tuple[int, int, int]],
    common_idx: pd.DatetimeIndex,
) -> dict[str, Any]:
    """扩展窗口 Walk-Forward (2014-2026)：每年重选 MDD<=28%（留 2pp 缓冲）且 MC25=0 的最高 CAGR 候选。"""
    if not subset_records:
        empty_eq = pd.Series(dtype=float)
        return {"splits": eval_splits(empty_eq, [], []), "yearly_picks": []}

    label_by_idx = {r["idx"]: r["label"] for r in subset_records}
    default_idx = subset_records[0]["idx"]
    wf_rets_by_yr: list[pd.Series] = []
    wf_picks: list[dict[str, Any]] = []

    for yr in range(2014, 2027):
        t0_i, t1_i, t_days = win_bounds[f"wf_train_{yr}"]
        best_i = None
        best_cagr = -999.0
        fallback_i = None
        fallback_cagr = -999.0
        for r in subset_records:
            i = r["idx"]
            if any(t0_i <= d_i < t1_i for d_i in mc25_idx_list[i]):
                continue
            m = fast_period_metrics(eq_arr_list[i], t0_i, t1_i, t_days, with_sharpe=False)
            cagr = m["cagr_pct"] if m["cagr_pct"] is not None else -999.0
            mdd = m["mdd_pct"] if m["mdd_pct"] is not None else 999.0
            if mdd <= 28.0 and cagr > best_cagr:
                best_cagr, best_i = cagr, i
            if mdd <= 30.0 and cagr > fallback_cagr:
                fallback_cagr, fallback_i = cagr, i

        pick_i = best_i if best_i is not None else (fallback_i if fallback_i is not None else default_idx)
        pick_cagr = best_cagr if best_i is not None else fallback_cagr
        s0, s1, _ = win_bounds[f"wf_test_{yr}"]
        if s1 > s0:
            arr = eq_arr_list[pick_i]
            yr_vals = (arr[s0:s1] / arr[s0 - 1 : s1 - 1] - 1.0) if s0 > 0 else np.concatenate(([0.0], arr[1:s1] / arr[: s1 - 1] - 1.0))
            wf_rets_by_yr.append(pd.Series(yr_vals, index=common_idx[s0:s1]))
            wf_picks.append({"year": yr, "picked": label_by_idx[pick_i], "train_cagr": round(pick_cagr, 2)})

    wf_eq = (1.0 + pd.concat(wf_rets_by_yr).sort_index()).cumprod()
    return {"splits": eval_splits(wf_eq, [], []), "yearly_picks": wf_picks}


def run_optimization(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    asset_names = ("QQQ", "GLD", "TLT", "XLE", "DBC")
    dfs = {n: load_tr_daily(data_dir / f"{n}-1d-tr.feather") for n in asset_names}
    shy = load_tr_daily(data_dir / "SHY-1d-tr.feather")
    bil = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    vix = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")

    # 统一公共交易日（DBC 从 2006-02-06 开始，SMA200 在 2006-11 就已预热完）
    common_idx = shy.index
    for d in dfs.values():
        common_idx = common_idx.intersection(d.index)
    common_idx = common_idx.sort_values()

    dfs = {n: dfs[n].reindex(common_idx) for n in asset_names}
    shy = shy.reindex(common_idx)
    bil = bil.reindex(common_idx)

    dgs_t1 = load_dgs2_t1(data_dir / "DGS2.csv", common_idx)
    dgs10_path = data_dir / "DGS10.csv"
    dgs10_t1 = load_fred_t1(dgs10_path, common_idx) if dgs10_path.exists() else None
    vix_ts = (vix["close"] / vix3m["close"]).reindex(common_idx).ffill()
    sim_prices = precompute_sim_prices(dfs, shy, cal=common_idx)
    win_bounds = precompute_window_bounds(common_idx)

    # 严格基于日线收盘价计算 20 日协方差矩阵（后续统一 shift(1) 确保零前视）
    rq_ret = dfs["QQQ"]["tr_close"].pct_change().fillna(0.0)
    rg_ret = dfs["GLD"]["tr_close"].pct_change().fillna(0.0)

    # 预计算全家族共享信号、波动率与协方差，提速搜索
    pre: dict[str, Any] = {
        "index": common_idx,
        "qqq_sma_na": dfs["QQQ"]["tr_close"].rolling(200).mean().isna().to_numpy(dtype=bool),
        "qqq_off": {buf: _sma200_hysteresis_off(dfs["QQQ"]["tr_close"], buf) for buf in (0.0, 0.03)},
        "vols": {
            "QQQ": {vk: compute_vol(dfs["QQQ"]["tr_close"], vk).to_numpy(dtype=float) for vk in ("rv12", "rv20", "dv20")},
            "GLD": {"rv20": compute_vol(dfs["GLD"]["tr_close"], "rv20").to_numpy(dtype=float)},
            "TLT": {"rv20": compute_vol(dfs["TLT"]["tr_close"], "rv20").to_numpy(dtype=float)},
            "XLE": {"rv20": compute_vol(dfs["XLE"]["tr_close"], "rv20").to_numpy(dtype=float)},
            "DBC": {"rv20": compute_vol(dfs["DBC"]["tr_close"], "rv20").to_numpy(dtype=float)},
        },
        "cov_qg": {
            "qq": np.nan_to_num((rq_ret.rolling(20).var(ddof=1) * 252.0).to_numpy(dtype=float)),
            "gg": np.nan_to_num((rg_ret.rolling(20).var(ddof=1) * 252.0).to_numpy(dtype=float)),
            "qg": np.nan_to_num((rq_ret.rolling(20).cov(rg_ret, ddof=1) * 252.0).to_numpy(dtype=float)),
        },
        "gld_sig": {
            "v5": vote_target(dfs["GLD"]["tr_close"]),
            "sma200": signal_target(dfs["GLD"]["tr_close"], "sma200"),
        },
        "trends": {
            "TLT": {"sma200": signal_target(dfs["TLT"]["tr_close"], "sma200"), "dual": dual_speed_trend(dfs["TLT"]["tr_close"])},
            "XLE": {"sma200": signal_target(dfs["XLE"]["tr_close"], "sma200"), "dual": dual_speed_trend(dfs["XLE"]["tr_close"])},
            "DBC": {"sma200": signal_target(dfs["DBC"]["tr_close"], "sma200"), "dual": dual_speed_trend(dfs["DBC"]["tr_close"])},
        },
        "brakes": _build_macro_brakes(common_idx, dgs_t1, dgs10_t1, vix_ts),
    }

    # 0. 对照基准（使用与研究一致的公共时间轴，且 2007+ 起点严格相同）
    baselines: list[dict[str, Any]] = []
    okx = run_okx_benchmark(dfs["QQQ"], dfs["GLD"])
    baselines.append({"name": "Current OKX Perp: QQQ1.5+GLD0.6 (5.2%/9.6%, 8bp)", "splits": eval_splits(okx["equity"], [], [])})

    v_q = signal_target(dfs["QQQ"]["tr_close"], "sma200").shift(1).fillna(0.0)
    v_g = vote_target(dfs["GLD"]["tr_close"]).shift(1).fillna(0.0)
    us21 = simulate_us_etf_basket(
        {"QQQ": dfs["QQQ"], "GLD": dfs["GLD"]}, {"QQQ": v_q, "GLD": v_g}, shy,
        {"QQQ": 0.7143, "GLD": 0.2857}, multiplier=2.1, fee_bps=5.0, margin_rate_series=0.04,
    )
    baselines.append({"name": "Current Basket on US ETF @4%: QQQ1.5+GLD0.6+SHY", "splits": eval_splits(us21["equity"], us21["margin_calls_25"], us21["margin_calls_30"])})

    us15 = simulate_us_etf_basket(
        {"QQQ": dfs["QQQ"], "GLD": dfs["GLD"]}, {"QQQ": v_q, "GLD": v_g}, shy,
        {"QQQ": 0.7, "GLD": 0.3}, multiplier=1.5, fee_bps=5.0, margin_rate_series=0.04,
    )
    baselines.append({"name": "Current Basket 1.5x on US ETF @4%: QQQ1.05+GLD0.45+SHY", "splits": eval_splits(us15["equity"], us15["margin_calls_25"], us15["margin_calls_30"])})

    qqq_bh = dfs["QQQ"]["tr_close"] / dfs["QQQ"]["tr_close"].iloc[0]
    baselines.append({"name": "QQQ 1x Buy & Hold (Total Return)", "splits": eval_splits(qqq_bh, [], [])})

    # 1. 构造 4 个家族的候选网格（Pass 2 聚焦 F1 / F2 / F2C_Cov / F3A 对照组）
    specs: list[tuple[str, dict[str, Any]]] = []
    macros_f1 = [
        m
        for m in (None, "dgs60>55_or", "dgs105>55_or", "dgs60>55_or+vixTS>1.00", "dgs105>55_or+vixTS>1.00", "dgs10_60>55_or")
        if m in pre["brakes"]
    ]
    for tv in (0.18, 0.22, 0.25, 0.28):
        for vk in ("rv12", "rv20", "dv20"):
            for off in (0.0, 0.5):
                for mac in macros_f1:
                    for bpp in (0.15, 0.325):
                        specs.append(("F1_QQQ_Enhanced", {"target_vol": tv, "vol_kind": vk, "sma_buf": 0.03, "off_mult": off, "macro": mac, "band_pp": bpp, "dd_throttle": None}))

    macros_f2 = (None, "dgs60>55_or", "dgs105>55_or", "dgs60>55_or+vixTS>1.00", "dgs105>55_or+vixTS>1.00")
    for vk in ("rv12", "rv20", "dv20"):
        for qtv in (0.18, 0.22, 0.26, 0.30):
            for gsp in (("fixed", 0.5), ("rv20", 0.10), ("rv20", 0.14)):
                for off in (0.0, 0.5):
                    for mac in macros_f2:
                        for bpp in (0.15, 0.25):
                            specs.append(("F2_QQQ_GLD_Upgraded", {"vol_kind": vk, "qqq_tv": qtv, "gld_spec": gsp, "gld_rule": "v5", "sma_buf": 0.03, "off_mult": off, "qqq_macro": mac, "band_pp": bpp, "rotate_gld": False}))

    macros_f2c = ("dgs60>55_or", "dgs105>55_or", "dgs60>55_or+vixTS>1.00", "dgs105>55_or+vixTS>1.00")
    for vk in ("rv12", "rv20"):
        for q_sh in (0.65, 0.70, 0.75):
            for ptv in (0.20, 0.22, 0.24, 0.26, 0.28):
                for off in (0.0, 0.5):
                    for mac in macros_f2c:
                        for bpp in (0.15, 0.25):
                            specs.append(("F2C_QQQ_GLD_Cov", {"cov_mode": "conviction", "vol_kind": vk, "q_share": q_sh, "port_tv": ptv, "sma_buf": 0.03, "off_mult": off, "qqq_macro": mac, "band_pp": bpp, "gld_cap": 1.0}))

    for q_sh in (0.65, 0.70, 0.75):
        for ptv in (0.26, 0.30, 0.34, 0.38):
            for mac in macros_f2c:
                for bpp in (0.15, 0.25):
                    specs.append(("F2C_QQQ_GLD_Cov", {"cov_mode": "static", "vol_kind": "rv20", "q_share": q_sh, "port_tv": ptv, "sma_buf": 0.03, "off_mult": 0.5, "qqq_macro": mac, "band_pp": bpp, "gld_cap": 1.0}))

    for ptv in (0.20, 0.24, 0.28):
        for qt in (1.5, 2.0):
            for mac in (None, "dgs60>55_or", "dgs105>55_or", "dgs105>55_or+vixTS>1.00"):
                specs.append(("F3A_MultiAsset_RiskBudget", {"alt": "XLE", "port_tv": ptv, "qqq_tilt": qt, "qqq_macro": mac, "band_pp": 0.20}))

    records: list[dict[str, Any]] = []
    eq_arr_list: list[np.ndarray] = []
    mc25_idx_list: list[list[int]] = []

    for idx, (fam, params) in enumerate(specs):
        w_df = build_family_weights(fam, params, pre, shift_one=True, max_gross_lev=2.0)
        sub_dfs = {c: dfs[c] for c in w_df.columns}
        sim = simulate_multi_asset_etf(
            sub_dfs, shy, w_df,
            max_gross_lev=2.0, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=0.04,
            dd_throttle=params.get("dd_throttle"), pre_prices=sim_prices,
        )
        sp = fast_eval_splits(sim["equity_arr"], sim["mc25_idx"], sim["mc30_idx"], win_bounds)
        eq_arr_list.append(sim["equity_arr"])
        mc25_idx_list.append(sim["mc25_idx"])
        records.append({
            "idx": idx,
            "family": fam,
            "label": _format_label(fam, params),
            "params": params,
            "splits": sp,
            "rebal_per_year": sim["rebal_per_year"],
            "avg_gross_expo": sim["avg_gross_expo"],
            "max_borrowed_ratio": sim["max_borrowed_ratio"],
        })

    # 对 F1 预筛选（2007-24 MDD<=35% 最高年化 Top-12）补充 dd_throttle=(0.15, 0.5) 测试
    f1_pre = [r for r in records if r["family"] == "F1_QQQ_Enhanced" and (r["splits"]["2007-24Pre"]["mdd_pct"] or 99) <= 35.0]
    f1_pre.sort(key=lambda r: r["splits"]["2007-24Pre"]["cagr_pct"] or -99, reverse=True)
    for r in f1_pre[:12]:
        p_dd = dict(r["params"], dd_throttle=(0.15, 0.5))
        w_df = build_family_weights("F1_QQQ_Enhanced", p_dd, pre, shift_one=True, max_gross_lev=2.0)
        sim = simulate_multi_asset_etf(
            {"QQQ": dfs["QQQ"]}, shy, w_df,
            max_gross_lev=2.0, band_pp=p_dd["band_pp"], fee_bps=5.0, margin_rate=0.04,
            dd_throttle=(0.15, 0.5), pre_prices=sim_prices,
        )
        sp = fast_eval_splits(sim["equity_arr"], sim["mc25_idx"], sim["mc30_idx"], win_bounds)
        new_idx = len(records)
        eq_arr_list.append(sim["equity_arr"])
        mc25_idx_list.append(sim["mc25_idx"])
        records.append({
            "idx": new_idx,
            "family": "F1_QQQ_Enhanced",
            "label": _format_label("F1_QQQ_Enhanced", p_dd),
            "params": p_dd,
            "splits": sp,
            "rebal_per_year": sim["rebal_per_year"],
            "avg_gross_expo": sim["avg_gross_expo"],
            "max_borrowed_ratio": sim["max_borrowed_ratio"],
        })

    # 2. 按家族做严格 pre-2025 筛选（MDD <= 30% on 2007-24, Train<=30%, Val<=30%, Val Calmar>=0.60, MC=0）
    families = ("F1_QQQ_Enhanced", "F2_QQQ_GLD_Upgraded", "F2C_QQQ_GLD_Cov", "F3A_MultiAsset_RiskBudget")
    family_summary: dict[str, Any] = {}
    champions: list[dict[str, Any]] = []
    tr0, tr1, _ = win_bounds["2007-18Train"]
    for fam in families:
        pool = [r for r in records if r["family"] == fam]
        qual_pre = [
            r for r in pool
            if r["splits"]["mc25_pre25"] == 0
            and (r["splits"]["mc30_total"] == 0)
            and (r["splits"]["2007-24Pre"]["mdd_pct"] or 99) <= 30.0
            and (r["splits"]["2007-18Train"]["mdd_pct"] or 99) <= 30.0
            and (r["splits"]["2019-24Val"]["mdd_pct"] or 99) <= 30.0
            and (r["splits"]["2019-24Val"]["calmar"] or 0.0) >= 0.60
        ]
        qual_pre.sort(key=lambda r: r["splits"]["2007-24Pre"]["cagr_pct"] or -99, reverse=True)
        qual_full = [r for r in qual_pre if (r["splits"]["2007+All"]["mdd_pct"] or 99) <= 30.0]

        # 纯 Train (2007-18) <= 30% MDD 的最佳 CAGR（完全盲测 Val + Holdout）
        train_pool = [
            r for r in pool
            if not any(tr0 <= d_i < tr1 for d_i in mc25_idx_list[r["idx"]])
            and (r["splits"]["2007-18Train"]["mdd_pct"] or 99) <= 30.0
        ]
        train_pool.sort(key=lambda r: r["splits"]["2007-18Train"]["cagr_pct"] or -99, reverse=True)

        top_pick = qual_full[0] if qual_full else (qual_pre[0] if qual_pre else (train_pool[0] if train_pool else pool[0]))
        if top_pick not in champions:
            champions.append(top_pick)
        if train_pool and train_pool[0] not in champions:
            champions.append(train_pool[0])

        # 邻域平台检验：统计满足 MDD <= 30% 且 2007+ CAGR >= 20% / > 17% (US@4%) / > 13% (OKX) 的数量
        all_mdd30 = [r for r in pool if (r["splits"]["2007+All"]["mdd_pct"] or 99) <= 30.0 and r["splits"]["mc25_total"] == 0]
        beat_20_mdd30 = [r for r in all_mdd30 if (r["splits"]["2007+All"]["cagr_pct"] or 0.0) >= 20.0]
        beat_us_mdd30 = [r for r in all_mdd30 if (r["splits"]["2007+All"]["cagr_pct"] or 0.0) > 17.0]
        beat_okx_mdd30 = [r for r in all_mdd30 if (r["splits"]["2007+All"]["cagr_pct"] or 0.0) > 13.0]

        family_summary[fam] = {
            "total_configs": len(pool),
            "qual_pre25_mdd30": len(qual_pre),
            "qual_full_mdd30": len(qual_full),
            "plateau_mdd30_count": len(all_mdd30),
            "plateau_beat_20_mdd30": len(beat_20_mdd30),
            "plateau_beat_us17_mdd30": len(beat_us_mdd30),
            "plateau_beat_okx13_mdd30": len(beat_okx_mdd30),
            "top3_pre25_cagr": qual_pre[:3],
            "blind_train_top1": train_pool[0] if train_pool else None,
        }

    # 3. 扩展窗口 Walk-Forward (2014-2026)：全池联合 + 分家族独立 WF
    wf_pooled = _run_walk_forward(records, eq_arr_list, mc25_idx_list, win_bounds, common_idx)
    wf_by_fam = {
        fam: _run_walk_forward(
            [r for r in records if r["family"] == fam],
            eq_arr_list, mc25_idx_list, win_bounds, common_idx,
        )
        for fam in ("F1_QQQ_Enhanced", "F2_QQQ_GLD_Upgraded", "F2C_QQQ_GLD_Cov")
    }

    # 3.5. 邮件策略法医重构对照（QQQ/SHY, rv12, SMA200_buf3, off0.5, dgs105>55bp, band32.5%）
    email_forensic: list[dict[str, Any]] = []
    forensic_specs = [
        ("EmailRecon: tv=0.55 lev=2.0x close 15:55", 0.55, 2.0, "close"),
        ("EmailRecon: tv=0.55 lev=2.0x open t+1", 0.55, 2.0, "open"),
        ("EmailRecon: tv=0.55 lev=3.0x close 15:55", 0.55, 3.0, "close"),
        ("EmailRecon: tv=0.50 lev=2.0x close 15:55", 0.50, 2.0, "close"),
    ]
    for e_name, e_tv, e_lev, e_exec in forensic_specs:
        ep = {
            "target_vol": e_tv, "vol_kind": "rv12", "sma_buf": 0.03,
            "off_mult": 0.5, "macro": "dgs105>55_or", "band_pp": 0.325, "dd_throttle": None,
        }
        ew = build_family_weights("F1_QQQ_Enhanced", ep, pre, shift_one=(e_exec == "open"), max_gross_lev=e_lev)
        esim = simulate_multi_asset_etf(
            {"QQQ": dfs["QQQ"]}, shy, ew,
            max_gross_lev=e_lev, band_pp=0.325, fee_bps=5.0, margin_rate=0.04,
            exec_mode=e_exec, pre_prices=sim_prices,
        )
        email_forensic.append({
            "name": e_name,
            "splits": fast_eval_splits(esim["equity_arr"], esim["mc25_idx"], esim["mc30_idx"], win_bounds),
        })

    # 4. Family 4 诊断：对各家族最优候选做 open vs close (15:55)、BIL(open/close)、利率、2.5x 诊断及主要回撤区
    f4_diagnostics: list[dict[str, Any]] = []
    diag_candidates: list[dict[str, Any]] = []
    for fam in families:
        fs = family_summary[fam]
        cand = fs["top3_pre25_cagr"][0] if fs["top3_pre25_cagr"] else fs["blind_train_top1"]
        if cand is not None:
            diag_candidates.append(cand)

    for cand in diag_candidates:
        fam = cand["family"]
        params = cand["params"]
        w_open = build_family_weights(fam, params, pre, shift_one=True, max_gross_lev=2.0)
        w_close = build_family_weights(fam, params, pre, shift_one=False, max_gross_lev=2.0)
        sub_dfs = {c: dfs[c] for c in w_open.columns}
        dd_t = params.get("dd_throttle")

        sim_open = simulate_multi_asset_etf(sub_dfs, shy, w_open, max_gross_lev=2.0, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=0.04, exec_mode="open", dd_throttle=dd_t, record_trades=True, pre_prices=sim_prices)
        sim_close = simulate_multi_asset_etf(sub_dfs, shy, w_close, max_gross_lev=2.0, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=0.04, exec_mode="close", dd_throttle=dd_t, pre_prices=sim_prices)
        sim_bil = simulate_multi_asset_etf(sub_dfs, bil, w_open, max_gross_lev=2.0, band_pp=params["band_pp"], fee_bps=2.0, margin_rate=0.04, exec_mode="open", dd_throttle=dd_t, pre_prices=None)
        sim_bil_close = simulate_multi_asset_etf(sub_dfs, bil, w_close, max_gross_lev=2.0, band_pp=params["band_pp"], fee_bps=2.0, margin_rate=0.04, exec_mode="close", dd_throttle=dd_t, pre_prices=None)
        sim_58 = simulate_multi_asset_etf(sub_dfs, shy, w_open, max_gross_lev=2.0, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=0.058, exec_mode="open", dd_throttle=dd_t, pre_prices=sim_prices)
        sim_75 = simulate_multi_asset_etf(sub_dfs, shy, w_open, max_gross_lev=2.0, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=0.075, exec_mode="open", dd_throttle=dd_t, pre_prices=sim_prices)

        w_25x = build_family_weights(fam, params, pre, shift_one=True, max_gross_lev=2.5)
        sim_25x = simulate_multi_asset_etf(sub_dfs, shy, w_25x, max_gross_lev=2.5, band_pp=params["band_pp"], fee_bps=5.0, margin_rate=0.04, exec_mode="open", dd_throttle=dd_t, pre_prices=sim_prices)

        trades_may = [t for t in sim_open["trades"] if t["date"] >= "2026-05-01"]
        f4_diagnostics.append({
            "label": cand["label"],
            "family": fam,
            "open_t1_4pct_5bp": fast_eval_splits(sim_open["equity_arr"], sim_open["mc25_idx"], sim_open["mc30_idx"], win_bounds),
            "close_1555_4pct_5bp": fast_eval_splits(sim_close["equity_arr"], sim_close["mc25_idx"], sim_close["mc30_idx"], win_bounds),
            "open_BIL_4pct_2bp": {
                "2008+": period_metrics(sim_bil["equity"], "2008-01-01"),
                "2021+": period_metrics(sim_bil["equity"], "2021-01-01"),
                "2026-YTD": period_metrics(sim_bil["equity"], "2026-01-01", "2026-12-04"),
                "2026-05-01+": period_metrics(sim_bil["equity"], "2026-05-01", "2026-12-04"),
            },
            "close_1555_BIL_4pct_2bp": {
                "2008+": period_metrics(sim_bil_close["equity"], "2008-01-01"),
                "2021+": period_metrics(sim_bil_close["equity"], "2021-01-01"),
                "2026-YTD": period_metrics(sim_bil_close["equity"], "2026-01-01", "2026-12-04"),
                "2026-05-01+": period_metrics(sim_bil_close["equity"], "2026-05-01", "2026-12-04"),
            },
            "rate_5.8pct_2007+": fast_period_metrics(sim_58["equity_arr"], *win_bounds["2007+All"]),
            "rate_7.5pct_2007+": fast_period_metrics(sim_75["equity_arr"], *win_bounds["2007+All"]),
            "lev_2.5x_4pct_5bp": fast_eval_splits(sim_25x["equity_arr"], sim_25x["mc25_idx"], sim_25x["mc30_idx"], win_bounds),
            "top_drawdowns": top_drawdown_episodes(sim_open["equity"], start="2007-01-01", top_n=4),
            "trades_2026_05_plus_count": len(trades_may),
            "trades_2026_05_plus_sample": trades_may[:20],
        })

    # 从 2026-05-01 表现最优且满足 MDD <= 30% 的全池候选中再抽 Top-5（明确标注为事后切片诊断）
    mdd30_all = [r for r in records if (r["splits"]["2007+All"]["mdd_pct"] or 99) <= 30.0 and r["splits"]["mc25_total"] == 0]
    mdd30_by_may = sorted(mdd30_all, key=lambda r: r["splits"]["2026-05-01+"]["total_ret_pct"] or -999, reverse=True)[:5]

    summary = {
        "runtime_seconds": round(time.time() - t0, 2),
        "data_end": str(common_idx[-1].date()),
        "total_configs_evaluated": len(records),
        "baselines": baselines,
        "email_forensic_benchmarks": email_forensic,
        "family_summary": family_summary,
        "walk_forward_mdd28_2014_2026": wf_pooled,
        "walk_forward_by_family": wf_by_fam,
        "f4_diagnostics": f4_diagnostics,
        "post_hoc_top5_may2026_within_mdd30": mdd30_by_may,
    }

    if save_json:
        out_path = data_dir / "mdd30_summary.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    return summary


def _fm(m: dict[str, Any] | None) -> str:
    if not m or m.get("cagr_pct") is None:
        return "N/A".center(17)
    return f"{m['cagr_pct']:5.1f}%/{m['mdd_pct']:4.1f}%/{m['calmar']:4.2f}"


def print_report(summary: dict[str, Any]) -> None:
    print(f"Data end: {summary['data_end']} | Configs evaluated: {summary['total_configs_evaluated']} | Runtime: {summary['runtime_seconds']}s")

    print("\n=== BASELINES (CAGR / MDD / Calmar | 2026-YTD | 26-05-01+) ===")
    hdr = f"{'Strategy':54s} {'2007+All':>17s}  {'07-18Train':>17s}  {'19-24Val':>17s}  {'25-26Hold':>17s}  {'26-YTD':>8s}  {'26-05-01+':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for b in summary["baselines"]:
        s = b["splits"]
        m5 = s["2026-05-01+"]
        ytd = s["2026-YTD"]
        s5 = f"{m5['total_ret_pct']:+5.1f}%/{m5['mdd_pct']:4.1f}%"
        sy = f"{ytd['total_ret_pct']:+6.1f}%" if ytd and ytd.get("total_ret_pct") is not None else "N/A"
        print(f"{b['name']:54s} {_fm(s['2007+All']):>17s}  {_fm(s['2007-18Train']):>17s}  {_fm(s['2019-24Val']):>17s}  {_fm(s['2025-26Hold']):>17s}  {sy:>8s}  {s5:>12s}")

    if summary.get("email_forensic_benchmarks"):
        print("\n=== EMAIL FORENSIC BENCHMARKS (QQQ/SHY rv12 dgs105>55_or buf3 off0.5 b32.5) ===")
        for e in summary["email_forensic_benchmarks"]:
            s = e["splits"]
            m5 = s["2026-05-01+"]
            ytd = s["2026-YTD"]
            s5 = f"{m5['total_ret_pct']:+5.1f}%/{m5['mdd_pct']:4.1f}%"
            sy = f"{ytd['total_ret_pct']:+6.1f}%"
            print(f"{e['name']:54s} {_fm(s['2007+All']):>17s}  {_fm(s['2007-18Train']):>17s}  {_fm(s['2019-24Val']):>17s}  {_fm(s['2025-26Hold']):>17s}  {sy:>8s}  {s5:>12s} | MC={s['mc25_total']}")

    print("\n=== FAMILY CHAMPIONS (Pre-2025 Strict Selection: MDD<=30% on 07-24, Train<=30%, Val<=30%, MC=0) ===")
    for fam, info in summary["family_summary"].items():
        print(f"\n[{fam}] total={info['total_configs']} | pre25_qual={info['qual_pre25_mdd30']} | full_qual={info['qual_full_mdd30']} | plateau(mdd30/beat20/beat17/beat13)={info['plateau_mdd30_count']}/{info['plateau_beat_20_mdd30']}/{info['plateau_beat_us17_mdd30']}/{info['plateau_beat_okx13_mdd30']}")
        for idx, r in enumerate(info["top3_pre25_cagr"], 1):
            s = r["splits"]
            m5 = s["2026-05-01+"]
            m430 = s["2026-04-30+"]
            ytd = s["2026-YTD"]
            print(f"  Pre25#{idx} {r['label']:58s} 07+ {_fm(s['2007+All'])} | Tr {_fm(s['2007-18Train'])} | Val {_fm(s['2019-24Val'])} | Hold {_fm(s['2025-26Hold'])} | YTD {ytd['total_ret_pct']:+5.1f}% | 05-01 {m5['total_ret_pct']:+5.1f}% (04-30 {m430['total_ret_pct']:+5.1f}%) | Reb {r['rebal_per_year']}")
        bt = info["blind_train_top1"]
        if bt:
            s = bt["splits"]
            print(f"  BlindTrainTop1 {bt['label']:53s} 07+ {_fm(s['2007+All'])} | Tr {_fm(s['2007-18Train'])} | Val {_fm(s['2019-24Val'])} | Hold {_fm(s['2025-26Hold'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%")

    wf = summary["walk_forward_mdd28_2014_2026"]
    ws = wf["splits"]
    print(f"\n=== EXPANDING WALK-FORWARD POOLED (2014-2026, Train MDD<=28%, MC25=0) ===")
    print(f"  WF_POOLED: 2014+ {_fm(ws['2014+WF'])} | 2021+ {_fm(ws['2021+'])} | 25-26 {_fm(ws['2025-26Hold'])} | YTD {ws['2026-YTD']['total_ret_pct']:+5.1f}% | 26-05-01+ {ws['2026-05-01+']['total_ret_pct']:+5.1f}%/{ws['2026-05-01+']['mdd_pct']:4.1f}%")
    for pk in wf["yearly_picks"]:
        print(f"    {pk['year']}: {pk['picked']} (train_cagr={pk['train_cagr']}%)")

    if summary.get("walk_forward_by_family"):
        print("\n=== PER-FAMILY WALK-FORWARD (2014-2026, Train MDD<=28%, MC25=0) ===")
        for fam, fwf in summary["walk_forward_by_family"].items():
            fws = fwf["splits"]
            m5 = fws["2026-05-01+"]
            ytd = fws["2026-YTD"]
            picks_tail = ", ".join(f"{pk['year']}:{pk['picked']}" for pk in fwf["yearly_picks"][-3:])
            print(f"  {fam:22s}: 2014+ {_fm(fws['2014+WF'])} | 2021+ {_fm(fws['2021+'])} | 25-26 {_fm(fws['2025-26Hold'])} | YTD {ytd['total_ret_pct']:+5.1f}% | 05-01 {m5['total_ret_pct']:+5.1f}%/{m5['mdd_pct']:4.1f}%")
            print(f"    Last picks: {picks_tail}")

    print("\n=== F4 DIAGNOSTICS (Open vs Close 15:55 | BIL+2bp Open/Close | Rates 5.8%/7.5% | 2.5x | Top DDs) ===")
    for d in summary["f4_diagnostics"]:
        so = d["open_t1_4pct_5bp"]
        sc = d["close_1555_4pct_5bp"]
        sb = d["open_BIL_4pct_2bp"]
        sbc = d["close_1555_BIL_4pct_2bp"]
        s25 = d["lev_2.5x_4pct_5bp"]
        print(f"  {d['label']}")
        print(f"    Open  t+1 (4%,5bp,SHY): 07+ {_fm(so['2007+All'])} | YTD {so['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {so['2026-05-01+']['total_ret_pct']:+5.1f}% | 04-30 {so['2026-04-30+']['total_ret_pct']:+5.1f}%")
        print(f"    Close 1555(4%,5bp,SHY): 07+ {_fm(sc['2007+All'])} | YTD {sc['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {sc['2026-05-01+']['total_ret_pct']:+5.1f}% | 04-30 {sc['2026-04-30+']['total_ret_pct']:+5.1f}%")
        print(f"    Open  BIL (4%,2bp):     08+ {_fm(sb['2008+'])} | 21+ {_fm(sb['2021+'])} | YTD {sb['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {sb['2026-05-01+']['total_ret_pct']:+5.1f}%")
        print(f"    Close BIL (4%,2bp):     08+ {_fm(sbc['2008+'])} | 21+ {_fm(sbc['2021+'])} | YTD {sbc['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {sbc['2026-05-01+']['total_ret_pct']:+5.1f}%")
        print(f"    Rate 5.8% / 7.5%:       07+ {_fm(d['rate_5.8pct_2007+'])}  ||  {_fm(d['rate_7.5pct_2007+'])}")
        print(f"    MaxLev 2.5x (4%,5bp):   07+ {_fm(s25['2007+All'])} | MC25/30={s25['mc25_total']}/{s25['mc30_total']} | 05-01 {s25['2026-05-01+']['total_ret_pct']:+5.1f}%")
        dds = " | ".join(f"{ep['mdd_pct']:.1f}%({ep['peak_date']}->{ep['trough_date']})" for ep in d.get("top_drawdowns", []))
        print(f"    Top DDs:                {dds}")

    print("\n=== POST-HOC DIAGNOSTIC: TOP-5 IN 2026-05-01+ AMONG ALL MDD<=30% CONFIGS ===")
    for idx, r in enumerate(summary["post_hoc_top5_may2026_within_mdd30"], 1):
        s = r["splits"]
        print(f"  #{idx} {r['label']:58s} 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}% | 07+ {_fm(s['2007+All'])} | 19-24 {_fm(s['2019-24Val'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-family MDD<=30% optimization and OOS audit.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    summary = run_optimization(Path(args.data_dir), save_json=not args.no_save)
    print_report(summary)


if __name__ == "__main__":
    main()
