"""美股券商维度 SOXL 替代 TQQQ 机制深度优化研究（零融资现金账户）。

核心研究问题：
  在维持美股普通现金账户（max_gross_lev = 1.0x、0 融资利息、0 强平）前提下，
  若将核心 3x 权益腿由 TQQQ 替换为高弹性、高衰耗的 3x 半导体 SOXL，
  直接硬换 vs 围绕 SOXL 特性的机制优化（SOXX 自身波动/双均线控仓、非对称快降慢升波动与调仓死区、
  相对强弱节流及 SOXL+TQQQ 动态轮动），能否实现更高年化并压制 2022/2025 级芯片股深回撤？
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

SOXL_SPLIT_KEYS = (
    "2007+All",
    "2007-24Pre",
    "2010+Real",
    "2010-24RealPre",
    "2019-24Val",
    "2021+",
    "2025-26Hold",
    "2026-YTD",
    "2026-05-01+",
)


def precompute_soxl_bounds(cal: pd.DatetimeIndex) -> dict[str, tuple[int, int, int]]:
    """预计算覆盖 100% 真实 SOXL/TQQQ (2010-04-01+) 与 2007+ 拼接压力期的时间切片。"""
    wins: dict[str, tuple[str, str | None]] = {
        "2007+All": ("2007-01-01", None),
        "2007-24Pre": ("2007-01-01", "2024-12-31"),
        "2010+Real": ("2010-04-01", None),
        "2010-24RealPre": ("2010-04-01", "2024-12-31"),
        "2019-24Val": ("2019-01-01", "2024-12-31"),
        "2021+": ("2021-01-01", None),
        "2025-26Hold": ("2025-01-01", None),
        "2026-YTD": ("2026-01-01", "2026-12-04"),
        "2026-05-01+": ("2026-05-01", "2026-12-04"),
    }
    for yr in range(2014, 2027):
        wins[f"wf_20y_{yr}"] = ("2007-01-01", f"{yr - 1}-12-31")
        wins[f"wf_real_{yr}"] = ("2010-04-01", f"{yr - 1}-12-31")
        wins[f"wf_test_{yr}"] = (f"{yr}-01-01", f"{yr}-12-31")

    bounds: dict[str, tuple[int, int, int]] = {}
    for k, (st, ed) in wins.items():
        i0 = int(cal.searchsorted(pd.Timestamp(st), side="left"))
        i1 = int(cal.searchsorted(pd.Timestamp(ed), side="right")) if ed is not None else len(cal)
        cal_days = max((cal[i1 - 1] - cal[i0]).days, 1) if i1 - i0 >= 2 else 1
        bounds[k] = (i0, i1, cal_days)
    return bounds


def eval_soxl_splits(
    eq_arr: np.ndarray,
    mc25_idx: list[int],
    mc30_idx: list[int],
    bounds: dict[str, tuple[int, int, int]],
) -> dict[str, Any]:
    res = {k: fast_period_metrics(eq_arr, *bounds[k], with_sharpe=True) for k in SOXL_SPLIT_KEYS}
    res["mc25_total"] = len(mc25_idx)
    res["mc30_total"] = len(mc30_idx)
    p0, p1, _ = bounds["2007-24Pre"]
    res["mc25_pre25"] = sum(1 for idx in mc25_idx if p0 <= idx < p1)
    return res


def simulate_asymmetric_band_etf(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    *,
    max_gross_lev: float = 1.0,
    band_down_pp: float = 0.08,
    band_up_pp: float = 0.16,
    fee_bps: float = 5.0,
    margin_rate: float = 0.0,
    maint_margin_frac: float = 0.25,
    exec_mode: str = "close",
    record_trades: bool = False,
    pre_prices: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """支持非对称调仓死区（减仓更灵敏、加仓更克制）的无前视 ETF 组合模拟器。

    当 band_down_pp == band_up_pp 时，行为与 simulate_multi_asset_etf 完全一致。
    """
    if abs(band_down_pp - band_up_pp) < 1e-12:
        return simulate_multi_asset_etf(
            asset_dfs,
            cash_df,
            weights_df,
            max_gross_lev=max_gross_lev,
            band_pp=band_up_pp,
            fee_bps=fee_bps,
            margin_rate=margin_rate,
            maint_margin_frac=maint_margin_frac,
            exec_mode=exec_mode,
            record_trades=record_trades,
            pre_prices=pre_prices,
        )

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
    b_down = float(band_down_pp)
    b_up = float(band_up_pp)

    cash = 1.0
    shares = [0.0] * n_assets
    s_sh = 0.0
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

    for i in range(n_days):
        px_tr = trade_rows[i]
        s_tr = s_trade_list[i]

        risk_mv_tr = 0.0
        for j in range(n_assets):
            risk_mv_tr += shares[j] * px_tr[j]
        cur_shy = (s_sh * s_tr) if s_sh > 0.0 else 0.0
        eq_trade = cash + risk_mv_tr + cur_shy

        w_row = w_rows[i]
        rebal_mask = [False] * n_assets
        risk_traded = False
        for j in range(n_assets):
            tj = w_row[j]
            sj = shares[j]
            if tj <= 0.0:
                if sj > 0.0:
                    rebal_mask[j] = True
                    risk_traded = True
            else:
                cw = (sj * px_tr[j] / eq_trade) if eq_trade > 0.0 else 0.0
                if (cw > tj and (cw - tj) > b_down) or (tj > cw and (tj - cw) > b_up):
                    rebal_mask[j] = True
                    risk_traded = True

        if risk_traded:
            rebal_days += 1
            pos_eq = eq_trade if eq_trade > 0.0 else 0.0
            deltas = [0.0] * n_assets
            cur_notional = [0.0] * n_assets
            for j in range(n_assets):
                cur_notional[j] = shares[j] * px_tr[j]
                if rebal_mask[j]:
                    deltas[j] = w_row[j] * pos_eq - cur_notional[j]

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
                        rem_sh = shares[j] - sell_amt / pj
                        shares[j] = rem_sh if rem_sh > 0.0 else 0.0
                    if record_trades:
                        trades.append({"date": day_strs[i], "asset": assets[j], "side": "SELL", "notional_pct": round(sell_amt / max(eq_trade, 1e-9) * 100.0, 1)})
                elif dj > 1e-12 and px_tr[j] > 0.0:
                    buy_indices.append(j)

            if buy_indices:
                if max_lev_f <= 1.0 + 1e-12:
                    total_buy = sum(deltas[j] for j in buy_indices)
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

            risk_after = sum(shares[j] * px_tr[j] for j in range(n_assets))
        else:
            risk_after = risk_mv_tr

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
            mv_low = ((s_sh * sl_list[i]) if s_sh > 0.0 else 0.0) + sum(shares[j] * px_lo[j] for j in range(n_assets))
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
        mv_close = ((s_sh * sc_list[i]) if s_sh > 0.0 else 0.0) + sum(shares[j] * px_cl[j] for j in range(n_assets))
        eq_close = cash + mv_close
        eq_vals[i] = eq_close
        if eq_close > 0.0:
            gross_sum += mv_close / eq_close

    eq_arr = np.asarray(eq_vals, dtype=float)
    out: dict[str, Any] = {
        "equity": pd.Series(eq_arr, index=cal, name="equity"),
        "equity_arr": eq_arr,
        "rebal_days": rebal_days,
        "rebal_per_year": round(rebal_days / max((cal[-1] - cal[0]).days / 365.25, 1e-9), 1),
        "avg_gross_expo": round(gross_sum / n_days, 2),
        "cum_interest": round(cum_interest, 3),
        "cum_fees": round(cum_fees, 3),
        "mc25_idx": mc25_idx,
        "mc30_idx": mc30_idx,
    }
    if record_trades:
        out["trades"] = trades
    return out


def _apply_gold_sleeve(rem: np.ndarray, gold_mode: str, pre: dict[str, Any], idx: pd.DatetimeIndex, base_cols: dict[str, np.ndarray]) -> pd.DataFrame:
    cols = dict(base_cols)
    if gold_mode == "GLD_0.14":
        g_rv = pre["vols"]["GLD"]["rv20"]
        wg_raw = np.clip(np.where(g_rv > 0.0, 0.14 / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 1.0) * pre["gld_sig"]["v5"]
        cols["GLD"] = np.minimum(wg_raw, rem)
    elif gold_mode == "UGL_0.14":
        g_rv = pre["vols"]["GLD"]["rv20"]
        wg_raw = (np.clip(np.where(g_rv > 0.0, 0.14 / np.where(g_rv > 0.0, g_rv, 1.0), 0.0), 0.0, 1.0) * pre["gld_sig"]["v5"]) / 2.0
        cols["UGL"] = np.minimum(wg_raw, rem)
    elif gold_mode != "none":
        raise ValueError(f"unknown gold_mode: {gold_mode}")
    return pd.DataFrame(cols, index=idx)


def _compute_soxx_equity_weight(params: dict[str, Any], pre: dict[str, Any]) -> np.ndarray:
    rv = pre["vols"]["SOXX"][params["vk"]]
    sma_na = pre["soxx_sma_na"]
    sma_off = pre["soxx_off"]
    below50 = pre["soxx_below50"]
    brake = pre["brakes"][params["mac"]].to_numpy(dtype=bool)
    lev_cap = float(params["lev_cap"])
    raw = np.where((~sma_na) & (rv > 0.0), float(params["tv"]) / np.where(rv > 0.0, rv, 1.0), 0.0)
    wq = np.clip(raw, 0.0, lev_cap)

    tg = params["trend_gate"]
    if tg.startswith("sma200_"):
        om = float(tg.split("_")[1])
        wq = np.where(sma_off, wq * om, wq)
    elif tg.startswith("dual50_"):
        parts = tg.split("_")
        om200, om50 = float(parts[1]), float(parts[2])
        mult = np.where(sma_off, om200, np.where(below50, om50, 1.0))
        wq = wq * mult
    elif tg == "v5":
        wq = wq * pre["soxx_v5"]
    else:
        raise ValueError(f"unknown trend_gate: {tg}")

    wq = np.where(brake, 0.0, wq)
    return wq


def build_soxl_strategy_weights(
    mech: str,
    params: dict[str, Any],
    pre: dict[str, Any],
    *,
    shift_one: bool = False,
) -> pd.DataFrame:
    """构造 M0-M3 零融资现金账户策略的目标资产权重矩阵（总权重 <= 1.0）。"""
    idx = pre["index"]
    if mech == "M0_Naive_Swap":
        df_tqqq = build_broker_weights("Arch2A_TQQQ_Cash", params, pre, shift_one=False)
        df = df_tqqq.rename(columns={"TQQQ": "SOXL"})

    elif mech == "M1_SOXX_VolCtrl":
        wq = _compute_soxx_equity_weight(params, pre)
        w_soxl = np.clip(wq / 3.0, 0.0, 1.0)
        rem = np.maximum(0.0, 1.0 - w_soxl)
        df = _apply_gold_sleeve(rem, params["gold_mode"], pre, idx, {"SOXL": w_soxl})

    elif mech == "M2_SOXL_RS_Throttle":
        wq = _compute_soxx_equity_weight(params, pre)
        rs_weak = ~pre["rs_above_sma60"]
        wq = np.where(rs_weak, wq * float(params["rs_mult"]), wq)
        w_soxl = np.clip(wq / 3.0, 0.0, 1.0)
        rem = np.maximum(0.0, 1.0 - w_soxl)
        df = _apply_gold_sleeve(rem, params["gold_mode"], pre, idx, {"SOXL": w_soxl})

    elif mech == "M3_Rotator":
        # QQQ 驱动 TQQQ 权重；SOXX 驱动 SOXL 权重；二者在总权益额度内按静态/相对强弱动态拆分
        brake = pre["brakes"][params["mac"]].to_numpy(dtype=bool)
        tv = float(params["tv"])
        # QQQ equity 3x weight
        q_rv = pre["vols"]["QQQ"]["rv20"]
        q_raw = np.where((~pre["qqq_sma_na"]) & (q_rv > 0.0), tv / np.where(q_rv > 0.0, q_rv, 1.0), 0.0)
        q_wq = np.clip(q_raw, 0.0, float(params.get("q_lev", 3.0)))
        q_wq = np.where(brake, 0.0, np.where(pre["qqq_off"][0.03], q_wq * 0.50, q_wq))
        w_tqqq_full = np.clip(q_wq / 3.0, 0.0, 1.0)

        # SOXX equity 3x weight (modulated with SMA200/SMA50)
        s_rv = pre["vols"]["SOXX"][params["vk"]]
        s_raw = np.where((~pre["soxx_sma_na"]) & (s_rv > 0.0), tv / np.where(s_rv > 0.0, s_rv, 1.0), 0.0)
        s_wq = np.clip(s_raw, 0.0, float(params.get("s_lev", 3.0)))
        s_mult = np.where(pre["soxx_off"], 0.25, np.where(pre["soxx_below50"], 0.65, 1.0))
        s_wq = np.where(brake, 0.0, s_wq * s_mult)
        w_soxl_full = np.clip(s_wq / 3.0, 0.0, 1.0)

        mode = params["rot_mode"]
        rs_hi = pre["rs_above_sma60"]
        if mode == "static_50_50":
            f_soxl = np.full(len(idx), 0.50)
        elif mode == "static_30_70":
            f_soxl = np.full(len(idx), 0.30)
        elif mode == "dyn_70_30":
            f_soxl = np.where(rs_hi, 0.70, 0.30)
        elif mode == "dyn_100_0":
            f_soxl = np.where(rs_hi, 1.00, 0.00)
        elif mode == "dyn_70_0":
            f_soxl = np.where(rs_hi, 0.70, 0.00)
        else:
            raise ValueError(f"unknown rot_mode: {mode}")

        w_soxl = w_soxl_full * f_soxl
        w_tqqq = w_tqqq_full * (1.0 - f_soxl)
        tot_eq = w_soxl + w_tqqq
        over = tot_eq > 1.0
        if np.any(over):
            w_soxl[over] /= tot_eq[over]
            w_tqqq[over] /= tot_eq[over]
        rem = np.maximum(0.0, 1.0 - w_soxl - w_tqqq)
        df = _apply_gold_sleeve(rem, params["gold_mode"], pre, idx, {"SOXL": w_soxl, "TQQQ": w_tqqq})

    else:
        raise ValueError(f"unknown mech: {mech}")

    if shift_one:
        return df.shift(1).fillna(0.0)
    return df.fillna(0.0)


def _format_label(mech: str, params: dict[str, Any]) -> str:
    b_tag = f"b{int(params['band_down_pp']*100)}/{int(params['band_up_pp']*100)}" if abs(params["band_down_pp"] - params["band_up_pp"]) > 1e-6 else f"b{int(params['band_up_pp']*100)}"
    if mech == "M0_Naive_Swap":
        return f"M0:Naive_SOXL(QQQ_rv20@0.45)_{params['gld_mode']}_{b_tag}"
    if mech == "M1_SOXX_VolCtrl":
        return f"M1:SOXL({params['lev_cap']}x)_{params['vk']}@{params['tv']:.2f}_{params['trend_gate']}_{params['mac']}_{params['gold_mode']}_{b_tag}"
    if mech == "M2_SOXL_RS_Throttle":
        return f"M2:SOXL({params['lev_cap']}x)_RS*{params['rs_mult']:.1f}_{params['vk']}@{params['tv']:.2f}_{params['trend_gate']}_{params['mac']}_{params['gold_mode']}_{b_tag}"
    if mech == "M3_Rotator":
        return f"M3:Rot({params['rot_mode']})_{params['vk']}@{params['tv']:.2f}_{params['mac']}_{params['gold_mode']}_{b_tag}"
    return f"{mech}:{params}"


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
    soxl_raw = load_tr_daily(data_dir / "SOXL-1d-tr.feather")
    soxx_raw = load_tr_daily(data_dir / "SOXX-1d-tr.feather")

    cal_20y = (
        qqq.index.intersection(gld.index)
        .intersection(shy.index)
        .intersection(soxx_raw.index)
        .intersection(qld_raw.index)
        .intersection(psq_raw.index)
        .sort_values()
    )

    tqqq_spliced, tqqq_info = splice_leveraged_etf(tqqq_raw, qqq, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0088)
    soxl_spliced, soxl_info = splice_leveraged_etf(soxl_raw, soxx_raw, irx["close"], leverage=3.0, cal=cal_20y, default_er=0.0095)
    ugl_spliced, ugl_info = splice_leveraged_etf(ugl_raw, gld, irx["close"], leverage=2.0, cal=cal_20y, default_er=0.0095)

    dfs = {
        "QQQ": qqq.reindex(cal_20y),
        "SOXX": soxx_raw.reindex(cal_20y),
        "GLD": gld.reindex(cal_20y),
        "TQQQ": tqqq_spliced.reindex(cal_20y),
        "SOXL": soxl_spliced.reindex(cal_20y),
        "UGL": ugl_spliced.reindex(cal_20y),
    }
    bil_c = bil.reindex(cal_20y)
    shy_c = shy.reindex(cal_20y)

    full_idx = qqq.index.intersection(soxx_raw.index).sort_values()
    qqq_full = qqq["tr_close"].reindex(full_idx)
    soxx_full = soxx_raw["tr_close"].reindex(full_idx)
    gld_full = gld["tr_close"].reindex(full_idx)
    vts_full = (vix["close"] / vix3m["close"]).reindex(full_idx).ffill()
    dgs2_full = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_full = load_fred_t1(data_dir / "DGS10.csv", full_idx)

    brakes_full = _build_macro_brakes(full_idx, dgs2_full, dgs10_full, vts_full)
    brakes_full["dgs105>55_or+vixTS>1.05"] = brakes_full["dgs105>55_or"] | (vts_full > 1.05).fillna(False)
    soxx_dd20 = (soxx_full / soxx_full.rolling(21).max() - 1.0).fillna(0.0)
    brakes_full["dgs105+vts100+dd15"] = brakes_full["dgs105>55_or+vixTS>1.00"] | (soxx_dd20 < -0.15)

    soxx_rv10 = soxx_full.pct_change().rolling(10).std(ddof=1) * np.sqrt(252.0)
    soxx_rv12 = compute_vol(soxx_full, "rv12")
    soxx_rv20 = compute_vol(soxx_full, "rv20")
    soxx_rv_asym = np.maximum(soxx_rv10.fillna(0.0), soxx_rv20.fillna(0.0))

    rs_ratio = soxx_full / qqq_full
    rs_above_sma60 = (rs_ratio > rs_ratio.rolling(60).mean()).fillna(False)

    pre: dict[str, Any] = {
        "index": cal_20y,
        "qqq_sma_na": qqq_full.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "qqq_off": {0.03: pd.Series(_sma200_hysteresis_off(qqq_full, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool)},
        "soxx_sma_na": soxx_full.rolling(200).mean().isna().reindex(cal_20y).fillna(True).to_numpy(dtype=bool),
        "soxx_off": pd.Series(_sma200_hysteresis_off(soxx_full, 0.03), index=full_idx).reindex(cal_20y).to_numpy(dtype=bool),
        "soxx_below50": (soxx_full < soxx_full.rolling(50).mean()).reindex(cal_20y).fillna(False).to_numpy(dtype=bool),
        "soxx_v5": vote_target(soxx_full).reindex(cal_20y).to_numpy(dtype=float),
        "rs_above_sma60": rs_above_sma60.reindex(cal_20y).to_numpy(dtype=bool),
        "vols": {
            "QQQ": {"rv12": compute_vol(qqq_full, "rv12").reindex(cal_20y).to_numpy(dtype=float),
                    "rv20": compute_vol(qqq_full, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
            "SOXX": {
                "rv12": soxx_rv12.reindex(cal_20y).to_numpy(dtype=float),
                "rv20": soxx_rv20.reindex(cal_20y).to_numpy(dtype=float),
                "rv_asym": soxx_rv_asym.reindex(cal_20y).to_numpy(dtype=float),
            },
            "GLD": {"rv20": compute_vol(gld_full, "rv20").reindex(cal_20y).to_numpy(dtype=float)},
        },
        "gld_sig": {"v5": vote_target(gld_full).reindex(cal_20y).to_numpy(dtype=float)},
        "brakes": {k: v.reindex(cal_20y).fillna(False) for k, v in brakes_full.items()},
    }

    px_bil = precompute_sim_prices(dfs, bil_c, cal=cal_20y)
    px_shy = precompute_sim_prices({"QQQ": dfs["QQQ"]}, shy_c, cal=cal_20y)
    bounds = precompute_soxl_bounds(cal_20y)

    # Parity check: simulate_asymmetric_band_etf vs simulate_multi_asset_etf when band_down_pp == band_up_pp
    w_chk = build_broker_weights("Arch2A_TQQQ_Cash", {"lev_cap": 3.0, "tv": 0.45, "vk": "rv20", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "gld_mode": "UGL_0.14", "band_pp": 0.15}, pre)
    s_ref = simulate_multi_asset_etf({c: dfs[c] for c in w_chk.columns}, bil_c, w_chk, max_gross_lev=1.0, band_pp=0.15, fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil)
    s_asym_eq = simulate_asymmetric_band_etf({c: dfs[c] for c in w_chk.columns}, bil_c, w_chk, max_gross_lev=1.0, band_down_pp=0.15, band_up_pp=0.15, fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil)
    assert np.allclose(s_ref["equity_arr"], s_asym_eq["equity_arr"], atol=1e-10)

    # Buy & Hold 100% Real (2010-04-01+)
    bh_stats: dict[str, Any] = {}
    for sym in ("SOXL", "SOXX", "TQQQ", "QQQ", "GLD", "UGL", "BIL"):
        ser = dfs[sym]["tr_close"] if sym != "BIL" else bil_c["tr_close"]
        bh_stats[sym] = {
            "2010+Real": period_metrics(ser, "2010-04-01"),
            "2021+": period_metrics(ser, "2021-01-01"),
            "2026-YTD": period_metrics(ser, "2026-01-01", "2026-12-04"),
            "2026-05-01+": period_metrics(ser, "2026-05-01", "2026-12-04"),
        }

    # Baselines: Arch2A TQQQ (UGL & GLD) & Email IBKR 5.8%
    benchmarks: list[dict[str, Any]] = []
    for b_lbl, w_b, b_sub, b_cash, b_px, lev_b, mr_b, bpp in [
        ("Bench:Arch2A_TQQQ+UGL (0%)", w_chk, {c: dfs[c] for c in w_chk.columns}, bil_c, px_bil, 1.0, 0.0, 0.15),
        ("Bench:Arch2A_TQQQ+GLD (0%)", build_broker_weights("Arch2A_TQQQ_Cash", {"lev_cap": 3.0, "tv": 0.45, "vk": "rv20", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "gld_mode": "GLD_0.14", "band_pp": 0.15}, pre), {"TQQQ": dfs["TQQQ"], "GLD": dfs["GLD"]}, bil_c, px_bil, 1.0, 0.0, 0.15),
        ("Bench:Email_2x_QQQ/SHY (IBKR 5.8%)", build_broker_weights("EmailRecon", {"tv": 0.55, "lev": 2.0}, pre), {"QQQ": dfs["QQQ"]}, shy_c, px_shy, 2.0, 0.058, 0.325),
    ]:
        sim_b = simulate_multi_asset_etf(b_sub, b_cash, w_b, max_gross_lev=lev_b, band_pp=bpp, fee_bps=5.0, margin_rate=mr_b, exec_mode="close", pre_prices=b_px)
        benchmarks.append({"label": b_lbl, "splits": eval_soxl_splits(sim_b["equity_arr"], sim_b["mc25_idx"], sim_b["mc30_idx"], bounds), "rebal_per_year": sim_b["rebal_per_year"]})

    records: list[dict[str, Any]] = []
    eq_arr_list: list[np.ndarray] = []
    mc25_idx_list: list[list[int]] = []

    def _eval_rec(mech: str, params: dict[str, Any]) -> None:
        w_df = build_soxl_strategy_weights(mech, params, pre, shift_one=False)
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
        records.append({
            "idx": len(records),
            "mech": mech,
            "label": _format_label(mech, params),
            "params": params,
            "splits": sp,
            "rebal_per_year": sim["rebal_per_year"],
            "avg_gross_expo": sim["avg_gross_expo"],
        })
        eq_arr_list.append(sim["equity_arr"])
        mc25_idx_list.append(sim["mc25_idx"])

    # M0: Naive Swap
    m0_runs: list[dict[str, Any]] = []
    for gm in ("GLD_0.14", "UGL_0.14", "none"):
        p0 = {"lev_cap": 3.0, "tv": 0.45, "vk": "rv20", "om": 0.50, "mac": "dgs105>55_or+vixTS>1.00", "gld_mode": gm, "band_pp": 0.15, "band_down_pp": 0.15, "band_up_pp": 0.15}
        _eval_rec("M0_Naive_Swap", p0)
        m0_runs.append(records[-1])

    # M1: SOXX-Driven Vol-Control + Dual-Trend + Macro/Shock Brakes + Asym Band
    for vk in ("rv20", "rv_asym"):
        for tv in (0.40, 0.50, 0.60, 0.70, 0.80):
            for lcap in (2.0, 2.5, 3.0):
                for tg in ("sma200_0.5", "sma200_0.25", "sma200_0.0", "dual50_0.25_0.65", "dual50_0.5_0.6", "v5"):
                    for mac in ("dgs105>55_or+vixTS>1.00", "dgs105>55_or+vixTS>1.05", "dgs105+vts100+dd15"):
                        for gm in ("GLD_0.14", "UGL_0.14", "none"):
                            for b_dn, b_up in ((0.15, 0.15), (0.08, 0.16), (0.06, 0.18)):
                                _eval_rec("M1_SOXX_VolCtrl", {
                                    "vk": vk, "tv": tv, "lev_cap": lcap, "trend_gate": tg,
                                    "mac": mac, "gold_mode": gm, "band_down_pp": b_dn, "band_up_pp": b_up,
                                })

    # M2: Pure SOXL + SOXX/QQQ Relative-Strength Throttle
    for vk in ("rv20", "rv_asym"):
        for tv in (0.50, 0.60, 0.70, 0.80):
            for lcap in (2.5, 3.0):
                for tg in ("sma200_0.5", "dual50_0.25_0.65", "dual50_0.5_0.6"):
                    for rs_m in (0.50, 0.70):
                        for mac in ("dgs105>55_or+vixTS>1.00", "dgs105>55_or+vixTS>1.05"):
                            for gm in ("GLD_0.14", "UGL_0.14"):
                                for b_dn, b_up in ((0.15, 0.15), (0.08, 0.16)):
                                    _eval_rec("M2_SOXL_RS_Throttle", {
                                        "vk": vk, "tv": tv, "lev_cap": lcap, "trend_gate": tg,
                                        "rs_mult": rs_m, "mac": mac, "gold_mode": gm, "band_down_pp": b_dn, "band_up_pp": b_up,
                                    })

    # M3: Dynamic SOXL + TQQQ Rotator + Static Ablations
    for rm in ("static_50_50", "static_30_70", "dyn_70_30", "dyn_100_0", "dyn_70_0"):
        for vk in ("rv20", "rv_asym"):
            for tv in (0.45, 0.55, 0.65, 0.75):
                for mac in ("dgs105>55_or+vixTS>1.00", "dgs105>55_or+vixTS>1.05"):
                    for gm in ("GLD_0.14", "UGL_0.14"):
                        for b_dn, b_up in ((0.15, 0.15), (0.08, 0.16)):
                            _eval_rec("M3_Rotator", {
                                "rot_mode": rm, "vk": vk, "tv": tv, "mac": mac,
                                "gold_mode": gm, "band_down_pp": b_dn, "band_up_pp": b_up,
                            })

    # Pre-2025 Strictly Blind Tier Selection (Pure SOXL vs Rotator)
    pure_soxl_pool = [r for r in records if r["mech"] in {"M1_SOXX_VolCtrl", "M2_SOXL_RS_Throttle"}]
    rot_pool = [r for r in records if r["mech"] == "M3_Rotator"]

    def _select_tiers(pool: list[dict[str, Any]], tiers: list[tuple[str, float, float]]) -> dict[str, Any]:
        out_t: dict[str, Any] = {}
        for tname, cap_real, cap_20y in tiers:
            qual = [
                r for r in pool
                if (r["splits"]["2010-24RealPre"]["mdd_pct"] or 99) <= cap_real
                and (r["splits"]["2019-24Val"]["mdd_pct"] or 99) <= cap_real
                and (r["splits"]["2007-24Pre"]["mdd_pct"] or 99) <= cap_20y
            ]
            by_cagr = sorted(qual, key=lambda r: r["splits"]["2010-24RealPre"]["cagr_pct"] or -99, reverse=True)
            by_cal = sorted(qual, key=lambda r: r["splits"]["2010-24RealPre"]["calmar"] or -99, reverse=True)
            out_t[tname] = {
                "cap_real": cap_real,
                "cap_20y": cap_20y,
                "qual_count": len(qual),
                "top3_cagr": by_cagr[:3],
                "top1_calmar": by_cal[0] if by_cal else None,
            }
        return out_t

    pure_tiers = _select_tiers(pure_soxl_pool, [("PureSOXL_MDD38", 38.0, 44.0), ("PureSOXL_MDD45", 45.0, 50.0), ("PureSOXL_MDD52", 52.0, 56.0)])
    rot_tiers = _select_tiers(rot_pool, [("Rotator_MDD36", 36.0, 42.0), ("Rotator_MDD42", 42.0, 48.0)])

    # Expanding Walk-Forward OOS (2014-2026 on 100% Real ETF Bars!)
    wf_pure_42 = _run_wf(pure_soxl_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=42.0)
    wf_pure_50 = _run_wf(pure_soxl_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=50.0)
    wf_rot_40 = _run_wf(rot_pool, eq_arr_list, mc25_idx_list, bounds, cal_20y, train_prefix="wf_real", train_mdd_cap=40.0)

    # Mechanism Ablation Summary: compare Symmetric (15/15) vs Asymmetric (8/16 & 6/18), rv20 vs rv_asym, dual50 vs sma200
    ablation_summary: dict[str, Any] = {}
    for key_lbl, pred in [
        ("M1_Sym15", lambda r: r["mech"] == "M1_SOXX_VolCtrl" and r["params"]["band_up_pp"] == 0.15 and r["params"]["band_down_pp"] == 0.15 and r["splits"]["2010-24RealPre"]["mdd_pct"] <= 48.0),
        ("M1_Asym8_16", lambda r: r["mech"] == "M1_SOXX_VolCtrl" and r["params"]["band_down_pp"] == 0.08 and r["params"]["band_up_pp"] == 0.16 and r["splits"]["2010-24RealPre"]["mdd_pct"] <= 48.0),
        ("M1_Asym6_18", lambda r: r["mech"] == "M1_SOXX_VolCtrl" and r["params"]["band_down_pp"] == 0.06 and r["params"]["band_up_pp"] == 0.18 and r["splits"]["2010-24RealPre"]["mdd_pct"] <= 48.0),
        ("M1_rv20", lambda r: r["mech"] == "M1_SOXX_VolCtrl" and r["params"]["vk"] == "rv20" and r["splits"]["2010-24RealPre"]["mdd_pct"] <= 45.0),
        ("M1_rv_asym", lambda r: r["mech"] == "M1_SOXX_VolCtrl" and r["params"]["vk"] == "rv_asym" and r["splits"]["2010-24RealPre"]["mdd_pct"] <= 45.0),
    ]:
        sub = [r for r in records if pred(r)]
        if sub:
            top = max(sub, key=lambda r: r["splits"]["2010-24RealPre"]["cagr_pct"])
            ablation_summary[key_lbl] = {
                "count": len(sub),
                "median_10p_cagr": round(float(np.median([r["splits"]["2010+Real"]["cagr_pct"] for r in sub])), 2),
                "median_10p_mdd": round(float(np.median([r["splits"]["2010+Real"]["mdd_pct"] for r in sub])), 2),
                "top_label": top["label"],
                "top_10p": top["splits"]["2010+Real"],
                "top_05p": top["splits"]["2026-05-01+"],
            }

    # Execution audits (Close 2bp, 5bp, 10bp, Open 5bp, Pure Real 2010-04+)
    cal_real = cal_20y[cal_20y >= pd.Timestamp("2010-03-11")]
    dfs_real = {"QQQ": qqq.reindex(cal_real), "SOXX": soxx_raw.reindex(cal_real), "SOXL": soxl_raw.reindex(cal_real), "TQQQ": tqqq_raw.reindex(cal_real), "GLD": gld.reindex(cal_real), "UGL": ugl_raw.reindex(cal_real)}
    bil_real = bil.reindex(cal_real)
    px_real = precompute_sim_prices(dfs_real, bil_real, cal=cal_real)

    audits_targets: list[tuple[str, dict[str, Any]]] = [("M0_Naive_GLD", m0_runs[0]), ("M0_Naive_UGL", m0_runs[1])]
    seen = {m0_runs[0]["label"], m0_runs[1]["label"]}
    for tname, tinfo in list(pure_tiers.items()) + list(rot_tiers.items()):
        if tinfo["top3_cagr"]:
            r0 = tinfo["top3_cagr"][0]
            if r0["label"] not in seen:
                audits_targets.append((tname, r0))
                seen.add(r0["label"])

    execution_audits: list[dict[str, Any]] = []
    for tag, cand in audits_targets:
        m = cand["mech"]
        p = cand["params"]
        wc = build_soxl_strategy_weights(m, p, pre, shift_one=False)
        wo = build_soxl_strategy_weights(m, p, pre, shift_one=True)
        sub_dfs = {c: dfs[c] for c in wc.columns}
        s2 = simulate_asymmetric_band_etf(sub_dfs, bil_c, wc, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=2.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil)
        s5 = simulate_asymmetric_band_etf(sub_dfs, bil_c, wc, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=5.0, margin_rate=0.0, exec_mode="close", record_trades=True, pre_prices=px_bil)
        s10 = simulate_asymmetric_band_etf(sub_dfs, bil_c, wc, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=10.0, margin_rate=0.0, exec_mode="close", pre_prices=px_bil)
        so5 = simulate_asymmetric_band_etf(sub_dfs, bil_c, wo, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=5.0, margin_rate=0.0, exec_mode="open", pre_prices=px_bil)

        wr = wc.reindex(cal_real)
        sr = simulate_asymmetric_band_etf({c: dfs_real[c] for c in wr.columns}, bil_real, wr, max_gross_lev=1.0, band_down_pp=p["band_down_pp"], band_up_pp=p["band_up_pp"], fee_bps=5.0, margin_rate=0.0, exec_mode="close", pre_prices=px_real)
        trades_may = [t for t in s5["trades"] if t["date"] >= "2026-05-01"]
        execution_audits.append({
            "tag": tag,
            "label": cand["label"],
            "mech": m,
            "params": p,
            "rebal_per_year": cand["rebal_per_year"],
            "trades_2026_05_plus": len(trades_may),
            "close_2bp": eval_soxl_splits(s2["equity_arr"], s2["mc25_idx"], s2["mc30_idx"], bounds),
            "close_5bp": eval_soxl_splits(s5["equity_arr"], s5["mc25_idx"], s5["mc30_idx"], bounds),
            "close_10bp": eval_soxl_splits(s10["equity_arr"], s10["mc25_idx"], s10["mc30_idx"], bounds),
            "open_5bp": eval_soxl_splits(so5["equity_arr"], so5["mc25_idx"], so5["mc30_idx"], bounds),
            "pure_real_2010_04": {
                "2010-04+": period_metrics(sr["equity"], "2010-04-01"),
                "2026-05-01+": period_metrics(sr["equity"], "2026-05-01", "2026-12-04"),
            },
            "top_dd_real": top_drawdown_episodes(sr["equity"], "2010-04-01", 3),
            "top_dd_20y": top_drawdown_episodes(s5["equity"], "2007-01-01", 3),
        })

    summary = {
        "runtime_seconds": round(time.time() - t0, 2),
        "total_configs_evaluated": len(records),
        "splice_calibration": {"SOXL": soxl_info, "TQQQ": tqqq_info, "UGL": ugl_info},
        "buy_hold_real": bh_stats,
        "benchmarks": benchmarks,
        "m0_naive_swap": m0_runs,
        "pure_soxl_tiers": pure_tiers,
        "rotator_tiers": rot_tiers,
        "ablation_summary": ablation_summary,
        "walk_forward": {
            "Pure_SOXL_MDD42": wf_pure_42,
            "Pure_SOXL_MDD50": wf_pure_50,
            "Rotator_MDD40": wf_rot_40,
        },
        "execution_audits": execution_audits,
    }
    if save_json:
        out_p = data_dir / "soxl_mechanism_summary.json"
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def print_report(summary: dict[str, Any]) -> None:
    print(f"Configs: {summary['total_configs_evaluated']} | Runtime: {summary['runtime_seconds']}s")
    print("Splice calibration:", json.dumps(summary["splice_calibration"], ensure_ascii=False))

    print("\n=== REAL ETF BUY & HOLD (2010-04-01 -> 2026-12-04) ===")
    for sym, info in summary["buy_hold_real"].items():
        r10 = info["2010+Real"]
        ry = info["2026-YTD"]
        r5 = info["2026-05-01+"]
        print(f"  {sym:5s}: 10+ {_f(r10)} | 21+ {_f(info['2021+'])} | YTD {ry['total_ret_pct']:+6.1f}% | 05-01 {r5['total_ret_pct']:+6.1f}%/{r5['mdd_pct']:4.1f}%")

    print("\n=== BASELINE BENCHMARKS & M0 NAIVE SWAP ===")
    for r in summary["benchmarks"] + summary["m0_naive_swap"]:
        s = r["splits"]
        print(f"  {r['label']:46s} 07+ {_f(s['2007+All'])} | 10+ {_f(s['2010+Real'])} | 21+ {_f(s['2021+'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}% | Reb {r['rebal_per_year']}")

    print("\n=== PURE SOXL OPTIMIZED TIERS (M1+M2, Pre-2025 Strict Selection) ===")
    for tname, info in summary["pure_soxl_tiers"].items():
        print(f"\n[{tname}] cap_real={info['cap_real']}% cap_20y={info['cap_20y']}% qual={info['qual_count']}")
        for idx, r in enumerate(info["top3_cagr"], 1):
            s = r["splits"]
            print(f"  #{idx} {r['label']:66s} 07+ {_f(s['2007+All'])} | 10+ {_f(s['2010+Real'])} | 21+ {_f(s['2021+'])} | Hold {_f(s['2025-26Hold'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}% | Reb {r['rebal_per_year']}")

    print("\n=== SOXL + TQQQ DYNAMIC ROTATOR TIERS (M3, Pre-2025 Strict Selection) ===")
    for tname, info in summary["rotator_tiers"].items():
        print(f"\n[{tname}] cap_real={info['cap_real']}% cap_20y={info['cap_20y']}% qual={info['qual_count']}")
        for idx, r in enumerate(info["top3_cagr"], 1):
            s = r["splits"]
            print(f"  #{idx} {r['label']:66s} 07+ {_f(s['2007+All'])} | 10+ {_f(s['2010+Real'])} | 21+ {_f(s['2021+'])} | Hold {_f(s['2025-26Hold'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}% | Reb {r['rebal_per_year']}")

    print("\n=== MECHANISM ABLATION SUMMARY ===")
    for k, info in summary["ablation_summary"].items():
        t10 = info["top_10p"]
        t05 = info["top_05p"]
        print(f"  {k:12s}: n={info['count']:4d} | med 10+ {info['median_10p_cagr']:5.1f}%/{info['median_10p_mdd']:4.1f}% | top 10+ {t10['cagr_pct']:5.1f}%/{t10['mdd_pct']:4.1f}% | 05+ {t05['total_ret_pct']:+5.1f}% | {info['top_label']}")

    print("\n=== EXPANDING WALK-FORWARD OOS (2014-2026, Zero Synthetic SOXL Bars) ===")
    for k, wf in summary["walk_forward"].items():
        ws = wf["splits"]
        print(f"  {k:18s}: 14+WF {_f(ws['2014+WF'])} | 21+ {_f(ws['2021+'])} | Hold {_f(ws['2025-26Hold'])} | YTD {ws['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {ws['2026-05-01+']['total_ret_pct']:+5.1f}%/{ws['2026-05-01+']['mdd_pct']:4.1f}%")
        print("    picks:", [(p["year"], p["picked"][:42]) for p in wf["yearly_picks"]])

    print("\n=== EXECUTION AUDITS (2bp / 5bp / 10bp / Open 5bp + Top DDs) ===")
    for a in summary["execution_audits"]:
        print(f"\n[{a['tag']}] {a['label']} (Reb {a['rebal_per_year']}/yr, 05+ trades={a['trades_2026_05_plus']})")
        for ek in ("close_2bp", "close_5bp", "close_10bp", "open_5bp"):
            s = a[ek]
            print(f"  {ek:10s}: 07+ {_f(s['2007+All'])} | 10+ {_f(s['2010+Real'])} | 21+ {_f(s['2021+'])} | YTD {s['2026-YTD']['total_ret_pct']:+5.1f}% | 05-01 {s['2026-05-01+']['total_ret_pct']:+5.1f}%/{s['2026-05-01+']['mdd_pct']:4.1f}%")
        pr = a["pure_real_2010_04"]
        print(f"  pure_real : 10-04+ {_f(pr['2010-04+'])} | 05-01+ {pr['2026-05-01+']['total_ret_pct']:+5.1f}%")
        print("  top_dd_10+:", " | ".join(f"{d['mdd_pct']}%({d['peak_date']}->{d['trough_date']}->{d['recovery_date'] or 'open'})" for d in a["top_dd_real"]))
        print("  top_dd_20y:", " | ".join(f"{d['mdd_pct']}%({d['peak_date']}->{d['trough_date']}->{d['recovery_date'] or 'open'})" for d in a["top_dd_20y"]))


def main() -> None:
    p = argparse.ArgumentParser(description="SOXL vs TQQQ mechanism optimization study.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = p.parse_args()
    summary = run_study(Path(args.data_dir), save_json=True)
    print_report(summary)


if __name__ == "__main__":
    main()
