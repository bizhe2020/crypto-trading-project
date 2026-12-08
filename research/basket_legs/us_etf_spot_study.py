"""美股现货 ETF 版趋势篮子研究（QQQ SMA200 + GLD V5，闲置资金进 SHY / BIL）。

对比当前 OKX 永续篮子（QQQ 1.5x + GLD 0.6x）与美股现货 / 适度融资方案：
  * 严格无前视：t 日收盘计算信号（total-return adjclose），t+1 日开盘（tr_open）成交。
  * 含分红再投资总回报：tr_open = open * adjclose / close，tr_low = low * adjclose / close，tr_close = adjclose。
  * 闲置现金（如空仓期或单腿空仓期）自动扫入 SHY / BIL 吃短债收益。
  * 融资仅对实际借入金额 borrowed = max(0, -cash_balance) 计息，并按每日盘中最低价校验 25% / 30% 维持保证金。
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

import research.time_in_market.explore as E  # noqa: E402
import research.time_in_market.sim_basket_liquidation as S  # noqa: E402
from strategy.trend_vote import signal_target, vote_target  # noqa: E402

NY = "America/New_York"
DEFAULT_DATA_DIR = ROOT / "var" / "tmp" / "us_etf_spot"


def load_tr_daily(path: Path) -> pd.DataFrame:
    """加载带 adjclose 的日线 feather，并生成含分红总回报口径的 tr_open/tr_low/tr_close。"""
    df = pd.read_feather(path).copy()
    df["day"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(NY).dt.normalize().dt.tz_localize(None)
    df = df.sort_values("date", kind="mergesort").drop_duplicates("day", keep="last").set_index("day").sort_index()
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    adjclose = pd.to_numeric(df["adjclose"], errors="coerce").astype(float)
    factor = np.where(close > 0, adjclose / close, 1.0)
    out = pd.DataFrame(
        {
            "open": pd.to_numeric(df["open"], errors="coerce").astype(float),
            "high": pd.to_numeric(df["high"], errors="coerce").astype(float),
            "low": pd.to_numeric(df["low"], errors="coerce").astype(float),
            "close": close,
            "adjclose": adjclose,
            "tr_open": pd.to_numeric(df["open"], errors="coerce").astype(float) * factor,
            "tr_low": pd.to_numeric(df["low"], errors="coerce").astype(float) * factor,
            "tr_close": adjclose,
        },
        index=df.index,
    )
    return out.dropna(subset=["open", "low", "close", "adjclose", "tr_open", "tr_low", "tr_close"])


def load_irx_rate(path: Path, index: pd.DatetimeIndex, spread: float = 0.0) -> pd.Series:
    """加载 ^IRX（13 周美债年化利率，% 单位），滞后 1 个交易日以消除前视，并加上券商点差。"""
    df = load_tr_daily(path)
    rate = (df["close"] / 100.0).shift(1)
    aligned = rate.reindex(index).ffill().bfill().fillna(0.0).clip(lower=0.0)
    return (aligned + float(spread)).clip(lower=0.0)


def _cap_unlevered_buys(
    buys: dict[str, float],
    avail_cash: float,
    fee_rate: float,
) -> dict[str, float]:
    """纯现货（multiplier <= 1.0）按可用现金等比例裁剪买单，避免 2bp 手续费产生虚假负现金。"""
    total_need = sum(buys.values()) * (1.0 + fee_rate)
    if total_need <= avail_cash or total_need <= 0:
        return buys
    scale = max(0.0, avail_cash / total_need)
    return {k: v * scale for k, v in buys.items()}


def simulate_us_etf_basket(
    risk_dfs: dict[str, pd.DataFrame],
    votes_shifted: dict[str, pd.Series],
    cash_df: pd.DataFrame | None,
    weights: dict[str, float],
    *,
    multiplier: float = 1.0,
    band: float = 0.10,
    fee_bps: float = 2.0,
    margin_rate_series: pd.Series | float = 0.0,
    maint_margin_frac: float = 0.25,
) -> dict[str, Any]:
    """严格无前视日频模拟美股 ETF 现货 / 适度融资篮子。

    votes_shifted 须已在外部按 t 收盘 → t+1 开盘完成 shift(1)。
    """
    if not risk_dfs:
        raise ValueError("risk_dfs cannot be empty")
    cal = None
    for df in risk_dfs.values():
        cal = df.index if cal is None else cal.intersection(df.index)
    if cash_df is not None:
        cal = cal.intersection(cash_df.index)
    cal = cal.sort_values()
    if len(cal) == 0:
        raise ValueError("empty common trading calendar")

    if isinstance(margin_rate_series, pd.Series):
        rates = margin_rate_series.reindex(cal).ffill().bfill().fillna(0.0).clip(lower=0.0)
    else:
        rates = pd.Series(max(0.0, float(margin_rate_series)), index=cal)

    cal_s = pd.Series(cal, index=cal)
    gaps = (cal_s.shift(-1) - cal_s).dt.days.fillna(1.0).clip(lower=1.0, upper=5.0)
    fee_rate = float(fee_bps) * 1e-4

    shares: dict[str, float] = {n: 0.0 for n in risk_dfs}
    cash_shares = 0.0
    cash_balance = 1.0
    prev_cash_c = 0.0

    cum_interest = 0.0
    cum_fees = 0.0
    cum_cash_etf_pnl = 0.0
    rebal_days = 0
    margin_calls_25: list[str] = []
    margin_calls_30: list[str] = []
    eq_list: list[float] = []
    borrowed_list: list[float] = []
    gross_expo_list: list[float] = []

    for day in cal:
        open_px = {n: float(risk_dfs[n].at[day, "tr_open"]) for n in risk_dfs}
        low_px = {n: float(risk_dfs[n].at[day, "tr_low"]) for n in risk_dfs}
        close_px = {n: float(risk_dfs[n].at[day, "tr_close"]) for n in risk_dfs}

        cash_o = float(cash_df.at[day, "tr_open"]) if cash_df is not None else 0.0
        cash_lo = float(cash_df.at[day, "tr_low"]) if cash_df is not None else 0.0
        cash_c = float(cash_df.at[day, "tr_close"]) if cash_df is not None else 0.0

        risk_mv_open = sum(shares[n] * open_px[n] for n in risk_dfs)
        cash_etf_mv_open = cash_shares * cash_o if cash_df is not None else 0.0
        equity_open = cash_balance + risk_mv_open + cash_etf_mv_open
        if cash_df is not None and cash_shares > 0.0 and prev_cash_c > 0.0:
            cum_cash_etf_pnl += cash_shares * (cash_o - prev_cash_c)

        # 1) 计算各风险腿目标变动（先卖后买）
        sells: dict[str, float] = {}
        buys: dict[str, float] = {}
        for n in risk_dfs:
            v = float(votes_shifted[n].get(day, 0.0))
            if np.isnan(v):
                v = 0.0
            v = max(0.0, min(1.0, v))
            full_leg = float(multiplier) * max(equity_open, 0.0) * float(weights[n])
            target = full_leg * v
            cur_notional = shares[n] * open_px[n]
            if v <= 0.0 and shares[n] > 0.0:
                sells[n] = cur_notional
            elif v > 0.0 and (shares[n] == 0.0 or abs(target - cur_notional) > band * full_leg):
                delta = target - cur_notional
                if delta < 0:
                    sells[n] = -delta
                elif delta > 0:
                    buys[n] = delta

        traded_risk_today = bool(sells or buys)
        for n, amt in sells.items():
            amt = min(amt, shares[n] * open_px[n])
            fee = amt * fee_rate
            cash_balance += amt - fee
            cum_fees += fee
            if amt >= shares[n] * open_px[n] - 1e-12:
                shares[n] = 0.0
            else:
                shares[n] -= amt / open_px[n]

        if buys and multiplier <= 1.0 + 1e-12:
            avail_for_risk = cash_balance + (cash_etf_mv_open * (1.0 - fee_rate) if cash_df is not None else 0.0)
            buys = _cap_unlevered_buys(buys, max(0.0, avail_for_risk), fee_rate)

        for n, amt in buys.items():
            if amt <= 1e-12:
                continue
            fee = amt * fee_rate
            cash_balance -= amt + fee
            cum_fees += fee
            shares[n] += amt / open_px[n]

        if traded_risk_today:
            rebal_days += 1

        # 2) 闲置资金自动扫入 SHY / BIL（绝不一边持现金 ETF 一边借融资）
        if cash_df is not None and cash_o > 0.0:
            risk_notional_after = sum(shares[n] * open_px[n] for n in risk_dfs)
            cash_target = max(0.0, equity_open - risk_notional_after)
            cur_cash_etf = cash_shares * cash_o
            if cash_target <= 1e-12 and cash_shares > 0.0:
                proceeds = cur_cash_etf
                fee = proceeds * fee_rate
                cash_balance += proceeds - fee
                cum_fees += fee
                cum_cash_etf_pnl -= fee
                cash_shares = 0.0
            elif cash_balance < -1e-12 and cash_shares > 0.0:
                sell_to_zero = -cash_balance / max(1.0 - fee_rate, 1e-9)
                sell_to_target = (
                    max(0.0, cur_cash_etf - cash_target)
                    if abs(cash_target - cur_cash_etf) > 0.02 * max(equity_open, 1e-9)
                    else 0.0
                )
                sell_c = min(cur_cash_etf, max(sell_to_zero, sell_to_target))
                if sell_c > 1e-12:
                    fee = sell_c * fee_rate
                    cash_balance += sell_c - fee
                    cum_fees += fee
                    cum_cash_etf_pnl -= fee
                    if sell_c >= cur_cash_etf - 1e-12:
                        cash_shares = 0.0
                    else:
                        cash_shares = max(0.0, cash_shares - sell_c / cash_o)
            elif cash_target > 1e-12 and (
                (cash_shares == 0.0 and cash_target > 0.02 * max(equity_open, 1e-9))
                or abs(cash_target - cur_cash_etf) > 0.02 * max(equity_open, 1e-9)
            ):
                delta_c = cash_target - cur_cash_etf
                if delta_c > 0.0:
                    max_affordable = max(0.0, cash_balance / (1.0 + fee_rate))
                    buy_c = min(delta_c, max_affordable)
                    if buy_c > 1e-12:
                        fee = buy_c * fee_rate
                        cash_balance -= buy_c + fee
                        cum_fees += fee
                        cum_cash_etf_pnl -= fee
                        cash_shares += buy_c / cash_o
                else:
                    sell_c = min(-delta_c, cur_cash_etf)
                    if sell_c > 1e-12:
                        fee = sell_c * fee_rate
                        cash_balance += sell_c - fee
                        cum_fees += fee
                        cum_cash_etf_pnl -= fee
                        cash_shares = max(0.0, cash_shares - sell_c / cash_o)

        if abs(cash_balance) < 1e-12:
            cash_balance = 0.0
        borrowed = max(0.0, -cash_balance)

        # 3) 盘中最低价维持保证金检查
        if borrowed > 0.0:
            mv_low = sum(shares[n] * low_px[n] for n in risk_dfs) + (cash_shares * cash_lo if cash_df is not None else 0.0)
            eq_low = cash_balance + mv_low
            if mv_low > 0.0:
                margin_ratio = eq_low / mv_low
                day_str = str(day.date())
                if margin_ratio < maint_margin_frac:
                    margin_calls_25.append(day_str)
                if margin_ratio < 0.30:
                    margin_calls_30.append(day_str)

        # 4) 收盘计息与市值结算
        if borrowed > 0.0:
            rate_today = float(rates.at[day])
            gap = float(gaps.at[day])
            interest = borrowed * (rate_today / 365.0) * gap
            cash_balance -= interest
            cum_interest += interest

        if cash_df is not None and cash_shares > 0.0:
            cum_cash_etf_pnl += cash_shares * (cash_c - cash_o)
            prev_cash_c = cash_c
        else:
            prev_cash_c = 0.0

        mv_close = sum(shares[n] * close_px[n] for n in risk_dfs) + (cash_shares * cash_c if cash_df is not None else 0.0)
        eq_close = cash_balance + mv_close
        eq_list.append(eq_close)
        borrowed_list.append(borrowed)
        gross_expo_list.append(mv_close / eq_close if eq_close > 0 else 0.0)

    eq_series = pd.Series(eq_list, index=cal, name="equity")
    borrowed_series = pd.Series(borrowed_list, index=cal, name="borrowed")
    gross_expo = pd.Series(gross_expo_list, index=cal, name="gross_exposure")
    return {
        "equity": eq_series,
        "borrowed": borrowed_series,
        "gross_exposure": gross_expo,
        "rebal_days": rebal_days,
        "years_total": max((cal[-1] - cal[0]).days / 365.25, 1e-9),
        "cum_interest": cum_interest,
        "cum_fees": cum_fees,
        "cum_cash_etf_pnl": cum_cash_etf_pnl,
        "margin_calls_25": margin_calls_25,
        "margin_calls_30": margin_calls_30,
    }


def period_metrics(eq: pd.Series, start: str, end: str | None = None) -> dict[str, Any]:
    """计算指定时间窗内的总收益、CAGR、最大回撤、Calmar 和年化夏普。"""
    sub = eq[eq.index >= pd.Timestamp(start)]
    if end is not None:
        sub = sub[sub.index <= pd.Timestamp(end)]
    sub = sub.dropna()
    if len(sub) < 2:
        return {"total_ret_pct": None, "cagr_pct": None, "mdd_pct": None, "calmar": None, "sharpe": None}
    norm = sub / sub.iloc[0]
    days = max((norm.index[-1] - norm.index[0]).days, 1)
    years = days / 365.25
    total_ret = float(norm.iloc[-1] - 1.0)
    cagr = float(norm.iloc[-1] ** (1.0 / years) - 1.0) if norm.iloc[-1] > 0 else -1.0
    mdd = float((1.0 - norm / norm.cummax()).max())
    rets = norm.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252.0)) if rets.std() > 0 else None
    return {
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(cagr / mdd, 2) if mdd > 0 else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
    }


def simulate_monthly_buy_hold(
    dfs: dict[str, pd.DataFrame],
    weights: dict[str, float],
    fee_bps: float = 2.0,
) -> pd.Series:
    """多资产总回报买入持有基准（月度再平衡）。"""
    cal = None
    for df in dfs.values():
        cal = df.index if cal is None else cal.intersection(df.index)
    cal = cal.sort_values()
    rets = {n: dfs[n]["tr_close"].reindex(cal).pct_change().fillna(0.0) for n in dfs}
    fee = fee_bps * 1e-4
    alloc = {n: float(weights[n]) for n in dfs}
    eq = 1.0
    prev_m = None
    vals = []
    for d in cal:
        next_alloc = {n: alloc[n] * (1.0 + float(rets[n].at[d])) for n in dfs}
        eq = sum(next_alloc.values())
        if prev_m is not None and d.month != prev_m:
            turn = sum(abs(next_alloc[n] - eq * weights[n]) for n in dfs)
            eq -= turn * fee
            alloc = {n: eq * weights[n] for n in dfs}
        else:
            alloc = next_alloc
        prev_m = d.month
        vals.append(eq)
    return pd.Series(vals, index=cal)


def run_okx_benchmark(qqq_df: pd.DataFrame, gld_df: pd.DataFrame) -> dict[str, Any]:
    """复用 sim_basket_liquidation.py 在同区间上跑当前 OKX 实盘口径（QQQ 1.5x + GLD 0.6x，5x 逐仓，8bp，5.2%/9.6%）。"""
    legs = {
        "QQQ": qqq_df[["open", "high", "low", "close"]].copy(),
        "GLD": gld_df[["open", "high", "low", "close"]].copy(),
    }
    for n in legs:
        legs[n].index = legs[n].index.tz_localize("UTC")
    end = min(d.index[-1] for d in legs.values())
    cal = pd.date_range(pd.Timestamp("2005-01-03", tz="UTC"), end, freq="1D")
    v_qqq = signal_target(legs["QQQ"]["close"], "sma200").shift(1).fillna(0.0)
    v_gld = vote_target(legs["GLD"]["close"]).shift(1).fillna(0.0)
    kmax = 1.5
    votes = {"QQQ": v_qqq * (1.5 / kmax), "GLD": v_gld * (0.6 / kmax)}
    E.LONG_FUNDING_PER_DAY = {"QQQ": 0.052 / 365.0, "GLD": 0.096 / 365.0}
    res = S.simulate(legs, votes, None, cal, k=kmax, lev=5.0, weight=1.0)
    eq = res["equity"].dropna()
    eq.index = eq.index.tz_localize(None)
    # 采样回交易日，便于 period_metrics 口径一致（Sharpe 按交易日算）
    trade_idx = qqq_df.index.intersection(gld_df.index)
    eq_trade = eq.reindex(trade_idx).dropna()
    return {"equity": eq_trade, "liquidations": res["liquidations"]}


def run_study(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    qqq = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    gld = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    shy = load_tr_daily(data_dir / "SHY-1d-tr.feather")
    bil = load_tr_daily(data_dir / "BIL-1d-tr.feather")

    # 用总回报 adjclose 计算趋势信号（与价格口径作敏感性对照）
    v_qqq_tr = signal_target(qqq["tr_close"], "sma200").shift(1).fillna(0.0)
    v_gld_tr = vote_target(gld["tr_close"]).shift(1).fillna(0.0)
    v_qqq_raw = signal_target(qqq["close"], "sma200").shift(1).fillna(0.0)
    v_gld_raw = vote_target(gld["close"]).shift(1).fillna(0.0)

    irx_ibkr = load_irx_rate(data_dir / "IRX-1d-tr.feather", qqq.index, spread=0.015)
    irx_hk = load_irx_rate(data_dir / "IRX-1d-tr.feather", qqq.index, spread=0.035)

    # 敏感性检查：adjclose vs close 信号在 2007+ 的一致率
    m07 = qqq.index >= pd.Timestamp("2007-01-01")
    qqq_agree = float((v_qqq_tr[m07] == v_qqq_raw[m07]).mean() * 100.0)
    gld_agree = float((v_gld_tr[m07] == v_gld_raw[m07]).mean() * 100.0)

    # 70/30 纯现货信号敏感性
    sens_tr = simulate_us_etf_basket({"QQQ": qqq, "GLD": gld}, {"QQQ": v_qqq_tr, "GLD": v_gld_tr}, shy, {"QQQ": 0.7, "GLD": 0.3}, multiplier=1.0)
    sens_raw = simulate_us_etf_basket({"QQQ": qqq, "GLD": gld}, {"QQQ": v_qqq_raw, "GLD": v_gld_raw}, shy, {"QQQ": 0.7, "GLD": 0.3}, multiplier=1.0)

    variants_spec: list[tuple[str, dict[str, Any]]] = [
        ("Spot 1.0x: QQQ70/GLD30 + SHY", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.7, "GLD": 0.3}, cash=shy, mult=1.0, rate=0.0)),
        ("Spot 1.0x: QQQ50/GLD50 + SHY", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.5, "GLD": 0.5}, cash=shy, mult=1.0, rate=0.0)),
        ("Spot 1.0x: QQQ100 + SHY", dict(risk={"QQQ": qqq}, w={"QQQ": 1.0}, cash=shy, mult=1.0, rate=0.0)),
        ("Spot 1.0x: QQQ70/GLD30 + BIL (2008+)", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.7, "GLD": 0.3}, cash=bil, mult=1.0, rate=0.0)),
        ("Spot 1.0x: QQQ70/GLD30 + 0% Cash", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.7, "GLD": 0.3}, cash=None, mult=1.0, rate=0.0)),
        ("Margin 1.5x (IBKR IRX+1.5%): QQQ1.05/GLD0.45 + SHY", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.7, "GLD": 0.3}, cash=shy, mult=1.5, rate=irx_ibkr)),
        ("Margin 1.5x (HK IRX+3.5%): QQQ1.05/GLD0.45 + SHY", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.7, "GLD": 0.3}, cash=shy, mult=1.5, rate=irx_hk)),
        ("Margin 1.5x (Fixed 8.0% stress): QQQ1.05/GLD0.45 + SHY", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.7, "GLD": 0.3}, cash=shy, mult=1.5, rate=0.08)),
        ("Margin 2.1x (IBKR IRX+1.5%): QQQ1.5/GLD0.6 + SHY", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.7143, "GLD": 0.2857}, cash=shy, mult=2.1, rate=irx_ibkr)),
        ("Margin 2.1x (HK IRX+3.5%): QQQ1.5/GLD0.6 + SHY", dict(risk={"QQQ": qqq, "GLD": gld}, w={"QQQ": 0.7143, "GLD": 0.2857}, cash=shy, mult=2.1, rate=irx_hk)),
    ]

    windows_std = [("2007+", "2007-01-01", None), ("2012+", "2012-01-01", None), ("2021+", "2021-01-01", None), ("2026-05+", "2026-05-01", "2026-12-04")]
    windows_bil = [("2008+", "2008-01-01", None), ("2012+", "2012-01-01", None), ("2021+", "2021-01-01", None), ("2026-05+", "2026-05-01", "2026-12-04")]

    results: list[dict[str, Any]] = []
    for name, sp in variants_spec:
        votes = {n: (v_qqq_tr if n == "QQQ" else v_gld_tr) for n in sp["risk"]}
        sim = simulate_us_etf_basket(
            sp["risk"],
            votes,
            sp["cash"],
            sp["w"],
            multiplier=sp["mult"],
            margin_rate_series=sp["rate"],
        )
        eq = sim["equity"]
        win_list = windows_bil if "BIL" in name else windows_std
        metrics_by_win = {wname: period_metrics(eq, st, ed) for wname, st, ed in win_list}
        # 对照 BIL 时也给 SHY 补一份 2008+
        if "QQQ70/GLD30 + SHY" in name:
            metrics_by_win["2008+"] = period_metrics(eq, "2008-01-01", None)
        results.append(
            {
                "name": name,
                "metrics": metrics_by_win,
                "rebal_days_per_year": round(sim["rebal_days"] / sim["years_total"], 1),
                "rebal_days_total": sim["rebal_days"],
                "avg_gross_expo": round(float(sim["gross_exposure"].mean()), 2),
                "max_borrowed_eq_ratio": round(float((sim["borrowed"] / eq.clip(lower=1e-9)).max()), 2),
                "margin_calls_25": len(sim["margin_calls_25"]),
                "margin_calls_30": len(sim["margin_calls_30"]),
                "cum_interest_eq_mult": round(sim["cum_interest"], 3),
                "cum_cash_etf_pnl_mult": round(sim["cum_cash_etf_pnl"], 3),
            }
        )

    # 基准
    okx = run_okx_benchmark(qqq, gld)
    results.append(
        {
            "name": "OKX Perp Current: QQQ1.5/GLD0.6 (5.2%/9.6%, 8bp)",
            "metrics": {wname: period_metrics(okx["equity"], st, ed) for wname, st, ed in windows_std},
            "liquidations": len(okx["liquidations"]),
        }
    )
    qqq_bh = qqq["tr_close"] / qqq["tr_close"].iloc[0]
    results.append(
        {
            "name": "QQQ 1x Buy & Hold (Total Return)",
            "metrics": {wname: period_metrics(qqq_bh, st, ed) for wname, st, ed in windows_std},
        }
    )
    bh_7030 = simulate_monthly_buy_hold({"QQQ": qqq, "GLD": gld}, {"QQQ": 0.7, "GLD": 0.3})
    results.append(
        {
            "name": "QQQ70/GLD30 Buy & Hold (Monthly Rebal, TR)",
            "metrics": {wname: period_metrics(bh_7030, st, ed) for wname, st, ed in windows_std},
        }
    )

    summary = {
        "data_end": str(qqq.index[-1].date()),
        "signal_sensitivity_adj_vs_raw": {
            "qqq_sma200_agree_pct_2007plus": round(qqq_agree, 2),
            "gld_v5_agree_pct_2007plus": round(gld_agree, 2),
            "qqq70_gld30_shy_tr_2007plus": period_metrics(sens_tr["equity"], "2007-01-01"),
            "qqq70_gld30_shy_raw_2007plus": period_metrics(sens_raw["equity"], "2007-01-01"),
        },
        "irx_latest_pct": round(float(load_tr_daily(data_dir / "IRX-1d-tr.feather")["close"].iloc[-1]), 2),
        "variants": results,
    }

    if save_json:
        out_path = data_dir / "study_summary.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary


def _fmt_win(m: dict[str, Any]) -> str:
    if m.get("cagr_pct") is None:
        return "N/A".center(21)
    return f"{m['cagr_pct']:5.1f}%/{m['mdd_pct']:4.1f}%/{m['calmar']:4.2f}"


def print_report(summary: dict[str, Any]) -> None:
    print(f"Data end: {summary['data_end']}  |  Latest ^IRX: {summary['irx_latest_pct']:.2f}%")
    sens = summary["signal_sensitivity_adj_vs_raw"]
    print(
        f"Signal sensitivity (adjclose vs raw close, 2007+): QQQ agree={sens['qqq_sma200_agree_pct_2007plus']}%, "
        f"GLD agree={sens['gld_v5_agree_pct_2007plus']}% | "
        f"70/30+SHY TR={sens['qqq70_gld30_shy_tr_2007plus']['cagr_pct']}%/{sens['qqq70_gld30_shy_tr_2007plus']['mdd_pct']}% vs "
        f"RAW={sens['qqq70_gld30_shy_raw_2007plus']['cagr_pct']}%/{sens['qqq70_gld30_shy_raw_2007plus']['mdd_pct']}%"
    )
    print()
    hdr = f"{'Variant':54s} {'2007+ (or 08+)':>19s}  {'2012+':>19s}  {'2021+':>19s}  {'26-05..12-04':>13s}  {'Reb/yr':>6s} {'MC25/30':>7s}"
    print(hdr)
    print(f"{'':54s} {'CAGR / MDD / Calmar':>19s}  {'CAGR / MDD / Calmar':>19s}  {'CAGR / MDD / Calmar':>19s}  {'Ret / MDD':>13s}")
    print("-" * len(hdr))
    for row in summary["variants"]:
        m = row["metrics"]
        w1 = _fmt_win(m.get("2007+") or m.get("2008+", {}))
        w2 = _fmt_win(m.get("2012+", {}))
        w3 = _fmt_win(m.get("2021+", {}))
        m4 = m.get("2026-05+", {})
        w4 = f"{m4['total_ret_pct']:+5.1f}%/{m4['mdd_pct']:4.1f}%" if m4.get("total_ret_pct") is not None else "N/A"
        reb = f"{row['rebal_days_per_year']:5.1f}" if "rebal_days_per_year" in row else "   - "
        mc = f"{row['margin_calls_25']}/{row['margin_calls_30']}" if "margin_calls_25" in row else "  -"
        print(f"{row['name']:54s} {w1:>19s}  {w2:>19s}  {w3:>19s}  {w4:>13s}  {reb:>6s} {mc:>7s}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest US ETF Spot/Margin Basket vs OKX Perp Basket.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    summary = run_study(Path(args.data_dir), save_json=not args.no_save)
    print_report(summary)


if __name__ == "__main__":
    main()
