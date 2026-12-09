#!/usr/bin/env python3
"""只读生成美股现货 ETF 版趋势篮子每日信号与股数调仓清单（QQQ SMA200 + GLD V5 + SHY/BIL）。

用法示例：
  python3 scripts/ops/us_etf_signal.py --capital 10000
  python3 scripts/ops/us_etf_signal.py --capital 10000 --multiplier 1.5 --cash-etf BIL
  python3 scripts/ops/us_etf_signal.py --capital 10000 --cur-qqq 0 --cur-gld 0 --cur-cash 120 --json
  python3 scripts/ops/us_etf_signal.py --profile mdd30 --capital 10000
  python3 scripts/ops/us_etf_signal.py --profile broker_tqqq --capital 100000 --gold-etf UGL
  python3 scripts/ops/us_etf_signal.py --profile broker_soxl --capital 100000 --soxl-mode strict
  python3 scripts/ops/us_etf_signal.py --profile broker_relay --capital 100000
  python3 scripts/ops/us_etf_signal.py --profile broker_relay --relay-mode ultra --capital 100000
  python3 scripts/ops/us_etf_signal.py --profile broker_relay --relay-mode lowdd --capital 100000
  python3 scripts/ops/us_etf_signal.py --profile broker_relay --relay-mode max_wealth --capital 100000
  python3 scripts/ops/us_etf_signal.py --profile broker_relay --relay-mode strict --capital 100000
  python3 scripts/ops/us_etf_signal.py --refresh-via-tokyo --profile broker_tqqq --capital 100000
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.fp_unified_first_principles import compute_fp_live_signals  # noqa: E402
from research.basket_legs.fp_v3_unified_pareto import (  # noqa: E402
    FP_V3_MODES,
    compute_fp_v3_live_signals,
)
from research.basket_legs.fp_v4_critical_audit_and_engine import (  # noqa: E402
    V4_PRESETS,
    compute_v4_live_signal,
)
from research.basket_legs.hidden_risks_10x_shield_study import (  # noqa: E402
    build_fortress_core_weights,
    compute_rolling_dd_multiplier,
    map_to_1x_spot_replica,
)
from research.basket_legs.mdd30_optimizer import compute_vol, load_fred_t1  # noqa: E402
from research.basket_legs.qqq_shy_param_search import (  # noqa: E402
    _sma200_hysteresis_off,
    load_dgs2_t1,
)
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR, load_tr_daily  # noqa: E402
from strategy.trend_vote import SIGNAL_RULES, signal_target, vote_components, vote_target  # noqa: E402

TOKYO_HOST = "root@23.106.133.251"
TOKYO_DIR = "/root/projects/crypto-trading-releases/router-risk-20260603_1a2a61f"


def refresh_data_via_tokyo(data_dir: Path) -> None:
    """只读经由东京服务器拉取最新美股日线 feather 到本地缓存目录。"""
    data_dir.mkdir(parents=True, exist_ok=True)
    remote_script = f"""set -euo pipefail
cd '{TOKYO_DIR}'
mkdir -p /tmp/us_etf_spot_fetch
.venv/bin/python - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests
from zoneinfo import ZoneInfo
from bot.trend_basket_executor import completed_daily_bars

NY = ZoneInfo("America/New_York")
OUT = Path("/tmp/us_etf_spot_fetch")
sess = requests.Session()
sess.headers.update({{"User-Agent": "Mozilla/5.0"}})
now = datetime.now(timezone.utc)
start_ts = int(datetime(2005, 1, 1, tzinfo=timezone.utc).timestamp())
end_ts = int(now.timestamp())

for yahoo_sym, out_name in [("QQQ", "QQQ"), ("XLK", "XLK"), ("GLD", "GLD"), ("SHY", "SHY"), ("BIL", "BIL"), ("TLT", "TLT"), ("TQQQ", "TQQQ"), ("TECL", "TECL"), ("QLD", "QLD"), ("PSQ", "PSQ"), ("UGL", "UGL"), ("TMF", "TMF"), ("SOXL", "SOXL"), ("SOXX", "SOXX"), ("^IRX", "IRX"), ("^VIX", "VIX"), ("^VIX3M", "VIX3M")]:
    r = sess.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{{yahoo_sym}}",
        params={{"period1": start_ts, "period2": end_ts, "interval": "1d", "includeAdjustedClose": "true", "events": "div,splits"}},
        timeout=30,
    )
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    ac = (res["indicators"].get("adjclose") or [{{}}])[0].get("adjclose")
    vol = q.get("volume") or [0.0] * len(ts)
    df = pd.DataFrame({{
        "date": pd.to_datetime(ts, unit="s", utc=True),
        "open": pd.to_numeric(pd.Series(q.get("open")), errors="coerce"),
        "high": pd.to_numeric(pd.Series(q.get("high")), errors="coerce"),
        "low": pd.to_numeric(pd.Series(q.get("low")), errors="coerce"),
        "close": pd.to_numeric(pd.Series(q.get("close")), errors="coerce"),
        "adjclose": pd.to_numeric(pd.Series(ac), errors="coerce"),
        "volume": pd.to_numeric(pd.Series(vol), errors="coerce").fillna(0.0),
    }}).dropna(subset=["date", "open", "high", "low", "close", "adjclose"]).sort_values("date").reset_index(drop=True)
    df = completed_daily_bars(df, now, close_buffer_minutes=15)
    df["_day"] = df["date"].dt.tz_convert(NY).dt.date
    df = df.sort_values("date", kind="mergesort").drop_duplicates("_day", keep="last").drop(columns=["_day"]).reset_index(drop=True)
    df[["date", "open", "high", "low", "close", "adjclose", "volume"]].to_feather(OUT / f"{{out_name}}-1d-tr.feather")

fred_resp = sess.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2", timeout=30)
fred_resp.raise_for_status()
(OUT / "DGS2.csv").write_text(fred_resp.text, encoding="utf-8")

fred10_resp = sess.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10", timeout=30)
fred10_resp.raise_for_status()
(OUT / "DGS10.csv").write_text(fred10_resp.text, encoding="utf-8")
PY"""
    subprocess.run(
        ["ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", TOKYO_HOST, "bash", "-s"],
        input=remote_script,
        text=True,
        check=True,
    )
    try:
        subprocess.run(
            ["scp", "-q", f"{TOKYO_HOST}:/tmp/us_etf_spot_fetch/*.feather", f"{TOKYO_HOST}:/tmp/us_etf_spot_fetch/DGS2.csv", f"{TOKYO_HOST}:/tmp/us_etf_spot_fetch/DGS10.csv", str(data_dir) + "/"],
            check=True,
        )
    finally:
        subprocess.run(
            ["ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", TOKYO_HOST, "rm -rf /tmp/us_etf_spot_fetch"],
            check=False,
        )


def compute_etf_signals(data_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """从本地总回报 feather 计算最新已收盘日线信号与原始收盘价。"""
    qqq_df = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    gld_df = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    shy_df = load_tr_daily(data_dir / "SHY-1d-tr.feather")
    bil_df = load_tr_daily(data_dir / "BIL-1d-tr.feather")

    q_tr = qqq_df["tr_close"]
    q_vote = float(signal_target(q_tr, "sma200").iloc[-1])
    q_sma200 = float(q_tr.rolling(200).mean().iloc[-1])
    q_parts = vote_components(q_tr)

    g_tr = gld_df["tr_close"]
    g_vote = float(signal_target(g_tr, "v5").iloc[-1])
    g_parts = vote_components(g_tr)

    signals = {
        "QQQ": {
            "signal_date": str(qqq_df.index[-1].date()),
            "close": round(float(qqq_df["close"].iloc[-1]), 2),
            "sma200": round(q_sma200, 2),
            "vote": round(q_vote, 4),
            "rule": "sma200",
            "rules": {k: int(q_parts[k].iloc[-1]) for k in SIGNAL_RULES["sma200"][1]},
        },
        "GLD": {
            "signal_date": str(gld_df.index[-1].date()),
            "close": round(float(gld_df["close"].iloc[-1]), 2),
            "sma200": round(float(g_tr.rolling(200).mean().iloc[-1]), 2),
            "vote": round(g_vote, 4),
            "rule": "v5",
            "rules": {k: int(g_parts[k].iloc[-1]) for k in SIGNAL_RULES["v5"][1]},
        },
    }
    prices = {
        "QQQ": float(qqq_df["close"].iloc[-1]),
        "GLD": float(gld_df["close"].iloc[-1]),
        "SHY": float(shy_df["close"].iloc[-1]),
        "BIL": float(bil_df["close"].iloc[-1]),
    }
    return signals, prices


def compute_mdd30_signals(
    data_dir: Path,
    *,
    qqq_tv: float = 0.30,
    gld_tv: float = 0.10,
    sma_buf: float = 0.03,
    off_mult: float = 0.50,
    dgs_window: int = 105,
    dgs_thresh_bp: float = 55.0,
    vix_ts_thresh: float = 1.00,
    max_gross_lev: float = 2.0,
) -> tuple[dict[str, Any], dict[str, float]]:
    """计算 MDD<=30% 冠军策略 (F2-Opt) 的最新收盘信号与无前视目标权重。"""
    qqq_df = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    gld_df = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    shy_df = load_tr_daily(data_dir / "SHY-1d-tr.feather")
    bil_df = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    vix_df = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_df = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")

    cal = qqq_df.index.intersection(gld_df.index).intersection(shy_df.index).sort_values()
    if len(cal) == 0:
        raise ValueError("empty common calendar for QQQ/GLD/SHY")

    qqq_c = qqq_df["tr_close"].reindex(cal)
    gld_c = gld_df["tr_close"].reindex(cal)

    dgs_t1 = load_dgs2_t1(data_dir / "DGS2.csv", cal)
    dgs_delta_bp = (dgs_t1 - dgs_t1.shift(dgs_window)) * 100.0
    vix_ts = (vix_df["close"] / vix3m_df["close"]).reindex(cal).ffill()

    q_rv12 = compute_vol(qqq_c, "rv12").to_numpy(dtype=float)
    q_sma200 = qqq_c.rolling(200).mean().to_numpy(dtype=float)
    q_off = _sma200_hysteresis_off(qqq_c, sma_buf)
    q_brake = ((dgs_delta_bp > dgs_thresh_bp).fillna(False) | (vix_ts > vix_ts_thresh).fillna(False)).to_numpy(dtype=bool)

    wq_raw = np.where((~np.isnan(q_sma200)) & (q_rv12 > 0.0), float(qqq_tv) / np.where(q_rv12 > 0.0, q_rv12, 1.0), 0.0)
    wq_base = np.clip(wq_raw, 0.0, float(max_gross_lev))
    wq_arr = np.where(q_brake, 0.0, np.where(q_off, wq_base * float(off_mult), wq_base))

    g_v5 = vote_target(gld_c).to_numpy(dtype=float)
    g_rv20 = compute_vol(gld_c, "rv20").to_numpy(dtype=float)
    wg_raw = np.where(g_rv20 > 0.0, float(gld_tv) / np.where(g_rv20 > 0.0, g_rv20, 1.0), 0.0)
    wg_arr = np.clip(wg_raw, 0.0, 1.0) * g_v5

    wq_last = float(wq_arr[-1])
    wg_last = float(wg_arr[-1])
    tot = wq_last + wg_last
    if tot > float(max_gross_lev) and tot > 0.0:
        scale = float(max_gross_lev) / tot
        wq_last *= scale
        wg_last *= scale

    last_day = cal[-1]
    dgs_val = dgs_delta_bp.iloc[-1]
    vts_val = vix_ts.iloc[-1]

    signals: dict[str, Any] = {
        "QQQ": {
            "signal_date": str(last_day.date()),
            "close": round(float(qqq_df.loc[last_day, "close"]), 2),
            "sma200": round(float(q_sma200[-1]), 2) if np.isfinite(q_sma200[-1]) else None,
            "sma_off": bool(q_off[-1]),
            "rv12": round(float(q_rv12[-1]), 6) if np.isfinite(q_rv12[-1]) else None,
            "dgs_delta_bp": round(float(dgs_val), 2) if pd.notna(dgs_val) else None,
            "vix_ts": round(float(vts_val), 4) if pd.notna(vts_val) else None,
            "brake_active": bool(q_brake[-1]),
            "target_weight": round(wq_last, 8),
            "rule": "f2_mdd30",
        },
        "GLD": {
            "signal_date": str(last_day.date()),
            "close": round(float(gld_df.loc[last_day, "close"]), 2),
            "rv20": round(float(g_rv20[-1]), 6) if np.isfinite(g_rv20[-1]) else None,
            "gld_vote": round(float(g_v5[-1]), 4),
            "target_weight": round(wg_last, 8),
            "rule": "v5_rv20",
        },
    }
    prices = {
        "QQQ": float(qqq_df["close"].iloc[-1]),
        "GLD": float(gld_df["close"].iloc[-1]),
        "SHY": float(shy_df["close"].iloc[-1]),
        "BIL": float(bil_df["close"].iloc[-1]),
    }
    return signals, prices


def _build_dynamic_rebalance_plan(
    *,
    profile: str,
    risk_syms: tuple[str, ...],
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, float],
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
    band_pp: float = 0.25,
    band_down_pp: float | None = None,
    band_up_pp: float | None = None,
    max_gross_lev: float = 2.0,
) -> dict[str, Any]:
    """按动态连续目标权重与死区计算风险资产腿与闲置现金 ETF 的先卖后买整数股清单。"""
    if capital <= 0:
        raise ValueError("capital must be positive")
    if max_gross_lev <= 0:
        raise ValueError("max_gross_lev must be positive")
    cash_sym = cash_etf.upper()
    if cash_sym not in prices or prices[cash_sym] <= 0:
        raise ValueError(f"missing positive price for cash ETF {cash_sym}")
    b_dn = band_pp if band_down_pp is None else float(band_down_pp)
    b_up = band_pp if band_up_pp is None else float(band_up_pp)

    raw_tw = {s: max(0.0, float(signals[s]["target_weight"])) for s in risk_syms}
    tot_tw = sum(raw_tw.values())
    if tot_tw > max_gross_lev and tot_tw > 0.0:
        scale = max_gross_lev / tot_tw
        raw_tw = {s: raw_tw[s] * scale for s in risk_syms}

    cur = {sym: int((current_shares or {}).get(sym, 0)) for sym in list(risk_syms) + [cash_sym]}
    legs_out: dict[str, Any] = {}
    risk_changed = False

    for sym in risk_syms:
        px = float(prices[sym])
        if px <= 0:
            raise ValueError(f"price for {sym} must be positive")
        tw = raw_tw[sym]
        target_usd = capital * tw
        cur_qty = cur[sym]
        cur_usd = cur_qty * px
        cur_w = cur_usd / capital

        if tw <= 0.0:
            target_qty = 0
            delta_qty = -cur_qty
            reason = "rebalance" if delta_qty != 0 else "no_change"
        else:
            desired_qty = math.floor(target_usd / px)
            out_of_band = (cur_w > tw and (cur_w - tw) > b_dn) or (tw > cur_w and (tw - cur_w) > b_up)
            if out_of_band:
                target_qty = desired_qty
                delta_qty = target_qty - cur_qty
                reason = "rebalance" if delta_qty != 0 else "no_change"
            else:
                target_qty = cur_qty
                delta_qty = 0
                reason = "within_band"

        if delta_qty != 0:
            risk_changed = True
        post_usd = target_qty * px
        legs_out[sym] = {
            "target_weight": round(tw, 6),
            "current_weight": round(cur_w, 6),
            "price": round(px, 4),
            "target_usd": round(target_usd, 2),
            "current_shares": cur_qty,
            "target_shares": target_qty,
            "delta_shares": delta_qty,
            "post_usd": round(post_usd, 2),
            "reason": reason,
        }

    risk_post_usd = sum(item["target_shares"] * float(prices[sym]) for sym, item in legs_out.items())
    cash_px = float(prices[cash_sym])
    cur_cash_qty = cur[cash_sym]
    cur_cash_usd = cur_cash_qty * cash_px
    cash_target_usd = max(0.0, capital - risk_post_usd)

    if cash_target_usd <= 0.0:
        target_cash_qty = 0
        delta_cash_qty = -cur_cash_qty
        cash_reason = "rebalance" if delta_cash_qty != 0 else "no_change"
    elif risk_changed or cur_cash_qty == 0 or abs(cash_target_usd - cur_cash_usd) > 0.02 * capital:
        target_cash_qty = math.floor(cash_target_usd / cash_px)
        delta_cash_qty = target_cash_qty - cur_cash_qty
        cash_reason = "rebalance" if delta_cash_qty != 0 else "no_change"
    else:
        target_cash_qty = cur_cash_qty
        delta_cash_qty = 0
        cash_reason = "within_band"

    cash_post_usd = target_cash_qty * cash_px
    total_invested_usd = risk_post_usd + cash_post_usd
    residual_usd = capital - total_invested_usd
    margin_required_usd = max(0.0, total_invested_usd - capital)

    all_items = list(legs_out.items()) + [
        (
            cash_sym,
            {
                "price": round(cash_px, 4),
                "target_usd": round(cash_target_usd, 2),
                "current_shares": cur_cash_qty,
                "target_shares": target_cash_qty,
                "delta_shares": delta_cash_qty,
                "post_usd": round(cash_post_usd, 2),
                "reason": cash_reason,
            },
        )
    ]

    sells = []
    buys = []
    for sym, info in all_items:
        dq = info["delta_shares"]
        if dq < 0:
            sells.append({"side": "SELL", "symbol": sym, "shares": -dq, "est_usd": round(-dq * float(prices[sym]), 2), "price": info["price"]})
        elif dq > 0:
            buys.append({"side": "BUY", "symbol": sym, "shares": dq, "est_usd": round(dq * float(prices[sym]), 2), "price": info["price"]})

    return {
        "profile": profile,
        "capital_usd": round(capital, 2),
        "max_gross_lev": max_gross_lev,
        "band_pp": band_pp,
        "band_down_pp": b_dn,
        "band_up_pp": b_up,
        "cash_etf": cash_sym,
        "signals": signals,
        "legs": legs_out,
        "cash_leg": all_items[-1][1],
        "actions": sells + buys,
        "total_invested_usd": round(total_invested_usd, 2),
        "residual_cash_usd": round(residual_usd, 2),
        "margin_required_usd": round(margin_required_usd, 2),
    }


def build_mdd30_plan(
    *,
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, float],
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
    band_pp: float = 0.25,
    max_gross_lev: float = 2.0,
) -> dict[str, Any]:
    """按动态连续目标权重与总资本 25pp 死区计算 MDD30 冠军方案的整数股先卖后买清单。"""
    return _build_dynamic_rebalance_plan(
        profile="mdd30",
        risk_syms=("QQQ", "GLD"),
        capital=capital,
        signals=signals,
        prices=prices,
        current_shares=current_shares,
        cash_etf=cash_etf,
        band_pp=band_pp,
        max_gross_lev=max_gross_lev,
    )


def compute_broker_tqqq_signals(
    data_dir: Path,
    *,
    qqq_tv: float = 0.45,
    qqq_lev_cap: float = 3.0,
    gold_etf: str = "UGL",
    gold_tv: float = 0.14,
    sma_buf: float = 0.03,
    off_mult: float = 0.50,
    dgs_window: int = 105,
    dgs_thresh_bp: float = 55.0,
    vix_ts_thresh: float = 1.00,
) -> tuple[dict[str, Any], dict[str, float]]:
    """计算零融资现金账户冠军 (Arch2A: TQQQ + UGL/GLD + BIL) 的最新收盘无前视信号与权重。"""
    gold_sym = gold_etf.upper()
    if gold_sym not in {"UGL", "GLD", "NONE"}:
        raise ValueError(f"unsupported gold_etf: {gold_etf}")

    qqq_df = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    gld_df = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    tqqq_df = load_tr_daily(data_dir / "TQQQ-1d-tr.feather")
    bil_df = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    vix_df = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_df = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    ugl_df = load_tr_daily(data_dir / "UGL-1d-tr.feather") if gold_sym == "UGL" else None
    shy_path = data_dir / "SHY-1d-tr.feather"
    shy_df = load_tr_daily(shy_path) if shy_path.exists() else None

    cal = qqq_df.index.intersection(gld_df.index).intersection(tqqq_df.index).intersection(bil_df.index)
    if ugl_df is not None:
        cal = cal.intersection(ugl_df.index)
    cal = cal.sort_values()
    if len(cal) == 0:
        raise ValueError("empty common calendar for broker_tqqq")

    full_idx = qqq_df.index.sort_values()
    q_tr_full = qqq_df["tr_close"].reindex(full_idx)
    q_rv20_full = compute_vol(q_tr_full, "rv20")
    q_sma200_full = q_tr_full.rolling(200).mean()
    q_off_full = pd.Series(_sma200_hysteresis_off(q_tr_full, sma_buf), index=full_idx)
    dgs_t1 = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs_delta_bp = (dgs_t1 - dgs_t1.shift(dgs_window)) * 100.0
    vix_ts = (vix_df["close"] / vix3m_df["close"]).reindex(full_idx).ffill()

    last_day = cal[-1]
    q_rv_val = float(q_rv20_full.loc[last_day])
    q_sma_val = float(q_sma200_full.loc[last_day])
    q_off_last = bool(q_off_full.loc[last_day])
    dgs_val = dgs_delta_bp.loc[last_day]
    vts_val = vix_ts.loc[last_day]
    q_brake_last = bool((pd.notna(dgs_val) and float(dgs_val) > dgs_thresh_bp) or (pd.notna(vts_val) and float(vts_val) > vix_ts_thresh))

    raw_q = float(qqq_tv) / q_rv_val if (np.isfinite(q_sma_val) and np.isfinite(q_rv_val) and q_rv_val > 0.0) else 0.0
    wq = float(np.clip(raw_q, 0.0, float(qqq_lev_cap)))
    wq = 0.0 if q_brake_last else (wq * float(off_mult) if q_off_last else wq)
    w_tqqq = float(np.clip(wq / 3.0, 0.0, 1.0))

    w_gold, wg_1x, g_rv_val, g_v5_val = _compute_gold_residual(
        gold_sym, gld_df, last_day, max(0.0, 1.0 - w_tqqq), gold_tv
    )
    w_bil = max(0.0, 1.0 - w_tqqq - w_gold)

    signals: dict[str, Any] = {
        "TQQQ": {
            "signal_date": str(last_day.date()),
            "close": round(float(tqqq_df.loc[last_day, "close"]), 2),
            "qqq_equiv_weight": round(wq, 8),
            "target_weight": round(w_tqqq, 8),
            "rule": "arch2a_tqqq_3x",
        },
        "QQQ": {
            "signal_date": str(last_day.date()),
            "close": round(float(qqq_df.loc[last_day, "close"]), 2),
            "sma200": round(q_sma_val, 2) if np.isfinite(q_sma_val) else None,
            "sma_off": q_off_last,
            "rv20": round(q_rv_val, 6) if np.isfinite(q_rv_val) else None,
            "dgs_delta_bp": round(float(dgs_val), 2) if pd.notna(dgs_val) else None,
            "vix_ts": round(float(vts_val), 4) if pd.notna(vts_val) else None,
            "brake_active": q_brake_last,
            "target_weight": round(wq, 8),
            "rule": "arch2a_qqq_driver",
        },
        "GLD": {
            "signal_date": str(last_day.date()),
            "close": round(float(gld_df.loc[last_day, "close"]), 2),
            "rv20": round(g_rv_val, 6) if np.isfinite(g_rv_val) else None,
            "gld_vote": round(g_v5_val, 4),
            "target_weight": round(w_gold if gold_sym == "GLD" else wg_1x, 8),
            "rule": "v5_rv20",
        },
        "BIL": {
            "signal_date": str(last_day.date()),
            "close": round(float(bil_df.loc[last_day, "close"]), 4),
            "target_weight": round(w_bil, 8),
            "rule": "idle_cash_residual",
        },
        "meta": {"gold_etf": gold_sym, "qqq_tv": qqq_tv, "qqq_lev_cap": qqq_lev_cap, "gold_tv": gold_tv},
    }
    prices: dict[str, float] = {
        "QQQ": float(qqq_df.loc[last_day, "close"]),
        "GLD": float(gld_df.loc[last_day, "close"]),
        "TQQQ": float(tqqq_df.loc[last_day, "close"]),
        "BIL": float(bil_df.loc[last_day, "close"]),
    }
    if ugl_df is not None:
        signals["UGL"] = {
            "signal_date": str(last_day.date()),
            "close": round(float(ugl_df.loc[last_day, "close"]), 2),
            "target_weight": round(w_gold, 8),
            "rule": "v5_rv20_ugl_2x",
        }
        prices["UGL"] = float(ugl_df.loc[last_day, "close"])
    if shy_df is not None and last_day in shy_df.index:
        prices["SHY"] = float(shy_df.loc[last_day, "close"])
    return signals, prices


def build_broker_tqqq_plan(
    *,
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, float],
    gold_etf: str = "UGL",
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
    band_pp: float = 0.15,
) -> dict[str, Any]:
    """按零融资现金账户（max_gross_lev=1.0, 15pp 死区）生成 TQQQ + UGL/GLD + BIL 调仓清单。"""
    gold_sym = gold_etf.upper()
    if gold_sym not in {"UGL", "GLD", "NONE"}:
        raise ValueError(f"unsupported gold_etf: {gold_etf}")
    risk_syms: tuple[str, ...] = ("TQQQ",) if gold_sym == "NONE" else ("TQQQ", gold_sym)
    plan = _build_dynamic_rebalance_plan(
        profile="broker_tqqq",
        risk_syms=risk_syms,
        capital=capital,
        signals=signals,
        prices=prices,
        current_shares=current_shares,
        cash_etf=cash_etf,
        band_pp=band_pp,
        max_gross_lev=1.0,
    )
    plan["gold_etf"] = gold_sym
    return plan


def _compute_gold_residual(
    gold_sym: str,
    gld_df: pd.DataFrame,
    last_day: pd.Timestamp,
    rem: float,
    gold_tv: float = 0.14,
) -> tuple[float, float, float, float]:
    """计算黄金趋势腿在剩余现金空间内分配的 UGL/GLD 目标权重及底层 GLD 指标。"""
    g_full_idx = gld_df.index.sort_values()
    g_tr_full = gld_df["tr_close"].reindex(g_full_idx)
    g_v5_val = float(vote_target(g_tr_full).loc[last_day])
    g_rv_val = float(compute_vol(g_tr_full, "rv20").loc[last_day])
    wg_1x = float(np.clip(float(gold_tv) / g_rv_val, 0.0, 1.0)) * g_v5_val if (np.isfinite(g_rv_val) and g_rv_val > 0.0) else 0.0
    if gold_sym == "UGL":
        w_gold = min(wg_1x / 2.0, rem)
    elif gold_sym == "GLD":
        w_gold = min(wg_1x, rem)
    else:
        w_gold = 0.0
    return w_gold, wg_1x, g_rv_val, g_v5_val


def _format_broker_cash_tail(lines: list[str], plan: dict[str, Any], gold_sym: str) -> str:
    """为现金账户零融资报告追加黄金腿、目标持仓、资金占用及先卖后买指令。"""
    g = plan["signals"]["GLD"]
    g_rv20_s = f"{g['rv20'] * 100:.2f}%" if g.get("rv20") is not None else "N/A"
    if gold_sym == "NONE":
        lines.append(f"  - 黄金腿 (已禁用 NONE): GLD RV20={g_rv20_s} | V5投票={g['gld_vote']}")
    elif gold_sym == "UGL":
        u = plan["signals"]["UGL"]
        lines.append(f"  - 黄金腿 UGL (2x, {u['signal_date']}): 收盘 {u['close']:.2f} | GLD RV20={g_rv20_s} | V5投票={g['gld_vote']} → UGL目标={u['target_weight']*100:.1f}%")
    else:
        lines.append(f"  - 黄金腿 GLD (1x, {g['signal_date']}): 收盘 {g['close']:.2f} | RV20={g_rv20_s} | V5投票={g['gld_vote']} → GLD目标={g['target_weight']*100:.1f}%")
    lines.append("目标持仓：")
    for sym, leg in plan["legs"].items():
        lines.append(
            f"  - {sym}: {leg['target_shares']} 股 (目标 {leg['target_weight']*100:.1f}% / 现 {leg['current_shares']} 股，市值 ${leg['post_usd']:,.2f}，{leg['reason']})"
        )
    cl = plan["cash_leg"]
    lines.append(
        f"  - {plan['cash_etf']} (闲置生息): {cl['target_shares']} 股（现持 {cl['current_shares']} 股，市值 ${cl['post_usd']:,.2f}，{cl['reason']}）"
    )
    lines.append(
        f"资金占用：总市值 ${plan['total_invested_usd']:,.2f} | 留存现金 ${plan['residual_cash_usd']:,.2f} | 需融资 ${plan['margin_required_usd']:,.2f}"
    )
    if plan["actions"]:
        lines.append("执行指令（先卖后买）：")
        for act in plan["actions"]:
            lines.append(f"  - {act['side']} {act['shares']} 股 {act['symbol']} @ ~${act['price']:.2f}（约 ${act['est_usd']:,.2f}）")
    else:
        lines.append("执行指令：无需调仓")
    return "\n".join(lines)


def format_broker_tqqq_report(plan: dict[str, Any]) -> str:
    q = plan["signals"]["QQQ"]
    tq = plan["signals"]["TQQQ"]
    gold_sym = plan.get("gold_etf", "UGL")
    rv20_s = f"{q['rv20'] * 100:.2f}%" if q.get("rv20") is not None else "N/A"
    dgs_s = f"{q['dgs_delta_bp']:+.1f}bp" if q.get("dgs_delta_bp") is not None else "N/A"
    vts_s = f"{q['vix_ts']:.3f}" if q.get("vix_ts") is not None else "N/A"
    lines = [
        f"美股券商现金账户 0 融资超越方案 (Arch2A TQQQ)｜资金 ${plan['capital_usd']:,.2f} · 黄金腿 {gold_sym} · 总杠杆 1.0x (零融资) · 死区 {int(plan['band_pp']*100)}pp · 现金 {plan['cash_etf']}",
        "最新已收盘信号（建议美东 15:55 盘尾或 t+1 执行）：",
        f"  - QQQ 驱动 ({q['signal_date']}): 收盘 {q['close']:.2f} | SMA200={q['sma200']} (减仓={q['sma_off']}) | RV20={rv20_s} | DGS2_105d={dgs_s} | VIX/VIX3M={vts_s} | 刹车={q['brake_active']} | 等效QQQ杠杆={tq['qqq_equiv_weight']*100:.1f}% → TQQQ={tq['target_weight']*100:.1f}%",
    ]
    return _format_broker_cash_tail(lines, plan, gold_sym)


FORTRESS_SHIELD_TIERS: dict[str, dict[str, Any]] = {
    "10x_cut": {
        "label": "10x降险纯1x现货护盾 (MDD 3.3% / ÷13x)",
        "is_1x_spot": True,
        "alpha": 0.088,
        "soft_dd": 0.015,
        "hard_dd": 0.032,
        "m_floor": 0.25,
        "band_dn": 0.020,
        "band_up": 0.030,
    },
    "5x_cut": {
        "label": "5x降险纯1x现货稳健 (MDD 8.6% / ÷5x)",
        "is_1x_spot": True,
        "alpha": 0.200,
        "soft_dd": 0.035,
        "hard_dd": 0.080,
        "m_floor": 0.30,
        "band_dn": 0.072,
        "band_up": 0.090,
    },
    "3x_cut": {
        "label": "3x降险纯1x现货均衡 (MDD 13.0% / ÷3.3x)",
        "is_1x_spot": True,
        "alpha": 0.3333,
        "soft_dd": 0.060,
        "hard_dd": 0.130,
        "m_floor": 0.30,
        "band_dn": 0.120,
        "band_up": 0.150,
    },
    "1x_core": {
        "label": "Layer1结构去毒成长核 (3x/2x ETF · 零融资)",
        "is_1x_spot": False,
        "alpha": 1.0,
        "soft_dd": 1.0,
        "hard_dd": 1.0,
        "m_floor": 1.0,
        "band_dn": 0.120,
        "band_up": 0.150,
    },
}


def compute_fortress_shield_signals(
    data_dir: Path,
    *,
    risk_tier: str = "10x_cut",
    rolling_dd: float = 0.0,
) -> tuple[dict[str, Any], dict[str, float]]:
    """计算两层闭环 Fortress-Shield 最新收盘信号（支持 10x/5x/3x 降险纯1x现货与 1x 去毒核心）。"""
    tier_key = risk_tier.lower()
    if tier_key not in FORTRESS_SHIELD_TIERS:
        raise ValueError(f"unsupported risk_tier: {risk_tier}")
    cfg = FORTRESS_SHIELD_TIERS[tier_key]

    qqq_df = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    soxx_df = load_tr_daily(data_dir / "SOXX-1d-tr.feather")
    xlk_df = load_tr_daily(data_dir / "XLK-1d-tr.feather")
    gld_df = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    tlt_df = load_tr_daily(data_dir / "TLT-1d-tr.feather")
    bil_df = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    vix_df = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_df = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")

    full_idx = (
        qqq_df.index.intersection(soxx_df.index)
        .intersection(xlk_df.index)
        .intersection(gld_df.index)
        .intersection(tlt_df.index)
        .sort_values()
    )
    cal = full_idx.intersection(bil_df.index)
    lev_dfs: dict[str, pd.DataFrame] = {}
    if not cfg["is_1x_spot"]:
        for sym in ("SOXL", "TQQQ", "TECL", "UGL", "TMF"):
            lev_dfs[sym] = load_tr_daily(data_dir / f"{sym}-1d-tr.feather")
            cal = cal.intersection(lev_dfs[sym].index)
    cal = cal.sort_values()
    if len(cal) == 0:
        raise ValueError("empty common calendar for fortress_shield")

    last_day = cal[-1]
    soxx_f = soxx_df["tr_close"].reindex(full_idx)
    qqq_f = qqq_df["tr_close"].reindex(full_idx)
    xlk_f = xlk_df["tr_close"].reindex(full_idx)
    gld_f = gld_df["tr_close"].reindex(full_idx)
    tlt_f = tlt_df["tr_close"].reindex(full_idx)
    dgs2_t1 = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_t1 = load_fred_t1(data_dir / "DGS10.csv", full_idx)
    vix_ts = (vix_df["close"] / vix3m_df["close"]).reindex(full_idx).ffill()

    w_core_df = build_fortress_core_weights(
        full_idx, soxx_f, qqq_f, xlk_f, gld_f, tlt_f, dgs2_t1, dgs10_t1, vix_ts, fortress=True
    )
    if cfg["is_1x_spot"]:
        w_base_df = map_to_1x_spot_replica(w_core_df, float(cfg["alpha"]))
        shield_mult = compute_rolling_dd_multiplier(
            rolling_dd,
            soft_dd=float(cfg["soft_dd"]),
            hard_dd=float(cfg["hard_dd"]),
            m_floor=float(cfg["m_floor"]),
        )
        w_fin_row = w_base_df.loc[last_day] * shield_mult
        tot_w = float(w_fin_row.sum())
        if tot_w > 1.0 and tot_w > 0.0:
            w_fin_row = w_fin_row / tot_w
        risk_syms = ("SOXX", "QQQ", "XLK", "GLD", "TLT")
        prices_map = {
            "SOXX": float(soxx_df.loc[last_day, "close"]),
            "QQQ": float(qqq_df.loc[last_day, "close"]),
            "XLK": float(xlk_df.loc[last_day, "close"]),
            "GLD": float(gld_df.loc[last_day, "close"]),
            "TLT": float(tlt_df.loc[last_day, "close"]),
            "BIL": float(bil_df.loc[last_day, "close"]),
        }
    else:
        shield_mult = 1.0
        w_fin_row = w_core_df.loc[last_day]
        risk_syms = ("SOXL", "TQQQ", "TECL", "UGL", "TMF")
        prices_map = {
            sym: float(lev_dfs[sym].loc[last_day, "close"]) for sym in risk_syms
        }
        prices_map["BIL"] = float(bil_df.loc[last_day, "close"])

    shy_path = data_dir / "SHY-1d-tr.feather"
    if shy_path.exists():
        shy_df = load_tr_daily(shy_path)
        if last_day in shy_df.index:
            prices_map["SHY"] = float(shy_df.loc[last_day, "close"])

    dgs2_val = ((dgs2_t1 - dgs2_t1.shift(105)) * 100.0).loc[last_day]
    dgs10_60_val = ((dgs10_t1 - dgs10_t1.shift(60)) * 100.0).loc[last_day]
    dgs10_20_val = ((dgs10_t1 - dgs10_t1.shift(20)) * 100.0).loc[last_day]
    vts_val = vix_ts.loc[last_day]
    w_bil = max(0.0, 1.0 - float(w_fin_row.sum()))

    signals: dict[str, Any] = {
        sym: {
            "signal_date": str(last_day.date()),
            "close": round(prices_map[sym], 4),
            "target_weight": round(float(w_fin_row[sym]), 8),
            "rule": f"fortress_{tier_key}",
        }
        for sym in risk_syms
    }
    signals["BIL"] = {
        "signal_date": str(last_day.date()),
        "close": round(prices_map["BIL"], 4),
        "target_weight": round(w_bil, 8),
        "rule": "idle_cash_shield",
    }
    signals["meta"] = {
        "signal_date": str(last_day.date()),
        "risk_tier": tier_key,
        "label": cfg["label"],
        "is_1x_spot": cfg["is_1x_spot"],
        "alpha": float(cfg["alpha"]),
        "rolling_dd": round(max(0.0, float(rolling_dd)), 6),
        "shield_multiplier": round(shield_mult, 6),
        "dgs2_105d_bp": round(float(dgs2_val), 2) if pd.notna(dgs2_val) else None,
        "dgs10_60d_bp": round(float(dgs10_60_val), 2) if pd.notna(dgs10_60_val) else None,
        "dgs10_20d_bp": round(float(dgs10_20_val), 2) if pd.notna(dgs10_20_val) else None,
        "vix_ts": round(float(vts_val), 4) if pd.notna(vts_val) else None,
    }
    return signals, prices_map


def build_fortress_shield_plan(
    *,
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, float],
    risk_tier: str = "10x_cut",
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
) -> dict[str, Any]:
    """按零融资现金账户 + 滚动回撤护盾生成整数股先卖后买调仓清单。"""
    tier_key = risk_tier.lower()
    if tier_key not in FORTRESS_SHIELD_TIERS:
        raise ValueError(f"unsupported risk_tier: {risk_tier}")
    cfg = FORTRESS_SHIELD_TIERS[tier_key]
    risk_syms = ("SOXX", "QQQ", "XLK", "GLD", "TLT") if cfg["is_1x_spot"] else ("SOXL", "TQQQ", "TECL", "UGL", "TMF")
    plan = _build_dynamic_rebalance_plan(
        profile="fortress_shield",
        risk_syms=risk_syms,
        capital=capital,
        signals=signals,
        prices=prices,
        current_shares=current_shares,
        cash_etf=cash_etf,
        band_pp=float(cfg["band_up"]),
        band_down_pp=float(cfg["band_dn"]),
        band_up_pp=float(cfg["band_up"]),
        max_gross_lev=1.0,
    )
    plan["risk_tier"] = tier_key
    plan["is_1x_spot"] = bool(cfg["is_1x_spot"])
    return plan


def format_fortress_shield_report(plan: dict[str, Any]) -> str:
    meta = plan["signals"]["meta"]
    d2_s = f"{meta['dgs2_105d_bp']:+.1f}bp" if meta.get("dgs2_105d_bp") is not None else "N/A"
    d10_20_s = f"{meta['dgs10_20d_bp']:+.1f}bp" if meta.get("dgs10_20d_bp") is not None else "N/A"
    vts_s = f"{meta['vix_ts']:.3f}" if meta.get("vix_ts") is not None else "N/A"
    lines = [
        f"Fortress-Shield 降险闭环方案 ({meta['label']})｜资金 ${plan['capital_usd']:,.2f} · 现金 {plan['cash_etf']} · 滚动回撤={meta['rolling_dd']*100:.2f}% → 护盾乘数={meta['shield_multiplier']:.2f}x",
        f"最新已收盘信号 ({meta['signal_date']})｜DGS2_105d={d2_s} · DGS10_20d={d10_20_s} · VIX/VIX3M={vts_s}：",
    ]
    for sym, leg in plan["legs"].items():
        lines.append(
            f"  - {sym}: {leg['target_shares']} 股 (目标 {leg['target_weight']*100:.2f}% / 现 {leg['current_shares']} 股，市值 ${leg['post_usd']:,.2f}，{leg['reason']})"
        )
    cl = plan["cash_leg"]
    lines.append(
        f"  - {plan['cash_etf']} (生息现金防线): {cl['target_shares']} 股（现持 {cl['current_shares']} 股，市值 ${cl['post_usd']:,.2f}，{cl['reason']}）"
    )
    lines.append(
        f"资金占用：总市值 ${plan['total_invested_usd']:,.2f} | 留存现金 ${plan['residual_cash_usd']:,.2f} | 需融资 ${plan['margin_required_usd']:,.2f}"
    )
    if plan["actions"]:
        lines.append("执行指令（先卖后买）：")
        for act in plan["actions"]:
            lines.append(f"  - {act['side']} {act['shares']} 股 {act['symbol']} @ ~${act['price']:.2f}（约 ${act['est_usd']:,.2f}）")
    else:
        lines.append("执行指令：无需调仓")
    return "\n".join(lines)


def compute_broker_soxl_signals(
    data_dir: Path,
    *,
    mode: str = "balanced",
    gold_etf: str = "UGL",
    gold_tv: float = 0.14,
    sma_buf: float = 0.03,
    dgs_window: int = 105,
    dgs_thresh_bp: float = 55.0,
    vix_ts_thresh: float = 1.05,
    rs_window: int = 60,
) -> tuple[dict[str, Any], dict[str, float]]:
    """计算零融资 SOXL 机制优化方案（balanced: M2 均衡冠军 / strict: M2 严控双熊闸门版）的最新收盘信号。"""
    mode_norm = mode.lower()
    if mode_norm not in {"balanced", "strict"}:
        raise ValueError(f"unsupported soxl mode: {mode}")
    gold_sym = gold_etf.upper()
    if gold_sym not in {"UGL", "GLD", "NONE"}:
        raise ValueError(f"unsupported gold_etf: {gold_etf}")

    soxx_tv = 0.75 if mode_norm == "balanced" else 0.65
    soxx_lev_cap = 2.5

    qqq_df = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    soxx_df = load_tr_daily(data_dir / "SOXX-1d-tr.feather")
    soxl_df = load_tr_daily(data_dir / "SOXL-1d-tr.feather")
    gld_df = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    bil_df = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    vix_df = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_df = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    ugl_df = load_tr_daily(data_dir / "UGL-1d-tr.feather") if gold_sym == "UGL" else None
    shy_path = data_dir / "SHY-1d-tr.feather"
    shy_df = load_tr_daily(shy_path) if shy_path.exists() else None

    cal = qqq_df.index.intersection(soxx_df.index).intersection(gld_df.index).intersection(soxl_df.index).intersection(bil_df.index)
    if ugl_df is not None:
        cal = cal.intersection(ugl_df.index)
    cal = cal.sort_values()
    if len(cal) == 0:
        raise ValueError("empty common calendar for broker_soxl")

    full_idx = qqq_df.index.intersection(soxx_df.index).sort_values()
    qqq_f = qqq_df["tr_close"].reindex(full_idx)
    soxx_f = soxx_df["tr_close"].reindex(full_idx)
    s_rv20_full = compute_vol(soxx_f, "rv20")
    s_sma200_full = soxx_f.rolling(200).mean()
    s_sma50_full = soxx_f.rolling(50).mean()
    s_off_full = pd.Series(_sma200_hysteresis_off(soxx_f, sma_buf), index=full_idx)
    s_b50_full = (soxx_f < s_sma50_full).fillna(False)
    rs_ratio = soxx_f / qqq_f
    rs_weak_full = ~(rs_ratio > rs_ratio.rolling(rs_window).mean()).fillna(False)
    dgs_t1 = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs_delta_bp = (dgs_t1 - dgs_t1.shift(dgs_window)) * 100.0
    vix_ts = (vix_df["close"] / vix3m_df["close"]).reindex(full_idx).ffill()

    last_day = cal[-1]
    s_rv_val = float(s_rv20_full.loc[last_day])
    s_sma200_val = float(s_sma200_full.loc[last_day])
    s_sma50_val = float(s_sma50_full.loc[last_day])
    s_off_last = bool(s_off_full.loc[last_day])
    s_b50_last = bool(s_b50_full.loc[last_day])
    rs_weak_last = bool(rs_weak_full.loc[last_day])
    dgs_val = dgs_delta_bp.loc[last_day]
    vts_val = vix_ts.loc[last_day]
    brake_last = bool((pd.notna(dgs_val) and float(dgs_val) > dgs_thresh_bp) or (pd.notna(vts_val) and float(vts_val) > vix_ts_thresh))

    raw_s = soxx_tv / s_rv_val if (np.isfinite(s_sma200_val) and np.isfinite(s_rv_val) and s_rv_val > 0.0) else 0.0
    wq = float(np.clip(raw_s, 0.0, soxx_lev_cap))
    if s_off_last:
        wq *= 0.50
    if rs_weak_last:
        wq *= 0.50
    if mode_norm == "strict":
        if s_off_last and rs_weak_last:
            wq = 0.0
        elif s_b50_last and rs_weak_last:
            wq *= 0.50
    if brake_last:
        wq = 0.0
    w_soxl = float(np.clip(wq / 3.0, 0.0, 1.0))

    w_gold, wg_1x, g_rv_val, g_v5_val = _compute_gold_residual(
        gold_sym, gld_df, last_day, max(0.0, 1.0 - w_soxl), gold_tv
    )
    w_bil = max(0.0, 1.0 - w_soxl - w_gold)

    signals: dict[str, Any] = {
        "SOXL": {
            "signal_date": str(last_day.date()),
            "close": round(float(soxl_df.loc[last_day, "close"]), 2),
            "soxx_equiv_weight": round(wq, 8),
            "target_weight": round(w_soxl, 8),
            "rule": f"m2_soxl_{mode_norm}",
        },
        "SOXX": {
            "signal_date": str(last_day.date()),
            "close": round(float(soxx_df.loc[last_day, "close"]), 2),
            "sma200": round(s_sma200_val, 2) if np.isfinite(s_sma200_val) else None,
            "sma50": round(s_sma50_val, 2) if np.isfinite(s_sma50_val) else None,
            "sma_off": s_off_last,
            "below_sma50": s_b50_last,
            "rv20": round(s_rv_val, 6) if np.isfinite(s_rv_val) else None,
            "rs_weak": rs_weak_last,
            "dgs_delta_bp": round(float(dgs_val), 2) if pd.notna(dgs_val) else None,
            "vix_ts": round(float(vts_val), 4) if pd.notna(vts_val) else None,
            "brake_active": brake_last,
            "target_weight": round(wq, 8),
            "rule": "m2_soxx_driver",
        },
        "QQQ": {
            "signal_date": str(last_day.date()),
            "close": round(float(qqq_df.loc[last_day, "close"]), 2),
        },
        "GLD": {
            "signal_date": str(last_day.date()),
            "close": round(float(gld_df.loc[last_day, "close"]), 2),
            "rv20": round(g_rv_val, 6) if np.isfinite(g_rv_val) else None,
            "gld_vote": round(g_v5_val, 4),
            "target_weight": round(w_gold if gold_sym == "GLD" else wg_1x, 8),
            "rule": "v5_rv20",
        },
        "BIL": {
            "signal_date": str(last_day.date()),
            "close": round(float(bil_df.loc[last_day, "close"]), 4),
            "target_weight": round(w_bil, 8),
            "rule": "idle_cash_residual",
        },
        "meta": {"soxl_mode": mode_norm, "gold_etf": gold_sym, "soxx_tv": soxx_tv, "soxx_lev_cap": soxx_lev_cap, "gold_tv": gold_tv},
    }
    prices: dict[str, float] = {
        "QQQ": float(qqq_df.loc[last_day, "close"]),
        "SOXX": float(soxx_df.loc[last_day, "close"]),
        "SOXL": float(soxl_df.loc[last_day, "close"]),
        "GLD": float(gld_df.loc[last_day, "close"]),
        "BIL": float(bil_df.loc[last_day, "close"]),
    }
    if ugl_df is not None:
        signals["UGL"] = {
            "signal_date": str(last_day.date()),
            "close": round(float(ugl_df.loc[last_day, "close"]), 2),
            "target_weight": round(w_gold, 8),
            "rule": "v5_rv20_ugl_2x",
        }
        prices["UGL"] = float(ugl_df.loc[last_day, "close"])
    if shy_df is not None and last_day in shy_df.index:
        prices["SHY"] = float(shy_df.loc[last_day, "close"])
    return signals, prices


def build_broker_soxl_plan(
    *,
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, float],
    gold_etf: str = "UGL",
    soxl_mode: str = "balanced",
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
    band_pp: float = 0.15,
) -> dict[str, Any]:
    """按零融资现金账户（max_gross_lev=1.0, 15pp 死区）生成 SOXL + UGL/GLD + BIL 调仓清单。"""
    gold_sym = gold_etf.upper()
    if gold_sym not in {"UGL", "GLD", "NONE"}:
        raise ValueError(f"unsupported gold_etf: {gold_etf}")
    risk_syms: tuple[str, ...] = ("SOXL",) if gold_sym == "NONE" else ("SOXL", gold_sym)
    plan = _build_dynamic_rebalance_plan(
        profile="broker_soxl",
        risk_syms=risk_syms,
        capital=capital,
        signals=signals,
        prices=prices,
        current_shares=current_shares,
        cash_etf=cash_etf,
        band_pp=band_pp,
        max_gross_lev=1.0,
    )
    plan["gold_etf"] = gold_sym
    plan["soxl_mode"] = soxl_mode.lower()
    return plan


def format_broker_soxl_report(plan: dict[str, Any]) -> str:
    sx = plan["signals"]["SOXX"]
    sl = plan["signals"]["SOXL"]
    gold_sym = plan.get("gold_etf", "UGL")
    soxl_mode = plan.get("soxl_mode", "balanced")
    rv20_s = f"{sx['rv20'] * 100:.2f}%" if sx.get("rv20") is not None else "N/A"
    dgs_s = f"{sx['dgs_delta_bp']:+.1f}bp" if sx.get("dgs_delta_bp") is not None else "N/A"
    vts_s = f"{sx['vix_ts']:.3f}" if sx.get("vix_ts") is not None else "N/A"
    lines = [
        f"美股券商现金账户 SOXL 机制优化方案 ({soxl_mode})｜资金 ${plan['capital_usd']:,.2f} · 黄金腿 {gold_sym} · 总杠杆 1.0x (零融资) · 死区 {int(plan['band_pp']*100)}pp · 现金 {plan['cash_etf']}",
        "最新已收盘信号（建议美东 15:55 盘尾或 t+1 执行）：",
        f"  - SOXX 驱动 ({sx['signal_date']}): 收盘 {sx['close']:.2f} | SMA200={sx['sma200']} (减仓={sx['sma_off']}) | 破SMA50={sx['below_sma50']} | RS转弱={sx['rs_weak']} | RV20={rv20_s} | DGS2_105d={dgs_s} | VIX/VIX3M={vts_s} | 刹车={sx['brake_active']} | 等效SOXX={sl['soxx_equiv_weight']*100:.1f}% → SOXL={sl['target_weight']*100:.1f}%",
    ]
    return _format_broker_cash_tail(lines, plan, gold_sym)


FORTRESS_SHIELD_TIERS: dict[str, dict[str, Any]] = {
    "10x_cut": {
        "label": "10x降险纯1x现货护盾 (MDD 3.3% / ÷13x)",
        "is_1x_spot": True,
        "alpha": 0.088,
        "soft_dd": 0.015,
        "hard_dd": 0.032,
        "m_floor": 0.25,
        "band_dn": 0.020,
        "band_up": 0.030,
    },
    "5x_cut": {
        "label": "5x降险纯1x现货稳健 (MDD 8.6% / ÷5x)",
        "is_1x_spot": True,
        "alpha": 0.200,
        "soft_dd": 0.035,
        "hard_dd": 0.080,
        "m_floor": 0.30,
        "band_dn": 0.072,
        "band_up": 0.090,
    },
    "3x_cut": {
        "label": "3x降险纯1x现货均衡 (MDD 13.0% / ÷3.3x)",
        "is_1x_spot": True,
        "alpha": 0.3333,
        "soft_dd": 0.060,
        "hard_dd": 0.130,
        "m_floor": 0.30,
        "band_dn": 0.120,
        "band_up": 0.150,
    },
    "1x_core": {
        "label": "Layer1结构去毒成长核 (3x/2x ETF · 零融资)",
        "is_1x_spot": False,
        "alpha": 1.0,
        "soft_dd": 1.0,
        "hard_dd": 1.0,
        "m_floor": 1.0,
        "band_dn": 0.120,
        "band_up": 0.150,
    },
}


def compute_fortress_shield_signals(
    data_dir: Path,
    *,
    risk_tier: str = "10x_cut",
    rolling_dd: float = 0.0,
) -> tuple[dict[str, Any], dict[str, float]]:
    """计算两层闭环 Fortress-Shield 最新收盘信号（支持 10x/5x/3x 降险纯1x现货与 1x 去毒核心）。"""
    tier_key = risk_tier.lower()
    if tier_key not in FORTRESS_SHIELD_TIERS:
        raise ValueError(f"unsupported risk_tier: {risk_tier}")
    cfg = FORTRESS_SHIELD_TIERS[tier_key]

    qqq_df = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    soxx_df = load_tr_daily(data_dir / "SOXX-1d-tr.feather")
    xlk_df = load_tr_daily(data_dir / "XLK-1d-tr.feather")
    gld_df = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    tlt_df = load_tr_daily(data_dir / "TLT-1d-tr.feather")
    bil_df = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    vix_df = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_df = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")

    full_idx = (
        qqq_df.index.intersection(soxx_df.index)
        .intersection(xlk_df.index)
        .intersection(gld_df.index)
        .intersection(tlt_df.index)
        .sort_values()
    )
    cal = full_idx.intersection(bil_df.index)
    lev_dfs: dict[str, pd.DataFrame] = {}
    if not cfg["is_1x_spot"]:
        for sym in ("SOXL", "TQQQ", "TECL", "UGL", "TMF"):
            lev_dfs[sym] = load_tr_daily(data_dir / f"{sym}-1d-tr.feather")
            cal = cal.intersection(lev_dfs[sym].index)
    cal = cal.sort_values()
    if len(cal) == 0:
        raise ValueError("empty common calendar for fortress_shield")

    last_day = cal[-1]
    soxx_f = soxx_df["tr_close"].reindex(full_idx)
    qqq_f = qqq_df["tr_close"].reindex(full_idx)
    xlk_f = xlk_df["tr_close"].reindex(full_idx)
    gld_f = gld_df["tr_close"].reindex(full_idx)
    tlt_f = tlt_df["tr_close"].reindex(full_idx)
    dgs2_t1 = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_t1 = load_fred_t1(data_dir / "DGS10.csv", full_idx)
    vix_ts = (vix_df["close"] / vix3m_df["close"]).reindex(full_idx).ffill()

    w_core_df = build_fortress_core_weights(
        full_idx, soxx_f, qqq_f, xlk_f, gld_f, tlt_f, dgs2_t1, dgs10_t1, vix_ts, fortress=True
    )
    if cfg["is_1x_spot"]:
        w_base_df = map_to_1x_spot_replica(w_core_df, float(cfg["alpha"]))
        shield_mult = compute_rolling_dd_multiplier(
            rolling_dd,
            soft_dd=float(cfg["soft_dd"]),
            hard_dd=float(cfg["hard_dd"]),
            m_floor=float(cfg["m_floor"]),
        )
        w_fin_row = w_base_df.loc[last_day] * shield_mult
        tot_w = float(w_fin_row.sum())
        if tot_w > 1.0 and tot_w > 0.0:
            w_fin_row = w_fin_row / tot_w
        risk_syms = ("SOXX", "QQQ", "XLK", "GLD", "TLT")
        prices_map = {
            "SOXX": float(soxx_df.loc[last_day, "close"]),
            "QQQ": float(qqq_df.loc[last_day, "close"]),
            "XLK": float(xlk_df.loc[last_day, "close"]),
            "GLD": float(gld_df.loc[last_day, "close"]),
            "TLT": float(tlt_df.loc[last_day, "close"]),
            "BIL": float(bil_df.loc[last_day, "close"]),
        }
    else:
        shield_mult = 1.0
        w_fin_row = w_core_df.loc[last_day]
        risk_syms = ("SOXL", "TQQQ", "TECL", "UGL", "TMF")
        prices_map = {
            sym: float(lev_dfs[sym].loc[last_day, "close"]) for sym in risk_syms
        }
        prices_map["BIL"] = float(bil_df.loc[last_day, "close"])

    shy_path = data_dir / "SHY-1d-tr.feather"
    if shy_path.exists():
        shy_df = load_tr_daily(shy_path)
        if last_day in shy_df.index:
            prices_map["SHY"] = float(shy_df.loc[last_day, "close"])

    dgs2_val = ((dgs2_t1 - dgs2_t1.shift(105)) * 100.0).loc[last_day]
    dgs10_60_val = ((dgs10_t1 - dgs10_t1.shift(60)) * 100.0).loc[last_day]
    dgs10_20_val = ((dgs10_t1 - dgs10_t1.shift(20)) * 100.0).loc[last_day]
    vts_val = vix_ts.loc[last_day]
    w_bil = max(0.0, 1.0 - float(w_fin_row.sum()))

    signals: dict[str, Any] = {
        sym: {
            "signal_date": str(last_day.date()),
            "close": round(prices_map[sym], 4),
            "target_weight": round(float(w_fin_row[sym]), 8),
            "rule": f"fortress_{tier_key}",
        }
        for sym in risk_syms
    }
    signals["BIL"] = {
        "signal_date": str(last_day.date()),
        "close": round(prices_map["BIL"], 4),
        "target_weight": round(w_bil, 8),
        "rule": "idle_cash_shield",
    }
    signals["meta"] = {
        "signal_date": str(last_day.date()),
        "risk_tier": tier_key,
        "label": cfg["label"],
        "is_1x_spot": cfg["is_1x_spot"],
        "alpha": float(cfg["alpha"]),
        "rolling_dd": round(max(0.0, float(rolling_dd)), 6),
        "shield_multiplier": round(shield_mult, 6),
        "dgs2_105d_bp": round(float(dgs2_val), 2) if pd.notna(dgs2_val) else None,
        "dgs10_60d_bp": round(float(dgs10_60_val), 2) if pd.notna(dgs10_60_val) else None,
        "dgs10_20d_bp": round(float(dgs10_20_val), 2) if pd.notna(dgs10_20_val) else None,
        "vix_ts": round(float(vts_val), 4) if pd.notna(vts_val) else None,
    }
    return signals, prices_map


def build_fortress_shield_plan(
    *,
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, float],
    risk_tier: str = "10x_cut",
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
) -> dict[str, Any]:
    """按零融资现金账户 + 滚动回撤护盾生成整数股先卖后买调仓清单。"""
    tier_key = risk_tier.lower()
    if tier_key not in FORTRESS_SHIELD_TIERS:
        raise ValueError(f"unsupported risk_tier: {risk_tier}")
    cfg = FORTRESS_SHIELD_TIERS[tier_key]
    risk_syms = ("SOXX", "QQQ", "XLK", "GLD", "TLT") if cfg["is_1x_spot"] else ("SOXL", "TQQQ", "TECL", "UGL", "TMF")
    plan = _build_dynamic_rebalance_plan(
        profile="fortress_shield",
        risk_syms=risk_syms,
        capital=capital,
        signals=signals,
        prices=prices,
        current_shares=current_shares,
        cash_etf=cash_etf,
        band_pp=float(cfg["band_up"]),
        band_down_pp=float(cfg["band_dn"]),
        band_up_pp=float(cfg["band_up"]),
        max_gross_lev=1.0,
    )
    plan["risk_tier"] = tier_key
    plan["is_1x_spot"] = bool(cfg["is_1x_spot"])
    return plan


def format_fortress_shield_report(plan: dict[str, Any]) -> str:
    meta = plan["signals"]["meta"]
    d2_s = f"{meta['dgs2_105d_bp']:+.1f}bp" if meta.get("dgs2_105d_bp") is not None else "N/A"
    d10_20_s = f"{meta['dgs10_20d_bp']:+.1f}bp" if meta.get("dgs10_20d_bp") is not None else "N/A"
    vts_s = f"{meta['vix_ts']:.3f}" if meta.get("vix_ts") is not None else "N/A"
    lines = [
        f"Fortress-Shield 降险闭环方案 ({meta['label']})｜资金 ${plan['capital_usd']:,.2f} · 现金 {plan['cash_etf']} · 滚动回撤={meta['rolling_dd']*100:.2f}% → 护盾乘数={meta['shield_multiplier']:.2f}x",
        f"最新已收盘信号 ({meta['signal_date']})｜DGS2_105d={d2_s} · DGS10_20d={d10_20_s} · VIX/VIX3M={vts_s}：",
    ]
    for sym, leg in plan["legs"].items():
        lines.append(
            f"  - {sym}: {leg['target_shares']} 股 (目标 {leg['target_weight']*100:.2f}% / 现 {leg['current_shares']} 股，市值 ${leg['post_usd']:,.2f}，{leg['reason']})"
        )
    cl = plan["cash_leg"]
    lines.append(
        f"  - {plan['cash_etf']} (生息现金防线): {cl['target_shares']} 股（现持 {cl['current_shares']} 股，市值 ${cl['post_usd']:,.2f}，{cl['reason']}）"
    )
    lines.append(
        f"资金占用：总市值 ${plan['total_invested_usd']:,.2f} | 留存现金 ${plan['residual_cash_usd']:,.2f} | 需融资 ${plan['margin_required_usd']:,.2f}"
    )
    if plan["actions"]:
        lines.append("执行指令（先卖后买）：")
        for act in plan["actions"]:
            lines.append(f"  - {act['side']} {act['shares']} 股 {act['symbol']} @ ~${act['price']:.2f}（约 ${act['est_usd']:,.2f}）")
    else:
        lines.append("执行指令：无需调仓")
    return "\n".join(lines)


_RELAY_MODE_CFG: dict[str, dict[str, Any]] = {
    "balanced": {"alloc": "rs_70_30", "tv_soxl": 0.75, "cap_s": 2.7, "tv_tech": 0.50, "vk_q": "rv12", "canary": False, "co_share": False, "gold_tv": 0.16, "gold_cap": 1.0, "tmf_tv": 0.25, "tmf_cap": 1.0},
    "strict": {"alloc": "rs_50_50", "tv_soxl": 0.85, "cap_s": 2.5, "tv_tech": 0.55, "vk_q": "rv20", "canary": False, "co_share": False, "gold_tv": 0.16, "gold_cap": 1.0, "tmf_tv": 0.25, "tmf_cap": 1.0},
    "ultra": {"alloc": "rs_3way", "tv_soxl": 0.95, "cap_s": 2.8, "tv_tech": 0.62, "vk_q": "rv12", "canary": True, "co_share": True, "gold_tv": 0.26, "gold_cap": 2.0, "tmf_tv": 0.38, "tmf_cap": 2.4},
    "max_wealth": {"alloc": "rs_50_50", "tv_soxl": 0.95, "cap_s": 2.8, "tv_tech": 0.62, "vk_q": "rv12", "canary": False, "co_share": True, "gold_tv": 0.30, "gold_cap": 2.0, "tmf_tv": 0.45, "tmf_cap": 2.4},
    "lowdd": {"alloc": "rs_50_50", "tv_soxl": 0.75, "cap_s": 2.7, "tv_tech": 0.50, "vk_q": "rv12", "canary": False, "co_share": True, "gold_tv": 0.30, "gold_cap": 2.0, "tmf_tv": 0.45, "tmf_cap": 2.4},
}


def compute_broker_relay_signals(
    data_dir: Path,
    *,
    mode: str = "balanced",
    gold_etf: str = "UGL",
    use_tmf: bool = True,
    gold_tv: float | None = None,
    tmf_tv: float | None = None,
    sma_buf: float = 0.03,
    dgs_window: int = 105,
    dgs_thresh_bp: float = 55.0,
    vix_ts_thresh: float = 1.05,
    rs_window: int = 60,
) -> tuple[dict[str, Any], dict[str, float]]:
    """计算零融资三维动量接力方案（Fam4: balanced/strict · Fam5 帕累托突破: ultra/max_wealth/lowdd）最新收盘信号。"""
    mode_norm = mode.lower()
    if mode_norm not in _RELAY_MODE_CFG:
        raise ValueError(f"unsupported relay mode: {mode}")
    gold_sym = gold_etf.upper()
    if gold_sym not in {"UGL", "GLD", "NONE"}:
        raise ValueError(f"unsupported gold_etf: {gold_etf}")

    cfg = _RELAY_MODE_CFG[mode_norm]
    alloc: str = cfg["alloc"]
    use_tecl = alloc == "rs_3way"
    tv_soxl = float(cfg["tv_soxl"])
    cap_s = float(cfg["cap_s"])
    tv_tech = float(cfg["tv_tech"])
    vk_q: str = cfg["vk_q"]
    canary = bool(cfg["canary"])
    co_share = bool(cfg["co_share"])
    gold_tv_eff = float(cfg["gold_tv"] if gold_tv is None else gold_tv)
    gold_cap = float(cfg["gold_cap"])
    tmf_tv_eff = float(cfg["tmf_tv"] if tmf_tv is None else tmf_tv)
    tmf_cap = float(cfg["tmf_cap"])

    qqq_df = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    soxx_df = load_tr_daily(data_dir / "SOXX-1d-tr.feather")
    soxl_df = load_tr_daily(data_dir / "SOXL-1d-tr.feather")
    tqqq_df = load_tr_daily(data_dir / "TQQQ-1d-tr.feather")
    xlk_df = load_tr_daily(data_dir / "XLK-1d-tr.feather") if use_tecl else None
    tecl_df = load_tr_daily(data_dir / "TECL-1d-tr.feather") if use_tecl else None
    gld_df = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    bil_df = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    vix_df = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_df = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    ugl_df = load_tr_daily(data_dir / "UGL-1d-tr.feather") if gold_sym == "UGL" else None
    tlt_df = load_tr_daily(data_dir / "TLT-1d-tr.feather") if use_tmf else None
    tmf_df = load_tr_daily(data_dir / "TMF-1d-tr.feather") if use_tmf else None
    shy_path = data_dir / "SHY-1d-tr.feather"
    shy_df = load_tr_daily(shy_path) if shy_path.exists() else None

    cal = qqq_df.index.intersection(soxx_df.index).intersection(gld_df.index).intersection(soxl_df.index).intersection(tqqq_df.index).intersection(bil_df.index)
    if xlk_df is not None and tecl_df is not None:
        cal = cal.intersection(xlk_df.index).intersection(tecl_df.index)
    if ugl_df is not None:
        cal = cal.intersection(ugl_df.index)
    if tlt_df is not None and tmf_df is not None:
        cal = cal.intersection(tlt_df.index).intersection(tmf_df.index)
    cal = cal.sort_values()
    if len(cal) == 0:
        raise ValueError("empty common calendar for broker_relay")

    full_idx = qqq_df.index.intersection(soxx_df.index).intersection(gld_df.index)
    if xlk_df is not None:
        full_idx = full_idx.intersection(xlk_df.index)
    if tlt_df is not None:
        full_idx = full_idx.intersection(tlt_df.index)
    full_idx = full_idx.sort_values()

    qqq_f = qqq_df["tr_close"].reindex(full_idx)
    soxx_f = soxx_df["tr_close"].reindex(full_idx)
    s_rv20_full = compute_vol(soxx_f, "rv20")
    s_sma200_full = soxx_f.rolling(200).mean()
    s_off_full = pd.Series(_sma200_hysteresis_off(soxx_f, sma_buf), index=full_idx)

    rs_ratio = soxx_f / qqq_f
    rs_above_full = (rs_ratio > rs_ratio.rolling(rs_window).mean()).fillna(False)

    dgs2_t1 = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs2_105_bp = (dgs2_t1 - dgs2_t1.shift(dgs_window)) * 100.0
    vix_ts = (vix_df["close"] / vix3m_df["close"]).reindex(full_idx).ffill()

    last_day = cal[-1]
    dgs2_val = dgs2_105_bp.loc[last_day]
    vts_val = vix_ts.loc[last_day]
    eq_brake_last = bool((pd.notna(dgs2_val) and float(dgs2_val) > dgs_thresh_bp) or (pd.notna(vts_val) and float(vts_val) > vix_ts_thresh))

    s_rv_val = float(s_rv20_full.loc[last_day])
    s_sma200_val = float(s_sma200_full.loc[last_day])
    s_off_last = bool(s_off_full.loc[last_day])
    rs_strong_last = bool(rs_above_full.loc[last_day])
    rs_weak_last = not rs_strong_last
    dbl_bear_last = bool(s_off_last and rs_weak_last)

    raw_s = float(np.clip(tv_soxl / s_rv_val, 0.0, cap_s)) if (np.isfinite(s_sma200_val) and np.isfinite(s_rv_val) and s_rv_val > 0.0) else 0.0
    if s_off_last:
        raw_s *= 0.50
    if rs_weak_last:
        raw_s *= 0.50
    if dbl_bear_last:
        raw_s = 0.0
    if eq_brake_last:
        raw_s = 0.0
    w_soxl_full = float(np.clip(raw_s / 3.0, 0.0, 1.0))

    def _compute_tech_leg(u_df: pd.DataFrame) -> tuple[float, float, float, bool]:
        u_f = u_df["tr_close"].reindex(full_idx)
        u_rv_val = float(compute_vol(u_f, vk_q).loc[last_day])
        u_sma200_val = float(u_f.rolling(200).mean().loc[last_day])
        u_off_last = bool(pd.Series(_sma200_hysteresis_off(u_f, sma_buf), index=full_idx).loc[last_day])
        raw = float(np.clip(tv_tech / u_rv_val, 0.0, 3.0)) if (np.isfinite(u_sma200_val) and np.isfinite(u_rv_val) and u_rv_val > 0.0) else 0.0
        if u_off_last:
            raw *= 0.50
        if canary and dbl_bear_last:
            raw *= 0.60
        if eq_brake_last:
            raw = 0.0
        return float(np.clip(raw / 3.0, 0.0, 1.0)), u_rv_val, u_sma200_val, u_off_last

    w_tqqq_full, q_rv_val, q_sma200_val, q_off_last = _compute_tech_leg(qqq_df)
    if use_tecl and xlk_df is not None and tecl_df is not None:
        w_tecl_full, k_rv_val, k_sma200_val, k_off_last = _compute_tech_leg(xlk_df)
    else:
        w_tecl_full, k_rv_val, k_sma200_val, k_off_last = 0.0, float("nan"), float("nan"), False

    if alloc == "rs_3way":
        fs = 0.55 if rs_strong_last else 0.25
        fk = 0.25
        ft = 0.20 if rs_strong_last else 0.50
    elif alloc == "rs_70_30":
        fs = 0.70 if rs_strong_last else 0.30
        fk = 0.0
        ft = 1.0 - fs
    else:
        fs, fk, ft = 0.50, 0.0, 0.50

    w_soxl = w_soxl_full * fs
    w_tecl = w_tecl_full * fk
    w_tqqq = w_tqqq_full * ft
    tot_eq = w_soxl + w_tecl + w_tqqq
    if tot_eq > 1.0 and tot_eq > 0.0:
        w_soxl /= tot_eq
        w_tecl /= tot_eq
        w_tqqq /= tot_eq

    rem = max(0.0, 1.0 - w_soxl - w_tecl - w_tqqq)
    g_full_idx = gld_df.index.sort_values()
    g_tr_full = gld_df["tr_close"].reindex(g_full_idx)
    g_v5_val = float(vote_target(g_tr_full).loc[last_day])
    g_rv_val = float(compute_vol(g_tr_full, "rv20").loc[last_day])
    if gold_sym == "NONE" or not (np.isfinite(g_rv_val) and g_rv_val > 0.0):
        wg_eq, des_gold = 0.0, 0.0
    elif gold_sym == "GLD":
        wg_eq = float(np.clip(gold_tv_eff / g_rv_val, 0.0, 1.0)) * g_v5_val
        des_gold = wg_eq
    else:
        wg_eq = float(np.clip(gold_tv_eff / g_rv_val, 0.0, gold_cap)) * g_v5_val
        des_gold = wg_eq / 2.0

    des_tmf = 0.0
    wt_eq = 0.0
    t_rv_val = float("nan")
    t_v5_val = 0.0
    dgs10_val = float("nan")
    tlt_rate_brake_last = False
    if use_tmf and tlt_df is not None and tmf_df is not None:
        tlt_f = tlt_df["tr_close"].reindex(full_idx)
        t_rv20_full = compute_vol(tlt_f, "rv20")
        t_sma200_full = tlt_f.rolling(200).mean()
        t_v5_full = vote_target(tlt_f)
        dgs10_t1 = load_fred_t1(data_dir / "DGS10.csv", full_idx)
        dgs10_60_bp = (dgs10_t1 - dgs10_t1.shift(60)) * 100.0

        t_rv_val = float(t_rv20_full.loc[last_day])
        t_sma_val = float(t_sma200_full.loc[last_day])
        t_v5_val = float(t_v5_full.loc[last_day])
        dgs10_val = dgs10_60_bp.loc[last_day]
        d2_25 = bool(pd.notna(dgs2_val) and float(dgs2_val) > 25.0)
        d10_30 = bool(pd.notna(dgs10_val) and float(dgs10_val) > 30.0)
        tlt_rate_brake_last = d2_25 or d10_30
        if (not tlt_rate_brake_last) and np.isfinite(t_sma_val) and np.isfinite(t_rv_val) and t_rv_val > 0.0:
            wt_eq = float(np.clip(tmf_tv_eff / t_rv_val, 0.0, tmf_cap)) * t_v5_val
            des_tmf = wt_eq / 3.0

    if co_share:
        dsum = des_gold + des_tmf
        scale = rem / dsum if dsum > rem and dsum > 0.0 else 1.0
        w_gold = des_gold * scale
        w_tmf = des_tmf * scale
    else:
        w_gold = min(des_gold, rem)
        w_tmf = min(des_tmf, max(0.0, rem - w_gold))

    w_bil = max(0.0, 1.0 - w_soxl - w_tecl - w_tqqq - w_gold - w_tmf)

    fam_tag = "fam5" if co_share else "fam4"
    signals: dict[str, Any] = {
        "SOXL": {
            "signal_date": str(last_day.date()),
            "close": round(float(soxl_df.loc[last_day, "close"]), 2),
            "full_leg_weight": round(w_soxl_full, 8),
            "relay_share": round(fs, 4),
            "target_weight": round(w_soxl, 8),
            "rule": f"{fam_tag}_soxl_{mode_norm}",
        },
        "TQQQ": {
            "signal_date": str(last_day.date()),
            "close": round(float(tqqq_df.loc[last_day, "close"]), 2),
            "full_leg_weight": round(w_tqqq_full, 8),
            "relay_share": round(ft, 4),
            "target_weight": round(w_tqqq, 8),
            "rule": f"{fam_tag}_tqqq_{mode_norm}",
        },
        "SOXX": {
            "signal_date": str(last_day.date()),
            "close": round(float(soxx_df.loc[last_day, "close"]), 2),
            "sma200": round(s_sma200_val, 2) if np.isfinite(s_sma200_val) else None,
            "sma_off": s_off_last,
            "rv20": round(s_rv_val, 6) if np.isfinite(s_rv_val) else None,
            "rs_strong": rs_strong_last,
            "rs_weak": rs_weak_last,
            "dbl_bear": dbl_bear_last,
            "dgs_delta_bp": round(float(dgs2_val), 2) if pd.notna(dgs2_val) else None,
            "vix_ts": round(float(vts_val), 4) if pd.notna(vts_val) else None,
            "brake_active": eq_brake_last,
        },
        "QQQ": {
            "signal_date": str(last_day.date()),
            "close": round(float(qqq_df.loc[last_day, "close"]), 2),
            "sma200": round(q_sma200_val, 2) if np.isfinite(q_sma200_val) else None,
            "sma_off": q_off_last,
            "vol_kind": vk_q,
            "rv": round(q_rv_val, 6) if np.isfinite(q_rv_val) else None,
        },
        "GLD": {
            "signal_date": str(last_day.date()),
            "close": round(float(gld_df.loc[last_day, "close"]), 2),
            "rv20": round(g_rv_val, 6) if np.isfinite(g_rv_val) else None,
            "gld_vote": round(g_v5_val, 4),
            "target_weight": round(w_gold if gold_sym == "GLD" else wg_eq, 8),
            "rule": "v5_rv20",
        },
        "BIL": {
            "signal_date": str(last_day.date()),
            "close": round(float(bil_df.loc[last_day, "close"]), 4),
            "target_weight": round(w_bil, 8),
            "rule": "idle_cash_residual",
        },
        "meta": {
            "relay_mode": mode_norm,
            "gold_etf": gold_sym,
            "use_tmf": bool(use_tmf),
            "use_tecl": bool(use_tecl),
            "canary": canary,
            "co_share": co_share,
            "alloc": alloc,
            "tv_soxl": tv_soxl,
            "cap_s": cap_s,
            "tv_tech": tv_tech,
            "vk_q": vk_q,
            "gold_tv": gold_tv_eff,
            "gold_cap": gold_cap,
            "tmf_tv": tmf_tv_eff,
            "tmf_cap": tmf_cap,
        },
    }
    prices: dict[str, float] = {
        "QQQ": float(qqq_df.loc[last_day, "close"]),
        "SOXX": float(soxx_df.loc[last_day, "close"]),
        "SOXL": float(soxl_df.loc[last_day, "close"]),
        "TQQQ": float(tqqq_df.loc[last_day, "close"]),
        "GLD": float(gld_df.loc[last_day, "close"]),
        "BIL": float(bil_df.loc[last_day, "close"]),
    }
    if use_tecl and xlk_df is not None and tecl_df is not None:
        signals["XLK"] = {
            "signal_date": str(last_day.date()),
            "close": round(float(xlk_df.loc[last_day, "close"]), 2),
            "sma200": round(k_sma200_val, 2) if np.isfinite(k_sma200_val) else None,
            "sma_off": k_off_last,
            "vol_kind": vk_q,
            "rv": round(k_rv_val, 6) if np.isfinite(k_rv_val) else None,
        }
        signals["TECL"] = {
            "signal_date": str(last_day.date()),
            "close": round(float(tecl_df.loc[last_day, "close"]), 2),
            "full_leg_weight": round(w_tecl_full, 8),
            "relay_share": round(fk, 4),
            "target_weight": round(w_tecl, 8),
            "rule": f"{fam_tag}_tecl_{mode_norm}",
        }
        prices["XLK"] = float(xlk_df.loc[last_day, "close"])
        prices["TECL"] = float(tecl_df.loc[last_day, "close"])
    if ugl_df is not None:
        signals["UGL"] = {
            "signal_date": str(last_day.date()),
            "close": round(float(ugl_df.loc[last_day, "close"]), 2),
            "target_weight": round(w_gold, 8),
            "rule": "v5_rv20_ugl_2x_co" if co_share else "v5_rv20_ugl_2x",
        }
        prices["UGL"] = float(ugl_df.loc[last_day, "close"])
    if use_tmf and tlt_df is not None and tmf_df is not None:
        signals["TLT"] = {
            "signal_date": str(last_day.date()),
            "close": round(float(tlt_df.loc[last_day, "close"]), 2),
            "rv20": round(t_rv_val, 6) if np.isfinite(t_rv_val) else None,
            "tlt_vote": round(t_v5_val, 4),
            "dgs2_105_bp": round(float(dgs2_val), 2) if pd.notna(dgs2_val) else None,
            "dgs10_60_bp": round(float(dgs10_val), 2) if pd.notna(dgs10_val) else None,
            "rate_brake": tlt_rate_brake_last,
            "target_weight": round(wt_eq, 8),
        }
        signals["TMF"] = {
            "signal_date": str(last_day.date()),
            "close": round(float(tmf_df.loc[last_day, "close"]), 2),
            "target_weight": round(w_tmf, 8),
            "rule": "v5_rv20_rate_gated_tmf_3x_co" if co_share else "v5_rv20_rate_gated_tmf_3x",
        }
        prices["TLT"] = float(tlt_df.loc[last_day, "close"])
        prices["TMF"] = float(tmf_df.loc[last_day, "close"])
    if shy_df is not None and last_day in shy_df.index:
        prices["SHY"] = float(shy_df.loc[last_day, "close"])
    return signals, prices


def build_broker_relay_plan(
    *,
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, float],
    gold_etf: str = "UGL",
    use_tmf: bool = True,
    relay_mode: str = "balanced",
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
    band_down_pp: float = 0.12,
    band_up_pp: float = 0.15,
) -> dict[str, Any]:
    """按零融资现金账户（max_gross_lev=1.0, 非对称 12/15pp 死区）生成三维接力调仓清单。"""
    gold_sym = gold_etf.upper()
    if gold_sym not in {"UGL", "GLD", "NONE"}:
        raise ValueError(f"unsupported gold_etf: {gold_etf}")
    mode_norm = relay_mode.lower()
    use_tecl = mode_norm == "ultra" or ("TECL" in signals)
    risk_list = ["SOXL", "TECL", "TQQQ"] if use_tecl else ["SOXL", "TQQQ"]
    if gold_sym != "NONE":
        risk_list.append(gold_sym)
    if use_tmf:
        risk_list.append("TMF")
    plan = _build_dynamic_rebalance_plan(
        profile="broker_relay",
        risk_syms=tuple(risk_list),
        capital=capital,
        signals=signals,
        prices=prices,
        current_shares=current_shares,
        cash_etf=cash_etf,
        band_pp=band_up_pp,
        band_down_pp=band_down_pp,
        band_up_pp=band_up_pp,
        max_gross_lev=1.0,
    )
    plan["gold_etf"] = gold_sym
    plan["use_tmf"] = bool(use_tmf)
    plan["use_tecl"] = bool(use_tecl)
    plan["relay_mode"] = mode_norm
    return plan


def format_broker_relay_report(plan: dict[str, Any]) -> str:
    sx = plan["signals"]["SOXX"]
    qq = plan["signals"]["QQQ"]
    sl = plan["signals"]["SOXL"]
    tq = plan["signals"]["TQQQ"]
    gold_sym = plan.get("gold_etf", "UGL")
    relay_mode = plan.get("relay_mode", "balanced")
    b_dn = int(round(float(plan.get("band_down_pp", plan["band_pp"])) * 100))
    b_up = int(round(float(plan.get("band_up_pp", plan["band_pp"])) * 100))
    s_rv_s = f"{sx['rv20'] * 100:.2f}%" if sx.get("rv20") is not None else "N/A"
    q_rv_s = f"{qq['rv'] * 100:.2f}%" if qq.get("rv") is not None else "N/A"
    dgs_s = f"{sx['dgs_delta_bp']:+.1f}bp" if sx.get("dgs_delta_bp") is not None else "N/A"
    vts_s = f"{sx['vix_ts']:.3f}" if sx.get("vix_ts") is not None else "N/A"
    lines = [
        f"美股券商现金账户三维接力 ({relay_mode})｜资金 ${plan['capital_usd']:,.2f} · 黄金 {gold_sym} · TMF={'开' if plan.get('use_tmf', True) else '关'} · 总杠杆 1.0x (零融资) · 非对称死区 {b_dn}/{b_up}pp · 现金 {plan['cash_etf']}",
        "最新已收盘信号（建议美东 15:55 盘尾或 t+1 执行）：",
        f"  - SOXX/SOXL ({sx['signal_date']}): 收盘 {sx['close']:.2f} | SMA200={sx['sma200']} (减仓={sx['sma_off']}) | RS强弱={'强' if sx['rs_strong'] else '弱'} ({sl['relay_share']*100:.0f}%配额) | RV20={s_rv_s} | 刹车={sx['brake_active']} (DGS2_105d={dgs_s}, VIX/VIX3M={vts_s}) → SOXL={sl['target_weight']*100:.1f}%",
        f"  - QQQ/TQQQ ({qq['signal_date']}): 收盘 {qq['close']:.2f} | SMA200={qq['sma200']} (减仓={qq['sma_off']}) | 配额={tq['relay_share']*100:.0f}% | {qq['vol_kind'].upper()}={q_rv_s} → TQQQ={tq['target_weight']*100:.1f}%",
    ]
    if "TECL" in plan["signals"] and "XLK" in plan["signals"]:
        xk = plan["signals"]["XLK"]
        tk = plan["signals"]["TECL"]
        k_rv_s = f"{xk['rv'] * 100:.2f}%" if xk.get("rv") is not None else "N/A"
        lines.append(
            f"  - XLK/TECL ({xk['signal_date']}): 收盘 {xk['close']:.2f} | SMA200={xk['sma200']} (减仓={xk['sma_off']}) | 配额={tk['relay_share']*100:.0f}% | {xk['vol_kind'].upper()}={k_rv_s} → TECL={tk['target_weight']*100:.1f}%"
        )
    if plan.get("use_tmf", True) and "TMF" in plan["signals"] and "TLT" in plan["signals"]:
        tl = plan["signals"]["TLT"]
        tm = plan["signals"]["TMF"]
        t_rv_s = f"{tl['rv20'] * 100:.2f}%" if tl.get("rv20") is not None else "N/A"
        d10_s = f"{tl['dgs10_60_bp']:+.1f}bp" if tl.get("dgs10_60_bp") is not None else "N/A"
        lines.append(
            f"  - 长债腿 TMF (3x, {tm['signal_date']}): 收盘 {tm['close']:.2f} | TLT V5={tl['tlt_vote']} | RV20={t_rv_s} | DGS10_60d={d10_s} | 利率刹车={tl['rate_brake']} → TMF={tm['target_weight']*100:.1f}%"
        )
    return _format_broker_cash_tail(lines, plan, gold_sym)


FORTRESS_SHIELD_TIERS: dict[str, dict[str, Any]] = {
    "10x_cut": {
        "label": "10x降险纯1x现货护盾 (MDD 3.3% / ÷13x)",
        "is_1x_spot": True,
        "alpha": 0.088,
        "soft_dd": 0.015,
        "hard_dd": 0.032,
        "m_floor": 0.25,
        "band_dn": 0.020,
        "band_up": 0.030,
    },
    "5x_cut": {
        "label": "5x降险纯1x现货稳健 (MDD 8.6% / ÷5x)",
        "is_1x_spot": True,
        "alpha": 0.200,
        "soft_dd": 0.035,
        "hard_dd": 0.080,
        "m_floor": 0.30,
        "band_dn": 0.072,
        "band_up": 0.090,
    },
    "3x_cut": {
        "label": "3x降险纯1x现货均衡 (MDD 13.0% / ÷3.3x)",
        "is_1x_spot": True,
        "alpha": 0.3333,
        "soft_dd": 0.060,
        "hard_dd": 0.130,
        "m_floor": 0.30,
        "band_dn": 0.120,
        "band_up": 0.150,
    },
    "1x_core": {
        "label": "Layer1结构去毒成长核 (3x/2x ETF · 零融资)",
        "is_1x_spot": False,
        "alpha": 1.0,
        "soft_dd": 1.0,
        "hard_dd": 1.0,
        "m_floor": 1.0,
        "band_dn": 0.120,
        "band_up": 0.150,
    },
}


def compute_fortress_shield_signals(
    data_dir: Path,
    *,
    risk_tier: str = "10x_cut",
    rolling_dd: float = 0.0,
) -> tuple[dict[str, Any], dict[str, float]]:
    """计算两层闭环 Fortress-Shield 最新收盘信号（支持 10x/5x/3x 降险纯1x现货与 1x 去毒核心）。"""
    tier_key = risk_tier.lower()
    if tier_key not in FORTRESS_SHIELD_TIERS:
        raise ValueError(f"unsupported risk_tier: {risk_tier}")
    cfg = FORTRESS_SHIELD_TIERS[tier_key]

    qqq_df = load_tr_daily(data_dir / "QQQ-1d-tr.feather")
    soxx_df = load_tr_daily(data_dir / "SOXX-1d-tr.feather")
    xlk_df = load_tr_daily(data_dir / "XLK-1d-tr.feather")
    gld_df = load_tr_daily(data_dir / "GLD-1d-tr.feather")
    tlt_df = load_tr_daily(data_dir / "TLT-1d-tr.feather")
    bil_df = load_tr_daily(data_dir / "BIL-1d-tr.feather")
    vix_df = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m_df = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")

    full_idx = (
        qqq_df.index.intersection(soxx_df.index)
        .intersection(xlk_df.index)
        .intersection(gld_df.index)
        .intersection(tlt_df.index)
        .sort_values()
    )
    cal = full_idx.intersection(bil_df.index)
    lev_dfs: dict[str, pd.DataFrame] = {}
    if not cfg["is_1x_spot"]:
        for sym in ("SOXL", "TQQQ", "TECL", "UGL", "TMF"):
            lev_dfs[sym] = load_tr_daily(data_dir / f"{sym}-1d-tr.feather")
            cal = cal.intersection(lev_dfs[sym].index)
    cal = cal.sort_values()
    if len(cal) == 0:
        raise ValueError("empty common calendar for fortress_shield")

    last_day = cal[-1]
    soxx_f = soxx_df["tr_close"].reindex(full_idx)
    qqq_f = qqq_df["tr_close"].reindex(full_idx)
    xlk_f = xlk_df["tr_close"].reindex(full_idx)
    gld_f = gld_df["tr_close"].reindex(full_idx)
    tlt_f = tlt_df["tr_close"].reindex(full_idx)
    dgs2_t1 = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_t1 = load_fred_t1(data_dir / "DGS10.csv", full_idx)
    vix_ts = (vix_df["close"] / vix3m_df["close"]).reindex(full_idx).ffill()

    w_core_df = build_fortress_core_weights(
        full_idx, soxx_f, qqq_f, xlk_f, gld_f, tlt_f, dgs2_t1, dgs10_t1, vix_ts, fortress=True
    )
    if cfg["is_1x_spot"]:
        w_base_df = map_to_1x_spot_replica(w_core_df, float(cfg["alpha"]))
        shield_mult = compute_rolling_dd_multiplier(
            rolling_dd,
            soft_dd=float(cfg["soft_dd"]),
            hard_dd=float(cfg["hard_dd"]),
            m_floor=float(cfg["m_floor"]),
        )
        w_fin_row = w_base_df.loc[last_day] * shield_mult
        tot_w = float(w_fin_row.sum())
        if tot_w > 1.0 and tot_w > 0.0:
            w_fin_row = w_fin_row / tot_w
        risk_syms = ("SOXX", "QQQ", "XLK", "GLD", "TLT")
        prices_map = {
            "SOXX": float(soxx_df.loc[last_day, "close"]),
            "QQQ": float(qqq_df.loc[last_day, "close"]),
            "XLK": float(xlk_df.loc[last_day, "close"]),
            "GLD": float(gld_df.loc[last_day, "close"]),
            "TLT": float(tlt_df.loc[last_day, "close"]),
            "BIL": float(bil_df.loc[last_day, "close"]),
        }
    else:
        shield_mult = 1.0
        w_fin_row = w_core_df.loc[last_day]
        risk_syms = ("SOXL", "TQQQ", "TECL", "UGL", "TMF")
        prices_map = {
            sym: float(lev_dfs[sym].loc[last_day, "close"]) for sym in risk_syms
        }
        prices_map["BIL"] = float(bil_df.loc[last_day, "close"])

    shy_path = data_dir / "SHY-1d-tr.feather"
    if shy_path.exists():
        shy_df = load_tr_daily(shy_path)
        if last_day in shy_df.index:
            prices_map["SHY"] = float(shy_df.loc[last_day, "close"])

    dgs2_val = ((dgs2_t1 - dgs2_t1.shift(105)) * 100.0).loc[last_day]
    dgs10_60_val = ((dgs10_t1 - dgs10_t1.shift(60)) * 100.0).loc[last_day]
    dgs10_20_val = ((dgs10_t1 - dgs10_t1.shift(20)) * 100.0).loc[last_day]
    vts_val = vix_ts.loc[last_day]
    w_bil = max(0.0, 1.0 - float(w_fin_row.sum()))

    signals: dict[str, Any] = {
        sym: {
            "signal_date": str(last_day.date()),
            "close": round(prices_map[sym], 4),
            "target_weight": round(float(w_fin_row[sym]), 8),
            "rule": f"fortress_{tier_key}",
        }
        for sym in risk_syms
    }
    signals["BIL"] = {
        "signal_date": str(last_day.date()),
        "close": round(prices_map["BIL"], 4),
        "target_weight": round(w_bil, 8),
        "rule": "idle_cash_shield",
    }
    signals["meta"] = {
        "signal_date": str(last_day.date()),
        "risk_tier": tier_key,
        "label": cfg["label"],
        "is_1x_spot": cfg["is_1x_spot"],
        "alpha": float(cfg["alpha"]),
        "rolling_dd": round(max(0.0, float(rolling_dd)), 6),
        "shield_multiplier": round(shield_mult, 6),
        "dgs2_105d_bp": round(float(dgs2_val), 2) if pd.notna(dgs2_val) else None,
        "dgs10_60d_bp": round(float(dgs10_60_val), 2) if pd.notna(dgs10_60_val) else None,
        "dgs10_20d_bp": round(float(dgs10_20_val), 2) if pd.notna(dgs10_20_val) else None,
        "vix_ts": round(float(vts_val), 4) if pd.notna(vts_val) else None,
    }
    return signals, prices_map


def build_fortress_shield_plan(
    *,
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, float],
    risk_tier: str = "10x_cut",
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
) -> dict[str, Any]:
    """按零融资现金账户 + 滚动回撤护盾生成整数股先卖后买调仓清单。"""
    tier_key = risk_tier.lower()
    if tier_key not in FORTRESS_SHIELD_TIERS:
        raise ValueError(f"unsupported risk_tier: {risk_tier}")
    cfg = FORTRESS_SHIELD_TIERS[tier_key]
    risk_syms = ("SOXX", "QQQ", "XLK", "GLD", "TLT") if cfg["is_1x_spot"] else ("SOXL", "TQQQ", "TECL", "UGL", "TMF")
    plan = _build_dynamic_rebalance_plan(
        profile="fortress_shield",
        risk_syms=risk_syms,
        capital=capital,
        signals=signals,
        prices=prices,
        current_shares=current_shares,
        cash_etf=cash_etf,
        band_pp=float(cfg["band_up"]),
        band_down_pp=float(cfg["band_dn"]),
        band_up_pp=float(cfg["band_up"]),
        max_gross_lev=1.0,
    )
    plan["risk_tier"] = tier_key
    plan["is_1x_spot"] = bool(cfg["is_1x_spot"])
    return plan


def format_fortress_shield_report(plan: dict[str, Any]) -> str:
    meta = plan["signals"]["meta"]
    d2_s = f"{meta['dgs2_105d_bp']:+.1f}bp" if meta.get("dgs2_105d_bp") is not None else "N/A"
    d10_20_s = f"{meta['dgs10_20d_bp']:+.1f}bp" if meta.get("dgs10_20d_bp") is not None else "N/A"
    vts_s = f"{meta['vix_ts']:.3f}" if meta.get("vix_ts") is not None else "N/A"
    lines = [
        f"Fortress-Shield 降险闭环方案 ({meta['label']})｜资金 ${plan['capital_usd']:,.2f} · 现金 {plan['cash_etf']} · 滚动回撤={meta['rolling_dd']*100:.2f}% → 护盾乘数={meta['shield_multiplier']:.2f}x",
        f"最新已收盘信号 ({meta['signal_date']})｜DGS2_105d={d2_s} · DGS10_20d={d10_20_s} · VIX/VIX3M={vts_s}：",
    ]
    for sym, leg in plan["legs"].items():
        lines.append(
            f"  - {sym}: {leg['target_shares']} 股 (目标 {leg['target_weight']*100:.2f}% / 现 {leg['current_shares']} 股，市值 ${leg['post_usd']:,.2f}，{leg['reason']})"
        )
    cl = plan["cash_leg"]
    lines.append(
        f"  - {plan['cash_etf']} (生息现金防线): {cl['target_shares']} 股（现持 {cl['current_shares']} 股，市值 ${cl['post_usd']:,.2f}，{cl['reason']}）"
    )
    lines.append(
        f"资金占用：总市值 ${plan['total_invested_usd']:,.2f} | 留存现金 ${plan['residual_cash_usd']:,.2f} | 需融资 ${plan['margin_required_usd']:,.2f}"
    )
    if plan["actions"]:
        lines.append("执行指令（先卖后买）：")
        for act in plan["actions"]:
            lines.append(f"  - {act['side']} {act['shares']} 股 {act['symbol']} @ ~${act['price']:.2f}（约 ${act['est_usd']:,.2f}）")
    else:
        lines.append("执行指令：无需调仓")
    return "\n".join(lines)


def format_mdd30_report(plan: dict[str, Any]) -> str:
    q = plan["signals"]["QQQ"]
    g = plan["signals"]["GLD"]
    rv12_s = f"{q['rv12'] * 100:.2f}%" if q.get("rv12") is not None else "N/A"
    rv20_s = f"{g['rv20'] * 100:.2f}%" if g.get("rv20") is not None else "N/A"
    dgs_s = f"{q['dgs_delta_bp']:+.1f}bp" if q.get("dgs_delta_bp") is not None else "N/A"
    vts_s = f"{q['vix_ts']:.3f}" if q.get("vix_ts") is not None else "N/A"
    lines = [
        f"美股 ETF MDD≤30% 冠军方案 (F2-Opt)｜资金 ${plan['capital_usd']:,.2f} · 总杠杆上限 {plan['max_gross_lev']}x · 死区 {int(plan['band_pp']*100)}pp · 现金 {plan['cash_etf']}",
        "最新已收盘信号（t 收盘 → t+1 开盘或美东 15:55 执行）：",
        f"  - QQQ ({q['signal_date']}): 收盘 {q['close']:.2f} | SMA200={q['sma200']} (减仓={q['sma_off']}) | RV12={rv12_s} | DGS2_105d={dgs_s} | VIX/VIX3M={vts_s} | 刹车={q['brake_active']} | 目标权重={q['target_weight']*100:.1f}%",
        f"  - GLD ({g['signal_date']}): 收盘 {g['close']:.2f} | RV20={rv20_s} | V5投票={g['gld_vote']} | 目标权重={g['target_weight']*100:.1f}%",
        "目标持仓：",
    ]
    for sym, leg in plan["legs"].items():
        lines.append(
            f"  - {sym}: {leg['target_shares']} 股 (目标 {leg['target_weight']*100:.1f}% / 现 {leg['current_shares']} 股，市值 ${leg['post_usd']:,.2f}，{leg['reason']})"
        )
    cl = plan["cash_leg"]
    lines.append(
        f"  - {plan['cash_etf']} (闲置生息): {cl['target_shares']} 股（现持 {cl['current_shares']} 股，市值 ${cl['post_usd']:,.2f}，{cl['reason']}）"
    )
    lines.append(
        f"资金占用：总市值 ${plan['total_invested_usd']:,.2f} | 留存现金 ${plan['residual_cash_usd']:,.2f} | 需融资 ${plan['margin_required_usd']:,.2f}"
    )
    if plan["actions"]:
        lines.append("执行指令（先卖后买）：")
        for act in plan["actions"]:
            lines.append(f"  - {act['side']} {act['shares']} 股 {act['symbol']} @ ~${act['price']:.2f}（约 ${act['est_usd']:,.2f}）")
    else:
        lines.append("执行指令：无需调仓")
    return "\n".join(lines)


def build_spot_plan(
    *,
    capital: float,
    signals: dict[str, dict[str, Any]],
    prices: dict[str, float],
    weights: dict[str, float],
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "SHY",
    multiplier: float = 1.0,
    band: float = 0.10,
) -> dict[str, Any]:
    """根据资金规模、信号和当前持仓股数，计算整数股目标仓位与先卖后买调仓清单。"""
    if capital <= 0:
        raise ValueError("capital must be positive")
    if multiplier <= 0:
        raise ValueError("multiplier must be positive")
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError("weights must sum to 1.0")
    cash_sym = cash_etf.upper()
    if cash_sym not in prices or prices[cash_sym] <= 0:
        raise ValueError(f"missing positive price for cash ETF {cash_sym}")

    cur = {sym: int((current_shares or {}).get(sym, 0)) for sym in list(weights) + [cash_sym]}
    legs_out: dict[str, Any] = {}
    risk_changed = False

    for sym, weight in weights.items():
        px = float(prices[sym])
        if px <= 0:
            raise ValueError(f"price for {sym} must be positive")
        vote = max(0.0, min(1.0, float(signals[sym]["vote"])))
        full_leg = capital * multiplier * weight
        target_usd = full_leg * vote
        cur_qty = cur[sym]
        cur_usd = cur_qty * px

        if vote <= 0.0:
            target_qty = 0
            delta_qty = -cur_qty
            reason = "rebalance" if delta_qty != 0 else "no_change"
        else:
            desired_qty = math.floor(target_usd / px)
            if cur_qty == 0 or abs(target_usd - cur_usd) > band * full_leg:
                target_qty = desired_qty
                delta_qty = target_qty - cur_qty
                reason = "rebalance" if delta_qty != 0 else "no_change"
            else:
                target_qty = cur_qty
                delta_qty = 0
                reason = "within_band"

        if delta_qty != 0:
            risk_changed = True
        post_usd = target_qty * px
        legs_out[sym] = {
            "vote": vote,
            "weight": weight,
            "price": round(px, 4),
            "target_usd": round(target_usd, 2),
            "current_shares": cur_qty,
            "target_shares": target_qty,
            "delta_shares": delta_qty,
            "post_usd": round(post_usd, 2),
            "reason": reason,
        }

    risk_post_usd = sum(item["target_shares"] * float(prices[sym]) for sym, item in legs_out.items())
    cash_px = float(prices[cash_sym])
    cur_cash_qty = cur[cash_sym]
    cur_cash_usd = cur_cash_qty * cash_px
    cash_target_usd = max(0.0, capital - risk_post_usd)

    if cash_target_usd <= 0.0:
        target_cash_qty = 0
        delta_cash_qty = -cur_cash_qty
        cash_reason = "rebalance" if delta_cash_qty != 0 else "no_change"
    elif risk_changed or cur_cash_qty == 0 or abs(cash_target_usd - cur_cash_usd) > 0.02 * capital:
        target_cash_qty = math.floor(cash_target_usd / cash_px)
        delta_cash_qty = target_cash_qty - cur_cash_qty
        cash_reason = "rebalance" if delta_cash_qty != 0 else "no_change"
    else:
        target_cash_qty = cur_cash_qty
        delta_cash_qty = 0
        cash_reason = "within_band"

    cash_post_usd = target_cash_qty * cash_px
    total_invested_usd = risk_post_usd + cash_post_usd
    residual_usd = capital - total_invested_usd
    margin_required_usd = max(0.0, total_invested_usd - capital)

    all_items = list(legs_out.items()) + [
        (
            cash_sym,
            {
                "price": round(cash_px, 4),
                "target_usd": round(cash_target_usd, 2),
                "current_shares": cur_cash_qty,
                "target_shares": target_cash_qty,
                "delta_shares": delta_cash_qty,
                "post_usd": round(cash_post_usd, 2),
                "reason": cash_reason,
            },
        )
    ]

    sells = []
    buys = []
    for sym, info in all_items:
        dq = info["delta_shares"]
        if dq < 0:
            sells.append({"side": "SELL", "symbol": sym, "shares": -dq, "est_usd": round(-dq * float(prices[sym]), 2), "price": info["price"]})
        elif dq > 0:
            buys.append({"side": "BUY", "symbol": sym, "shares": dq, "est_usd": round(dq * float(prices[sym]), 2), "price": info["price"]})

    return {
        "capital_usd": round(capital, 2),
        "multiplier": multiplier,
        "cash_etf": cash_sym,
        "signals": signals,
        "legs": legs_out,
        "cash_leg": all_items[-1][1],
        "actions": sells + buys,
        "total_invested_usd": round(total_invested_usd, 2),
        "residual_cash_usd": round(residual_usd, 2),
        "margin_required_usd": round(margin_required_usd, 2),
    }


def format_chinese_report(plan: dict[str, Any]) -> str:
    lines = [
        f"美股现货 ETF 趋势篮子｜资金 ${plan['capital_usd']:,.2f} · 倍数 {plan['multiplier']}x · 现金载体 {plan['cash_etf']}",
        "最新已收盘信号：",
    ]
    for sym, sig in plan["signals"].items():
        extra = f"SMA200={sig['sma200']:.2f}" if sig["rule"] == "sma200" else f"明细={sig['rules']}"
        lines.append(f"  - {sym} ({sig['signal_date']}): 收盘 {sig['close']:.2f} | {extra} | vote={sig['vote']}")
    lines.append("目标持仓：")
    for sym, leg in plan["legs"].items():
        lines.append(
            f"  - {sym}: {leg['target_shares']} 股（现持 {leg['current_shares']} 股，市值 ${leg['post_usd']:,.2f}，状态 {leg['reason']}）"
        )
    cl = plan["cash_leg"]
    lines.append(
        f"  - {plan['cash_etf']} (闲置生息): {cl['target_shares']} 股（现持 {cl['current_shares']} 股，市值 ${cl['post_usd']:,.2f}，状态 {cl['reason']}）"
    )
    lines.append(
        f"资金占用：总市值 ${plan['total_invested_usd']:,.2f} | 留存现金 ${plan['residual_cash_usd']:,.2f} | 需融资 ${plan['margin_required_usd']:,.2f}"
    )
    if plan["actions"]:
        lines.append("执行指令（先卖后买，美东下一交易日开盘/日内）：")
        for act in plan["actions"]:
            lines.append(f"  - {act['side']} {act['shares']} 股 {act['symbol']} @ ~${act['price']:.2f}（约 ${act['est_usd']:,.2f}）")
    else:
        lines.append("执行指令：无需调仓")
    return "\n".join(lines)


def _adapt_v4_to_fp_cli(fp_mode: str) -> dict[str, Any]:
    raw = compute_v4_live_signal(mode=fp_mode, capital=1_000_000.0)
    fut_rename = {"MES / ES": "ES=F", "MNQ / NQ": "NQ=F", "ZN (10Y)": "ZN=F", "ZB (30Y)": "ZB=F", "MGC / GC": "GC=F"}
    weights: dict[str, float] = {}
    prices: dict[str, float] = {}
    for o in raw["orders"]:
        if o["instrument_type"] == "TBILL_COLLATERAL":
            prices["BIL"] = float(o["ref_etf_price"])
            continue
        sym = fut_rename.get(o["vehicle"], o["vehicle"])
        weights[sym] = round(float(o["weight"]), 6)
        if o["instrument_type"] == "SPOT_ETF":
            prices[sym] = float(o["ref_etf_price"])
    if "BIL" not in prices:
        bil_df = pd.read_feather(ROOT / "var" / "tmp" / "us_etf_spot" / "v3_universe" / "BIL-1d-tr.feather")
        prices["BIL"] = float(bil_df["close"].iloc[-1])
    return {
        "fp_mode": fp_mode,
        "signal_date": raw["signal_date"],
        "exec_timing": raw["exec_timing"],
        "account_type": f"FP-v4 ({raw['description']})",
        "max_gross_leverage": 1.0 if raw["track"] == "cash_1x" else 6.0,
        "weights": weights,
        "risk_weight_sum": round(float(raw["gross_exposure_x"]), 6),
        "physical_etf_weight_sum": round(float(raw["physical_etf_weight_sum"]), 6),
        "futures_notional_weight_sum": round(float(raw["futures_notional_weight_sum"]), 6),
        "cash_bil_weight": round(float(raw["bil_collateral_weight"]), 6),
        "asset_prices": prices,
        "regime": {
            "architecture_version": "FP-v4",
            "parameter_count": 3,
            "target_vol": float(raw["target_vol"]),
            "port_cov_vol_ann_pct": round(float(raw["target_vol"]) * 100.0, 2),
            "g_macro": 1.0,
            "finra_est_maint_margin_pct": 0.0,
            "vix_vix3m": 1.0,
            "dgs2_105d_chg_bp": 0.0,
            "irx_pct": 4.218,
            "eq_macro_brake": False,
            "tmf_rate_brake": False,
            "soxx_vs_qqq_rs_strong": False,
            "btc_cache_end_date": raw["signal_date"],
            "btc_stale_vs_etf_close": False,
            "last_active_btc_snapshot_weights": {},
        },
    }


def compute_first_principles_signals(
    data_dir: Path,
    *,
    fp_mode: str = "orthogonal_lowdd",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute causal First-Principles signal snapshot & reference prices."""
    if fp_mode in V4_PRESETS:
        raw_sig = _adapt_v4_to_fp_cli(fp_mode)
    elif fp_mode in FP_V3_MODES:
        raw_sig = compute_fp_v3_live_signals(data_dir, fp_mode=fp_mode)
    else:
        raw_sig = compute_fp_live_signals(data_dir, fp_mode=fp_mode)
    return raw_sig, raw_sig["asset_prices"]


def build_first_principles_plan(
    *,
    capital: float,
    signals: dict[str, Any],
    prices: dict[str, Any],
    current_shares: dict[str, int] | None = None,
    cash_etf: str = "BIL",
) -> dict[str, Any]:
    """Build dollar/share allocation plan for any `--profile first_principles` tier."""
    cur_map = current_shares or {}
    weights = dict(signals["weights"])
    risk_sum = float(signals["risk_weight_sum"])
    cash_w = float(signals["cash_bil_weight"])

    target_usd: dict[str, float] = {
        sym: round(float(capital) * float(w), 2)
        for sym, w in weights.items()
    }
    target_usd[cash_etf] = round(float(capital) * cash_w, 2)

    target_shares: dict[str, int] = {}
    actions: list[dict[str, Any]] = []
    all_syms = list(weights.keys()) + [cash_etf]
    fut_syms = {"ES=F", "NQ=F", "GC=F", "ZN=F", "ZB=F"}
    for sym in all_syms:
        direct_px = prices.get(sym)
        is_proxy_ref = direct_px is None
        px = direct_px
        if px is None and sym == "IBIT":
            px = prices.get("IBIT_spot_BTC_ref")
        elif px is None and sym == "BITX":
            px = prices.get("BITX_idx_ref")
        cur_sh = int(cur_map.get(sym, 0))
        can_calc_shares = (
            isinstance(px, (int, float))
            and float(px) > 0.0
            and sym not in fut_syms
            and (not is_proxy_ref or sym not in {"IBIT", "BITX"})
        )
        if can_calc_shares:
            tgt_sh = int(round(target_usd[sym] / float(px)))
            target_shares[sym] = tgt_sh
            diff_sh = tgt_sh - cur_sh
            if diff_sh != 0:
                actions.append(
                    {
                        "symbol": sym,
                        "side": "BUY" if diff_sh > 0 else "SELL",
                        "shares": abs(diff_sh),
                        "price": round(float(px), 4),
                        "est_usd": round(abs(diff_sh) * float(px), 2),
                    }
                )
    actions.sort(key=lambda x: (0 if x["side"] == "SELL" else 1, -x["est_usd"]))

    return {
        "profile": "first_principles",
        "fp_mode": signals["fp_mode"],
        "signal_date": signals["signal_date"],
        "exec_timing": signals["exec_timing"],
        "account_type": signals["account_type"],
        "capital_usd": round(float(capital), 2),
        "max_gross_leverage": signals["max_gross_leverage"],
        "weights": weights,
        "risk_weight_sum": round(risk_sum, 6),
        "cash_etf": cash_etf,
        "cash_weight": round(cash_w, 6),
        "target_usd": target_usd,
        "target_shares": target_shares,
        "asset_prices": prices,
        "regime": signals["regime"],
        "actions": actions,
    }


def format_first_principles_report(plan: dict[str, Any]) -> str:
    """Format readable Chinese execution report for `--profile first_principles`."""
    reg = plan["regime"]
    sdate = plan["signal_date"]
    fpm = plan["fp_mode"]
    acct = plan["account_type"]
    cap = plan["capital_usd"]
    rsum = plan["risk_weight_sum"]
    cw = plan["cash_weight"]
    c_etf = plan["cash_etf"]
    vts_v = reg["vix_vix3m"]
    d2_bp = reg["dgs2_105d_chg_bp"]
    irx_v = reg["irx_pct"]
    eq_br = reg["eq_macro_brake"]
    tmf_br = reg["tmf_rate_brake"]
    rs_s = reg["soxx_vs_qqq_rs_strong"]
    btc_end = reg["btc_cache_end_date"]
    btc_stale = reg["btc_stale_vs_etf_close"]
    exec_tm = plan["exec_timing"]
    lines = [
        f"第一性原理实盘信号 | 日期={sdate} | 模式={fpm} | 账户={acct}",
        f"总资金=${cap:,.2f} | 执行时机={exec_tm} | 风险总权重={rsum:.2%} | 现金{c_etf}={cw:.2%}",
    ]
    fut_syms = {"ES=F", "NQ=F", "GC=F", "ZN=F", "ZB=F"}
    if reg.get("architecture_version") in {"FP-v3", "FP-v4"}:
        arch_v = reg.get("architecture_version")
        p_cnt = reg.get("parameter_count", 5)
        tv_v = reg.get("target_vol", 0.0)
        pvol_pct = reg.get("port_cov_vol_ann_pct", 0.0)
        g_mac = reg.get("g_macro", 1.0)
        mm_pct = reg.get("finra_est_maint_margin_pct", 0.0)
        phys_sum = sum(float(v) for k, v in plan["weights"].items() if k not in fut_syms)
        fut_sum = sum(float(v) for k, v in plan["weights"].items() if k in fut_syms)
        lines.append(
            f"架构={arch_v} ({p_cnt}参数正交超额趋势风险平价) | target_vol={tv_v:.3f} | 预测波动率={pvol_pct:.2f}% | "
            f"现货ETF={phys_sum:.2%} | CME期货名义敞口={fut_sum:.2%} | 融资借款=0.00%"
        )
        lines.append(
            f"宏观状态: g_macro={g_mac:.3f} | VIX/VIX3M={vts_v:.4f} | DGS2_105d={d2_bp:+.1f}bp | IRX={irx_v:.3f}%"
        )
    else:
        lines.append(
            f"宏观/体制状态: VIX/VIX3M={vts_v:.4f} | DGS2_105d={d2_bp:+.1f}bp | IRX={irx_v:.3f}% | eq_brake={eq_br} | tmf_brake={tmf_br} | SOXX/QQQ强={rs_s}"
        )
    if btc_stale and fpm != "pure_etf":
        last_snap = reg["last_active_btc_snapshot_weights"]
        lines.append(f"  [离线提示] BTC本地日线截至 {btc_end}（早于ETF {sdate}），严格离线安全零配，最后BTC有效日权重={last_snap}")
    lines.append("目标配置权重与金额：")
    for sym, w in plan["weights"].items():
        usd = plan["target_usd"].get(sym, 0.0)
        sh = plan["target_shares"].get(sym)
        if abs(w) > 1e-6 or usd > 0.0:
            if sh is not None:
                sh_txt = f" ({sh} 股)"
            elif sym in fut_syms:
                sh_txt = " (CME期货名义敞口，以合约乘数折算手数)"
            else:
                sh_txt = " (以IBIT/BITX市价折算股数)"
            lines.append(f"  - {sym:6s}: {w:7.2%} | ${usd:12,.2f}{sh_txt}")
    c_usd = plan["target_usd"].get(c_etf, 0.0)
    c_sh = plan["target_shares"].get(c_etf, 0)
    lines.append(f"  - {c_etf:6s}: {cw:7.2%} | ${c_usd:12,.2f} ({c_sh} 股)")
    if plan["actions"]:
        lines.append("调仓指令（先卖后买，美东下一交易日开盘 T+1 Open）：")
        for act in plan["actions"]:
            s_side = act["side"]
            s_sh = act["shares"]
            s_sym = act["symbol"]
            s_px = act["price"]
            s_usd = act["est_usd"]
            lines.append(f"  - {s_side} {s_sh} 股 {s_sym} @ ~${s_px:.2f}（约 ${s_usd:,.2f}）")
    else:
        lines.append("调仓指令：无需调仓")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="Compute read-only US ETF spot/margin basket signals and share orders.")
    p.add_argument("--profile", default="classic", choices=["classic", "mdd30", "broker_tqqq", "broker_soxl", "broker_relay", "fortress_shield", "first_principles"])
    p.add_argument(
        "--fp-mode",
        default="orthogonal_lowdd",
        choices=["pure_etf", "orthogonal_lowdd", "ultra_short_uw", "supercycle_1x", "supercycle_2x", "finra_overlay"] + list(FP_V3_MODES) + sorted(V4_PRESETS),
    )
    p.add_argument("--no-refresh", action="store_true", help="Explicitly stay offline on local feather cache")
    p.add_argument("--capital", type=float, default=10000.0)
    p.add_argument("--qqq-weight", type=float, default=0.7)
    p.add_argument("--gld-weight", type=float, default=0.3)
    p.add_argument("--gold-etf", default="UGL", choices=["UGL", "GLD", "NONE", "ugl", "gld", "none"])
    p.add_argument("--soxl-mode", default="balanced", choices=["balanced", "strict"])
    p.add_argument("--relay-mode", default="balanced", choices=["balanced", "strict", "ultra", "max_wealth", "lowdd"])
    p.add_argument("--risk-tier", default="10x_cut", choices=["10x_cut", "5x_cut", "3x_cut", "1x_core"])
    p.add_argument("--rolling-dd", type=float, default=0.0, help="Trailing 180d drawdown fraction (e.g. 0.02 for 2%%)")
    p.add_argument("--no-tmf", action="store_true")
    p.add_argument("--multiplier", type=float, default=None)
    p.add_argument("--cash-etf", default=None, choices=["SHY", "BIL", "shy", "bil"])
    p.add_argument("--band", type=float, default=None)
    p.add_argument("--cur-qqq", type=int, default=0)
    p.add_argument("--cur-soxx", type=int, default=0)
    p.add_argument("--cur-xlk", type=int, default=0)
    p.add_argument("--cur-tlt", type=int, default=0)
    p.add_argument("--cur-gld", type=int, default=0)
    p.add_argument("--cur-tqqq", type=int, default=0)
    p.add_argument("--cur-tecl", type=int, default=0)
    p.add_argument("--cur-soxl", type=int, default=0)
    p.add_argument("--cur-gold", type=int, default=0)
    p.add_argument("--cur-tmf", type=int, default=0)
    p.add_argument("--cur-cash", type=int, default=0)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--refresh-via-tokyo", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    if args.refresh_via_tokyo and not args.no_refresh:
        refresh_data_via_tokyo(data_dir)

    if args.profile == "first_principles":
        cash_sym = (args.cash_etf or "BIL").upper()
        signals, prices = compute_first_principles_signals(data_dir, fp_mode=args.fp_mode)
        cur_shares: dict[str, int] = {
            "SOXL": args.cur_soxl,
            "TQQQ": args.cur_tqqq,
            "TECL": args.cur_tecl,
            "UGL": args.cur_gold,
            "TMF": args.cur_tmf,
            "QQQ": args.cur_qqq,
            "SOXX": args.cur_soxx,
            cash_sym: args.cur_cash,
        }
        plan = build_first_principles_plan(
            capital=args.capital,
            signals=signals,
            prices=prices,
            current_shares=cur_shares,
            cash_etf=cash_sym,
        )
        if args.json:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            print(format_first_principles_report(plan))
        return 0

    if args.profile == "fortress_shield":
        cash_sym = (args.cash_etf or "BIL").upper()
        signals, prices = compute_fortress_shield_signals(
            data_dir, risk_tier=args.risk_tier, rolling_dd=args.rolling_dd
        )
        if signals["meta"]["is_1x_spot"]:
            cur_shares: dict[str, int] = {
                "SOXX": args.cur_soxx,
                "QQQ": args.cur_qqq,
                "XLK": args.cur_xlk,
                "GLD": args.cur_gld,
                "TLT": args.cur_tlt,
                cash_sym: args.cur_cash,
            }
        else:
            cur_shares = {
                "SOXL": args.cur_soxl,
                "TQQQ": args.cur_tqqq,
                "TECL": args.cur_tecl,
                "UGL": args.cur_gold,
                "TMF": args.cur_tmf,
                cash_sym: args.cur_cash,
            }
        plan = build_fortress_shield_plan(
            capital=args.capital,
            signals=signals,
            prices=prices,
            risk_tier=args.risk_tier,
            current_shares=cur_shares,
            cash_etf=cash_sym,
        )
        if args.json:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            print(format_fortress_shield_report(plan))
        return 0

    if args.profile == "broker_relay":
        gold_sym = args.gold_etf.upper()
        cash_sym = (args.cash_etf or "BIL").upper()
        use_tmf = not args.no_tmf
        b_dn = 0.12 if args.band is None else args.band
        b_up = 0.15 if args.band is None else args.band
        signals, prices = compute_broker_relay_signals(
            data_dir, mode=args.relay_mode, gold_etf=gold_sym, use_tmf=use_tmf
        )
        cur_gold = args.cur_gold if (args.cur_gold != 0 or gold_sym != "GLD") else args.cur_gld
        cur_shares: dict[str, int] = {"SOXL": args.cur_soxl, "TQQQ": args.cur_tqqq, cash_sym: args.cur_cash}
        if "TECL" in signals:
            cur_shares["TECL"] = args.cur_tecl
        if gold_sym != "NONE":
            cur_shares[gold_sym] = cur_gold
        if use_tmf:
            cur_shares["TMF"] = args.cur_tmf
        plan = build_broker_relay_plan(
            capital=args.capital,
            signals=signals,
            prices=prices,
            gold_etf=gold_sym,
            use_tmf=use_tmf,
            relay_mode=args.relay_mode,
            current_shares=cur_shares,
            cash_etf=cash_sym,
            band_down_pp=b_dn,
            band_up_pp=b_up,
        )
        if args.json:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            print(format_broker_relay_report(plan))
        return 0

    if args.profile == "broker_soxl":
        gold_sym = args.gold_etf.upper()
        cash_sym = (args.cash_etf or "BIL").upper()
        band_val = 0.15 if args.band is None else args.band
        signals, prices = compute_broker_soxl_signals(data_dir, mode=args.soxl_mode, gold_etf=gold_sym)
        cur_gold = args.cur_gold if (args.cur_gold != 0 or gold_sym != "GLD") else args.cur_gld
        cur_shares: dict[str, int] = {"SOXL": args.cur_soxl, cash_sym: args.cur_cash}
        if gold_sym != "NONE":
            cur_shares[gold_sym] = cur_gold
        plan = build_broker_soxl_plan(
            capital=args.capital,
            signals=signals,
            prices=prices,
            gold_etf=gold_sym,
            soxl_mode=args.soxl_mode,
            current_shares=cur_shares,
            cash_etf=cash_sym,
            band_pp=band_val,
        )
        if args.json:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            print(format_broker_soxl_report(plan))
        return 0

    if args.profile == "broker_tqqq":
        gold_sym = args.gold_etf.upper()
        cash_sym = (args.cash_etf or "BIL").upper()
        band_val = 0.15 if args.band is None else args.band
        signals, prices = compute_broker_tqqq_signals(data_dir, gold_etf=gold_sym)
        cur_gold = args.cur_gold if (args.cur_gold != 0 or gold_sym != "GLD") else args.cur_gld
        cur_shares: dict[str, int] = {"TQQQ": args.cur_tqqq, cash_sym: args.cur_cash}
        if gold_sym != "NONE":
            cur_shares[gold_sym] = cur_gold
        plan = build_broker_tqqq_plan(
            capital=args.capital,
            signals=signals,
            prices=prices,
            gold_etf=gold_sym,
            current_shares=cur_shares,
            cash_etf=cash_sym,
            band_pp=band_val,
        )
        if args.json:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            print(format_broker_tqqq_report(plan))
        return 0

    if args.profile == "mdd30":
        cash_sym = (args.cash_etf or "BIL").upper()
        band_val = 0.25 if args.band is None else args.band
        max_lev = 2.0 if args.multiplier is None else args.multiplier
        signals, prices = compute_mdd30_signals(data_dir, max_gross_lev=max_lev)
        plan = build_mdd30_plan(
            capital=args.capital,
            signals=signals,
            prices=prices,
            current_shares={"QQQ": args.cur_qqq, "GLD": args.cur_gld, cash_sym: args.cur_cash},
            cash_etf=cash_sym,
            band_pp=band_val,
            max_gross_lev=max_lev,
        )
        if args.json:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            print(format_mdd30_report(plan))
        return 0

    cash_sym = (args.cash_etf or "SHY").upper()
    band_val = 0.10 if args.band is None else args.band
    mult_val = 1.0 if args.multiplier is None else args.multiplier
    signals, prices = compute_etf_signals(data_dir)
    plan = build_spot_plan(
        capital=args.capital,
        signals=signals,
        prices=prices,
        weights={"QQQ": args.qqq_weight, "GLD": args.gld_weight},
        current_shares={"QQQ": args.cur_qqq, "GLD": args.cur_gld, cash_sym: args.cur_cash},
        cash_etf=cash_sym,
        multiplier=mult_val,
        band=band_val,
    )
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        print(format_chinese_report(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
