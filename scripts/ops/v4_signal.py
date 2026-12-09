#!/usr/bin/env python3
"""FP-v4 live T+1 Open rebalance CLI (Zero-Magic-Number Orthogonal Excess-Trend Risk Parity).

Supports both 100% legal real-world account tracks:
  1. Strict 1.0x Cash ETF Account (zero margin, zero futures, any brokerage/IRA):
       v4_fortress_lowdd      : 3-Pillar Ex-BTC Fortress (28y MDD ~9.5%)
       v4_cash_balanced_exbtc : 3-Pillar Ex-BTC Balanced (28y MDD ~18.8%)
       v4_cash_accel          : 4-Pillar + IBIT Balanced (28y MDD ~18.8%)
       v4_cash_growth         : 4-Pillar + IBIT Growth   (28y MDD ~25.6%)
  2. Segregated CME Futures + T-Bill Collateral Account (IBKR Pro / Futures FCM, zero margin loan):
       v4_futures_core_exbtc  : CME ES/NQ/ZN/ZB/GC + BIL Ex-BTC (28y MDD ~18.8%)
       v4_futures_balanced    : CME ES/NQ/ZN/ZB/GC + BIL + Spot IBIT (28y MDD ~18.8%)
       v4_futures_okx_match   : CME ES/NQ/ZN/ZB/GC + BIL + Spot IBIT (28y MDD ~35.5%, matches live OKX MDD)

Examples (One-Click Presets):
  # Plan A (100% Pure Cash ETF Account, Max-Kelly <=45% MDD):
  python3 scripts/ops/v4_signal.py --preset plan_a --capital 100000 --peak-nav 100000
  # Plan A Doomsday-Safe (caps even synthetic 2000+2022 triple crash <50%):
  python3 scripts/ops/v4_signal.py --preset plan_a_safe --capital 100000 --peak-nav 100000
  # Refresh daily market data first, then print Plan A orders:
  python3 scripts/ops/v4_signal.py --refresh --preset plan_a --capital 100000 --peak-nav 100000
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.fp_v4_critical_audit_and_engine import (  # noqa: E402
    V4_PRESETS,
    compute_v4_dynamic_4pillar_signal,
    compute_v4_live_signal,
)

SHORTCUT_PRESETS: dict[str, dict[str, object]] = {
    "plan_a": {"mode": "v4_cash_okx_match", "max_4p": 1.00, "prof": "full", "cb_lo": 0.26, "cb_hi": 0.44},
    "plan_a_safe": {"mode": "v4_cash_growth", "max_4p": 1.00, "prof": "full", "cb_lo": 0.20, "cb_hi": 0.36},
    "dyn65": {"mode": "v4_cash_growth", "max_4p": 0.65, "prof": "lowdd", "cb_lo": 0.18, "cb_hi": 0.30},
    "plan_c": {"mode": "v4_futures_mdd45", "max_4p": 0.80, "prof": "full", "cb_lo": 0.26, "cb_hi": 0.44},
    "plan_c_safe": {"mode": "v4_futures_growth", "max_4p": 0.80, "prof": "full", "cb_lo": 0.20, "cb_hi": 0.36},
}


def refresh_all_v4_data() -> None:
    """Refresh Yahoo daily feathers + FRED DGS2/DGS10 for both v3_universe and us_etf_spot."""
    from research.basket_legs.fp_v3_data_universe import V3_DATA_DIR, download_and_cache_v3_universe

    spot_dir = ROOT / "var" / "tmp" / "us_etf_spot"
    spot_dir.mkdir(parents=True, exist_ok=True)
    for fred_id in ("DGS2", "DGS10"):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            (spot_dir / f"{fred_id}.csv").write_bytes(resp.read())

    end_str = str(dt.date.today() + dt.timedelta(days=1))
    download_and_cache_v3_universe(force_refresh=True, end_date=end_str)
    sync_stems = (
        "SPY", "QQQ", "XLK", "SOXX", "XLE", "DBC", "GLD", "TLT", "IEF", "SHY", "BIL",
        "TQQQ", "TECL", "QLD", "UGL", "TMF", "SOXL", "UPRO", "SQQQ", "VIX", "VIX3M", "IRX",
    )
    for stem in sync_stems:
        src = V3_DATA_DIR / f"{stem}-1d-tr.feather"
        if src.exists():
            shutil.copy2(src, spot_dir / f"{stem}-1d-tr.feather")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(SHORTCUT_PRESETS), default=None, help="One-click shortcut (e.g. plan_a, plan_a_safe, dyn65)")
    ap.add_argument("--refresh", action="store_true", help="Pull latest daily bars from Yahoo Finance & FRED before computing signal")
    ap.add_argument("--mode", choices=sorted(V4_PRESETS), default="v4_futures_balanced")
    ap.add_argument("--target-vol", type=float, default=None, help="Optional custom annualized target vol (e.g. 0.15)")
    ap.add_argument("--dyn-4pillar-max", type=float, default=None, help="Enable dynamic 4Pillar turbo sleeve up to cap (e.g. 0.65 or 1.0)")
    ap.add_argument(
        "--dyn-4pillar-profile",
        choices=("lowdd", "full"),
        default="lowdd",
        help="'lowdd' (CB 18->30%%, <=25-35%% MDD) or 'full' (eq_scale=1.0, btc_cap=0.50, CB 26->44%%, <=45%% MDD)",
    )
    ap.add_argument("--account-1y-dd", type=float, default=None, help="Your live account trailing 1-year drawdown fraction (e.g. 0.10 for 10%%)")
    ap.add_argument("--peak-nav", type=float, default=None, help="Highest total account value over the past 12 months (auto-computes 1Y DD vs --capital)")
    ap.add_argument("--cb-start", type=float, default=None, help="Optional custom 1Y DD throttle start (e.g. 0.20 for 20%%)")
    ap.add_argument("--cb-hard", type=float, default=None, help="Optional custom 1Y DD hard shutoff (e.g. 0.36 for 36%%)")
    ap.add_argument("--capital", type=float, default=1_000_000.0, help="Current total account value in USD")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.refresh:
        refresh_all_v4_data()

    mode = args.mode
    dyn_max = args.dyn_4pillar_max
    dyn_prof = args.dyn_4pillar_profile
    cb_lo = args.cb_start
    cb_hi = args.cb_hard
    if args.preset is not None:
        sc = SHORTCUT_PRESETS[args.preset]
        mode = str(sc["mode"])
        dyn_max = float(sc["max_4p"]) if dyn_max is None else dyn_max
        dyn_prof = str(sc["prof"])
        cb_lo = float(sc["cb_lo"]) if cb_lo is None else cb_lo
        cb_hi = float(sc["cb_hi"]) if cb_hi is None else cb_hi

    if args.account_1y_dd is not None:
        acct_dd = float(args.account_1y_dd)
    elif args.peak_nav is not None and args.peak_nav > 0:
        acct_dd = max(0.0, 1.0 - float(args.capital) / float(args.peak_nav))
    else:
        acct_dd = 0.0

    if dyn_max is not None and dyn_max > 0.0:
        plan = compute_v4_dynamic_4pillar_signal(
            base_mode=mode,
            max_4pillar=dyn_max,
            account_1y_dd=acct_dd,
            capital=args.capital,
            sleeve_profile=dyn_prof,
            cb_start=cb_lo,
            cb_hard=cb_hi,
        )
    else:
        plan = compute_v4_live_signal(mode=mode, capital=args.capital, target_vol_override=args.target_vol)
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    print(f"FP-v4 实盘调仓指令 | 信号日={plan['signal_date']} | 模式={plan['mode']} ({plan['description']})")
    print(f"总资金=${plan['capital_usd']:,.2f} | 执行={plan['exec_timing']} | target_vol={plan['target_vol']:.3f}")
    print(
        f"总名义敞口={plan['gross_exposure_x']:.2f}x | 现货ETF={plan['physical_etf_weight_sum']:.2%} | "
        f"CME期货名义={plan['futures_notional_weight_sum']:.2%} | BIL国债抵押/现金={plan['bil_collateral_weight']:.2%} | "
        f"融资借款={plan['margin_loan_weight']:.2%}"
    )
    z_txt = " | ".join(f"{k}:{v:+.2f}" for k, v in plan.get("pillar_excess_sharpe_z", {}).items())
    print(f"多周期超额趋势得分 (z > 0 入场): {z_txt}")
    if "tech_leadership_votes" in plan:
        tv = plan["tech_leadership_votes"]
        print(
            f"4Pillar动态涡轮状态: 当前配比={plan['dynamic_4pillar_alpha']:.1%} (底仓FP-v4={plan['dynamic_fpv4_weight']:.1%}) | "
            f"科技领涨三票={tv['QQQ_gt_SMA200']}+{tv['QQQ_vs_SPY_gt_SMA126']}+{tv['SOXX_vs_SPY_gt_SMA126']} ({tv['score']:.2f}) | "
            f"子策略1Y回撤={plan['sleeve_4pillar_1y_dd']:.1%} (保护={plan['sleeve_4pillar_1y_dd_cushion']:.2f}) | "
            f"账户1Y回撤保护={plan['account_1y_dd_cushion']:.2f}"
        )
        print(
            f"涡轮点火雷达: 票1 QQQ(${tv['qqq_close']:.2f} vs SMA200 ${tv['qqq_sma200']:.2f}, 距点火{tv['qqq_dist_to_trigger_pct']:+.2f}%) | "
            f"票2 QQQ/SPY(距点火{tv['qqq_spy_dist_to_trigger_pct']:+.2f}%) | "
            f"票3 SOXX/SPY(距点火{tv['soxx_spy_dist_to_trigger_pct']:+.2f}%)"
        )
    print("目标持仓明细：")
    for o in plan["orders"]:
        eq_txt = f"等值 ~{o['shares_equiv']:,d} 股参考价 ${o['ref_etf_price']:.2f}" if o["instrument_type"] == "CME_FUTURE" else f"{o['shares_equiv']:,d} 股 @ ${o['ref_etf_price']:.2f}"
        print(
            f"  - [{o['instrument_type']:16s}] {o['pillar_asset']:15s} -> {o['vehicle']:9s} | "
            f"权重={o['weight']:6.2%} | ${o['notional_usd']:>13,.2f} ({eq_txt})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
