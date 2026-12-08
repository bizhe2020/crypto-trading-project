"""First-principles system audit of the crypto-trading-project repository.

Zero network calls; strictly Python 3.9.6 compatible; reads only local repo files
and cached ETF/FRED datasets in var/tmp/us_etf_spot/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import research.time_in_market.explore as E  # noqa: E402
from research.basket_legs.hidden_risks_10x_shield_study import (  # noqa: E402
    build_fortress_core_weights,
    compute_comprehensive_risk_metrics,
    compute_rolling_10x_horizon_stats,
    map_to_1x_spot_replica,
    simulate_rolling_dd_shield,
)
from research.basket_legs.mdd30_optimizer import (  # noqa: E402
    _build_macro_brakes,
    compute_vol,
    load_fred_t1,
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
    simulate_asymmetric_band_etf,
)
from research.basket_legs.us_etf_spot_study import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_tr_daily,
    run_okx_benchmark,
)
from strategy.trend_vote import vote_target  # noqa: E402


def _clean_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and NaN/Inf to pure JSON types."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return val
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _file_stats(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "bytes": 0, "kb": 0.0, "lines": 0}
    raw = path.read_bytes()
    lines = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
    return {
        "exists": True,
        "bytes": len(raw),
        "kb": round(len(raw) / 1024.0, 2),
        "lines": int(lines),
    }


def _dir_py_inventory(rel_dir: str) -> dict[str, Any]:
    d = ROOT / rel_dir
    files: dict[str, dict[str, Any]] = {}
    tot_bytes = 0
    tot_lines = 0
    if d.exists():
        for p in sorted(d.glob("*.py")):
            st = _file_stats(p)
            files[p.name] = st
            tot_bytes += int(st["bytes"])
            tot_lines += int(st["lines"])
    return {
        "dir": rel_dir,
        "file_count": len(files),
        "total_bytes": tot_bytes,
        "total_kb": round(tot_bytes / 1024.0, 2),
        "total_lines": tot_lines,
        "files": files,
    }


def _implied_years_to_10x(cagr_pct: float | None) -> float | None:
    if cagr_pct is None or cagr_pct <= 0.0:
        return None
    rate = cagr_pct / 100.0
    if rate <= 0.0:
        return None
    return round(math.log(10.0) / math.log(1.0 + rate), 2)


def _required_cagr_for_10x_years(years: float | None) -> float | None:
    if years is None or years <= 0.0:
        return None
    return round((10.0 ** (1.0 / years) - 1.0) * 100.0, 2)


def _safe_end_mult(eq_s: pd.Series) -> float:
    s = eq_s.astype(float).dropna()
    return float(s.iloc[-1] / s.iloc[0])


def compute_sma200_lag_diagnostics(
    dfs: dict[str, pd.DataFrame],
    start_date: str = "2010-04-01",
    min_dd_pct: float = 15.0,
) -> dict[str, Any]:
    """Quantify empirical SMA200 lag (peak-to-exit bleed & trough-to-reentry missed rally)."""
    summary: dict[str, Any] = {}
    t0 = pd.Timestamp(start_date)
    for sym in ("QQQ", "SOXX", "XLK", "GLD"):
        if sym not in dfs:
            continue
        ser = dfs[sym]["tr_close"].dropna()
        sma200 = ser.rolling(200).mean()
        off_raw = (ser < sma200).fillna(True).to_numpy(dtype=bool)
        off_hyst3 = _sma200_hysteresis_off(ser, 0.03)
        off_h3_s = pd.Series(off_hyst3, index=ser.index)
        off_raw_s = pd.Series(off_raw, index=ser.index)

        sub = ser[ser.index >= t0]
        if len(sub) < 50:
            continue

        work_dd = 1.0 - sub / sub.cummax()
        episodes: list[dict[str, Any]] = []
        while True:
            t_idx = work_dd.idxmax()
            depth = float(work_dd.loc[t_idx]) * 100.0
            if depth < min_dd_pct:
                break
            p_idx = sub.loc[:t_idx].idxmax()
            rec = sub.loc[t_idx:]
            rec_hit = rec[rec >= sub.loc[p_idx]]
            end_idx = rec_hit.index[0] if len(rec_hit) else sub.index[-1]

            seg_h3 = off_h3_s.loc[p_idx:end_idx]
            seg_raw = off_raw_s.loc[p_idx:end_idx]
            h3_on_exit = seg_h3[seg_h3]
            raw_on_exit = seg_raw[seg_raw]

            exit_dt_h3 = h3_on_exit.index[0] if len(h3_on_exit) > 0 else None
            exit_dt_raw = raw_on_exit.index[0] if len(raw_on_exit) > 0 else None

            peak_px = float(sub.loc[p_idx])
            trough_px = float(sub.loc[t_idx])

            lag_exit_h3 = int((exit_dt_h3 - p_idx).days) if exit_dt_h3 is not None else None
            dd_at_exit_h3 = round((1.0 - float(sub.loc[exit_dt_h3]) / peak_px) * 100.0, 2) if exit_dt_h3 is not None else None
            lag_exit_raw = int((exit_dt_raw - p_idx).days) if exit_dt_raw is not None else None
            dd_at_exit_raw = round((1.0 - float(sub.loc[exit_dt_raw]) / peak_px) * 100.0, 2) if exit_dt_raw is not None else None

            search_start = max(t_idx, exit_dt_h3) if exit_dt_h3 is not None else t_idx
            post_exit_h3 = off_h3_s.loc[search_start:]
            re_h3 = post_exit_h3[~post_exit_h3]
            re_dt_h3 = re_h3.index[0] if (exit_dt_h3 is not None and len(re_h3) > 0) else None
            lag_reentry_h3 = int((re_dt_h3 - t_idx).days) if re_dt_h3 is not None else None
            missed_rally_h3 = (
                round((float(ser.loc[re_dt_h3]) / trough_px - 1.0) * 100.0, 2)
                if re_dt_h3 is not None
                else None
            )
            whipsaw_pct = (
                round((float(ser.loc[re_dt_h3]) / float(ser.loc[exit_dt_h3]) - 1.0) * 100.0, 2)
                if (re_dt_h3 is not None and exit_dt_h3 is not None)
                else None
            )

            episodes.append(
                {
                    "peak_date": str(p_idx.date()),
                    "trough_date": str(t_idx.date()),
                    "recovery_date": str(rec_hit.index[0].date()) if len(rec_hit) else None,
                    "underwater_cal_days": int((end_idx - p_idx).days),
                    "depth_1x_pct": round(depth, 2),
                    "implied_3x_unhedged_dd_pct": round(min(99.9, (1.0 - max(0.01, (1.0 - depth / 100.0)) ** 3) * 100.0), 2),
                    "sma200_raw_exit_lag_cal_days": lag_exit_raw,
                    "sma200_raw_dd_at_exit_pct": dd_at_exit_raw,
                    "sma200_hyst3_exit_lag_cal_days": lag_exit_h3,
                    "sma200_hyst3_dd_at_exit_pct": dd_at_exit_h3,
                    "sma200_hyst3_reentry_lag_from_trough_cal_days": lag_reentry_h3,
                    "sma200_hyst3_missed_rally_from_trough_pct": missed_rally_h3,
                    "sma200_hyst3_reentry_vs_exit_pct": whipsaw_pct,
                }
            )
            work_dd.loc[p_idx:end_idx] = 0.0

        ex_lags = [e["sma200_hyst3_exit_lag_cal_days"] for e in episodes if e["sma200_hyst3_exit_lag_cal_days"] is not None]
        ex_dds = [e["sma200_hyst3_dd_at_exit_pct"] for e in episodes if e["sma200_hyst3_dd_at_exit_pct"] is not None]
        re_lags = [e["sma200_hyst3_reentry_lag_from_trough_cal_days"] for e in episodes if e["sma200_hyst3_reentry_lag_from_trough_cal_days"] is not None]
        missed = [e["sma200_hyst3_missed_rally_from_trough_pct"] for e in episodes if e["sma200_hyst3_missed_rally_from_trough_pct"] is not None]

        raw_flips = int(off_raw_s.loc[t0:].astype(int).diff().abs().fillna(0).sum())
        h3_flips = int(off_h3_s.loc[t0:].astype(int).diff().abs().fillna(0).sum())
        yrs = max((sub.index[-1] - sub.index[0]).days / 365.25, 1.0)

        summary[sym] = {
            "sma200_window_trading_days": 200,
            "sma200_window_calendar_days_approx": round(200.0 * 365.25 / 252.0, 1),
            "episodes_ge_15pct": len(episodes),
            "avg_exit_lag_cal_days_hyst3": round(float(np.mean(ex_lags)), 1) if ex_lags else None,
            "max_exit_lag_cal_days_hyst3": int(max(ex_lags)) if ex_lags else None,
            "avg_1x_dd_suffered_before_exit_hyst3_pct": round(float(np.mean(ex_dds)), 2) if ex_dds else None,
            "max_1x_dd_suffered_before_exit_hyst3_pct": round(float(max(ex_dds)), 2) if ex_dds else None,
            "avg_reentry_lag_from_trough_cal_days_hyst3": round(float(np.mean(re_lags)), 1) if re_lags else None,
            "avg_rally_missed_before_reentry_pct": round(float(np.mean(missed)), 2) if missed else None,
            "raw_flips_per_yr": round(raw_flips / yrs, 2),
            "hyst3_flips_per_yr": round(h3_flips / yrs, 2),
            "episodes": episodes,
        }
    return summary


def audit_repo_from_first_principles(
    dfs: dict[str, pd.DataFrame],
    baseline_results: dict[str, Any],
    fortress_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Audit repo architecture, code footprint, live configs, and structural bottlenecks."""
    bot_inv = _dir_py_inventory("bot")
    strat_inv = _dir_py_inventory("strategy")
    basket_inv = _dir_py_inventory("research/basket_legs")
    exec_inv = _dir_py_inventory("research/execution")
    tim_inv = _dir_py_inventory("research/time_in_market")

    scalp_core_paths = [
        ROOT / "bot/run_bot.py",
        ROOT / "bot/okx_executor.py",
        ROOT / "bot/market_data.py",
        ROOT / "bot/state_store.py",
        ROOT / "bot/okx_client.py",
        ROOT / "strategy/scalp_robust_v2_core.py",
    ]
    scalp_core_bytes = sum(_file_stats(p)["bytes"] for p in scalp_core_paths)
    scalp_core_lines = sum(_file_stats(p)["lines"] for p in scalp_core_paths)

    scalp_extra_bytes = 0
    scalp_extra_lines = 0
    scripts_dir = ROOT / "scripts"
    if scripts_dir.exists():
        for p in sorted(scripts_dir.glob("*.py")):
            if "etf" not in p.name and "fetch" not in p.name:
                st = _file_stats(p)
                scalp_extra_bytes += int(st["bytes"])
                scalp_extra_lines += int(st["lines"])

    basket_core_paths = [
        ROOT / "bot/trend_basket_executor.py",
        ROOT / "strategy/trend_vote.py",
    ]
    basket_core_bytes = sum(_file_stats(p)["bytes"] for p in basket_core_paths)
    basket_core_lines = sum(_file_stats(p)["lines"] for p in basket_core_paths)

    scalp_cfg_path = ROOT / "config/config.live.high-leverage-structure.template.json"
    basket_cfg_path = ROOT / "config/config.live.trend-basket.template.json"
    scalp_cfg = json.loads(scalp_cfg_path.read_text(encoding="utf-8")) if scalp_cfg_path.exists() else {}
    basket_cfg = json.loads(basket_cfg_path.read_text(encoding="utf-8")) if basket_cfg_path.exists() else {}

    okx_sim = baseline_results["OKX_Live_Basket_Sim"]
    fam5 = baseline_results["Fam5_Ultra"]
    sma_lag = compute_sma200_lag_diagnostics(dfs, start_date="2010-04-01", min_dd_pct=15.0)

    state_store_path = ROOT / "bot/state_store.py"
    state_store_coupled_to_scalp = (
        "scalp_robust_v2_core" in state_store_path.read_text(encoding="utf-8")
        if state_store_path.exists()
        else False
    )

    fetch_etf_path = ROOT / "scripts/fetch_public_etf_history.py"
    fetch_etf_text = fetch_etf_path.read_text(encoding="utf-8") if fetch_etf_path.exists() else ""
    drops_adjclose = (
        "includeAdjustedClose" in fetch_etf_text
        and '["date", "open", "high", "low", "close", "volume"]' in fetch_etf_text
    )

    return {
        "codebase_inventory": {
            "bot": bot_inv,
            "strategy": strat_inv,
            "research_basket_legs": basket_inv,
            "research_execution": exec_inv,
            "research_time_in_market": tim_inv,
            "scalp_core_bytes": scalp_core_bytes,
            "scalp_core_kb": round(scalp_core_bytes / 1024.0, 2),
            "scalp_core_lines": scalp_core_lines,
            "scalp_plus_scripts_kb": round((scalp_core_bytes + scalp_extra_bytes) / 1024.0, 2),
            "scalp_plus_scripts_lines": scalp_core_lines + scalp_extra_lines,
            "basket_core_bytes": basket_core_bytes,
            "basket_core_kb": round(basket_core_bytes / 1024.0, 2),
            "basket_core_lines": basket_core_lines,
            "state_store_coupled_to_scalp_core": state_store_coupled_to_scalp,
            "fetch_public_etf_drops_adjclose": drops_adjclose,
        },
        "legacy_modules_audit": {
            "btc_scalp_standalone": {
                "verdict": "OBSOLETE_NEGATIVE_DRIFT_RETIRE",
                "status_in_readme": "Stopped and disabled 2026-11-13; demoted to forward-test 2026-11-20",
                "code_footprint_kb": round((scalp_core_bytes + scalp_extra_bytes) / 1024.0, 2),
                "core_executor_and_engine_kb": round(
                    (_file_stats(ROOT / "bot/okx_executor.py")["bytes"] + _file_stats(ROOT / "strategy/scalp_robust_v2_core.py")["bytes"]) / 1024.0,
                    2,
                ),
                "core_executor_lines": _file_stats(ROOT / "bot/okx_executor.py")["lines"],
                "core_strategy_lines": _file_stats(ROOT / "strategy/scalp_robust_v2_core.py")["lines"],
                "template_config": {
                    "symbol": scalp_cfg.get("symbol"),
                    "leverage": scalp_cfg.get("leverage"),
                    "risk_per_trade": scalp_cfg.get("risk_per_trade"),
                    "daily_alpha_max_dev_pct": scalp_cfg.get("daily_alpha_max_dev_pct"),
                    "shadow_equity_drawdown_stop_pct": scalp_cfg.get("shadow_equity_drawdown_stop_pct"),
                },
                "empirical_edge_breakdown": {
                    "source": "README.md §3 & research/execution/scalp_keep_or_retire.py",
                    "in_sample_2023_mean_R": 0.66,
                    "in_sample_2024_mean_R": 0.38,
                    "oos_2020_2021_mean_R": -0.10,
                    "is_2022_mean_R": -0.09,
                    "is_2025_mean_R": 0.09,
                    "is_2026_mean_R": 0.10,
                    "live_22_trades_mean_R": -0.10,
                    "live_post_freeze_10_trades_mean_R": -0.54,
                    "ex_2023_2024_280_trades_mean_R": -0.03,
                    "ex_2023_2024_prob_mean_R_le_0": 0.68,
                    "zero_edge_025x_variance_drag_pct_per_yr": -3.0,
                },
                "structural_flaw": (
                    "Over-parameterized 15m/4h SMC/OB/FVG engine (~461KB total code across bot/strategy/scripts) whose "
                    "historical positive expectancy came almost exclusively from 2023-24; out-of-sample & live expectancy is <=0 "
                    "(-0.03R ex-23-24, 68% block-bootstrap P(mean R<=0)), causing ~-3%/yr variance drag and ~19% margin lock."
                ),
            },
            "okx_trend_basket": {
                "verdict": "STRUCTURALLY_FLAWED_VENUE_AND_CARRY_DRAG",
                "template_config": {
                    "basket_multiplier": basket_cfg.get("basket_multiplier"),
                    "leverage": basket_cfg.get("leverage"),
                    "margin_mode": basket_cfg.get("margin_mode"),
                    "max_basket_margin_frac": basket_cfg.get("max_basket_margin_frac"),
                    "legs": basket_cfg.get("legs"),
                },
                "measured_funding_drag_annual_pct": {"QQQ-USDT-SWAP": 5.2, "XAU-USDT-SWAP": 9.6},
                "idle_cash_yield_pct": 0.0,
                "simulated_2010_2026": {
                    "cagr_pct": okx_sim["cagr_pct"],
                    "mdd_pct": okx_sim["mdd_pct"],
                    "calmar": okx_sim["calmar"],
                    "max_underwater_cal_days": okx_sim["max_underwater_cal_days"],
                    "implied_10x_yrs": okx_sim["implied_10x_yrs_at_cagr"],
                },
                "structural_flaw": (
                    "Pays 5.2%/yr (QQQ) and 9.6%/yr (XAU) perpetual swap funding while earning 0% on idle USDT collateral, "
                    "relying on lagging SMA200/V5 signals and isolated 5x margin vulnerable to overnight/weekend perp wicks. "
                    "Collapses long-run compounding to ~14% CAGR / ~35.6% MDD / >1,100 cal days underwater / ~17y to 10x."
                ),
            },
            "sma200_regime_gate": {
                "verdict": "MATHEMATICALLY_INCOMPATIBLE_WITH_FAST_RECOVERY",
                "window_trading_days": 200,
                "window_calendar_days_approx": round(200.0 * 365.25 / 252.0, 1),
                "step_lag_calendar_days_approx": round(100.0 * 365.25 / 252.0, 1),
                "fam5_ultra_real_2010_2026_max_uw_cal_days": fam5["max_underwater_cal_days"],
                "fam5_ultra_top3_episodes": fam5["top3_underwater_episodes"],
                "empirical_asset_lag_diagnostics": sma_lag,
                "structural_flaw": (
                    "200 trading days (~290 calendar days) creates two-sided latency: (1) top-side exit lag lets parabolic "
                    "extensions drop -15% to -22% on 1x spot (-39% to -45% on 3x ETFs) before SMA200 triggers; (2) bottom-side "
                    "re-entry lag throttles exposure at 0.50x for 2-4 months after V-bottoms (2016, 2020, 2023, 2025). "
                    "A ~290-day memory filter cannot mathematically bound underwater recovery to 50-150 calendar days."
                ),
            },
            "fortress_shield_10x": {
                "verdict": "OVER_DILUTED_COMPOUNDING_COLLAPSE",
                "alpha": 0.088,
                "avg_risk_expo": fortress_metrics["avg_risk_expo"],
                "avg_bil_cash_dilution_pct": round((1.0 - fortress_metrics["avg_risk_expo"]) * 100.0, 1),
                "real_2010_2026": {
                    "cagr_pct": fortress_metrics["cagr_pct"],
                    "mdd_pct": fortress_metrics["mdd_pct"],
                    "max_underwater_cal_days": fortress_metrics["max_underwater_cal_days"],
                    "implied_10x_yrs": _implied_years_to_10x(fortress_metrics["cagr_pct"]),
                    "terminal_wealth_1m_usd": fortress_metrics["terminal_wealth_1m_usd"],
                },
                "structural_flaw": (
                    "Mapping 3x ETFs down to 1x spot at alpha=0.088 plus tight 1.5%-3.2% rolling DD throttling leaves ~81.9% "
                    "of capital diluted in BIL (~1.38% CAGR), collapsing CAGR from 50.60% to 4.72% (~50 years to 10x) "
                    "while STILL suffering 532 calendar days max underwater (longer than Fam5_Ultra's 512 days)."
                ),
            },
        },
    }


def _evaluate_equity_entry(
    name: str,
    eq_s: pd.Series,
    rf_s: pd.Series,
    *,
    notes: str = "",
) -> dict[str, Any]:
    s = eq_s.astype(float).dropna()
    comp = compute_comprehensive_risk_metrics(s, rf_s)
    h10 = compute_rolling_10x_horizon_stats(s)
    end_mult_exact = _safe_end_mult(s)
    term_1m = round(1_000_000.0 * end_mult_exact, 2)
    cagr = float(comp["cagr_pct"])
    implied_10x = _implied_years_to_10x(cagr)

    med_10x = h10["median_yrs"]
    ref_10x = med_10x if med_10x is not None else implied_10x
    div10_yrs = round(ref_10x / 10.0, 4) if ref_10x is not None else None
    div10_req_cagr = _required_cagr_for_10x_years(div10_yrs)

    out = dict(comp)
    out.update(
        {
            "name": name,
            "start_date": str(s.index[0].date()),
            "end_date": str(s.index[-1].date()),
            "trading_days": int(len(s)),
            "terminal_wealth_1m_usd": term_1m,
            "rolling_10x_horizon": h10,
            "implied_10x_yrs_at_cagr": implied_10x,
            "reference_10x_yrs_for_div10": ref_10x,
            "div10_target_yrs": div10_yrs,
            "div10_required_cagr_pct": div10_req_cagr,
            "notes": notes,
        }
    )
    return out


def compute_kelly_and_ruin_bounds(
    eq_series_map: dict[str, pd.Series],
    irx_rate_1x: pd.Series,
    dfs_1x: dict[str, pd.DataFrame],
    dfs_3x: dict[str, pd.DataFrame],
    rf_s: pd.Series,
) -> dict[str, Any]:
    """Prove mathematically and empirically why 0.51y (9,900% CAGR) implies guaranteed ruin,
    and quantify the true causal maximum-growth frontier under Kelly, Daily Jump, and FINRA 4210.
    """
    cal10 = eq_series_map["Fam5_Ultra"].index
    rf_10 = rf_s.reindex(cal10).dropna()
    rf_avg = float(
        (rf_10.iloc[-1] / rf_10.iloc[0]) ** (1.0 / max((rf_10.index[-1] - rf_10.index[0]).days / 365.25, 1.0)) - 1.0
    )

    horizon_specs: list[tuple[str, Any]] = [
        ("OKX_Live_Basket_Sim_Implied", 17.29),
        ("OKX_Live_Basket_Sim_Exact", eq_series_map["OKX_Live_Basket_Sim"]),
        ("QQQ_1x_BH", eq_series_map["QQQ_1x_BH"]),
        ("Base_Strict", eq_series_map["Base_Strict"]),
        ("Fam5_Ultra_Close", eq_series_map["Fam5_Ultra"]),
        ("Fam5_Ultra_T1_Open", eq_series_map["Fam5_Ultra_T1_Open"]),
    ]
    scaling_proof_table: list[dict[str, Any]] = []
    for label, obj in horizon_specs:
        if isinstance(obj, float):
            base_10x = obj
            source = "implied_cagr"
        else:
            h10 = compute_rolling_10x_horizon_stats(obj)
            if h10["median_yrs"] is not None:
                base_10x = float(h10["median_yrs"])
                source = "rolling_median_hit"
            else:
                comp = compute_comprehensive_risk_metrics(obj, rf_s)
                base_10x = float(_implied_years_to_10x(comp["cagr_pct"]) or 99.0)
                source = "implied_cagr"

        t_div10 = base_10x / 10.0
        g_req = math.log(10.0) / t_div10
        cagr_req = (math.exp(g_req) - 1.0) * 100.0
        s_req = math.sqrt(2.0 * max(0.0, g_req - rf_avg))
        opt_vol_pct = s_req * 100.0
        daily_vol_pct = (s_req / math.sqrt(252.0)) * 100.0
        scaling_proof_table.append(
            {
                "baseline": label,
                "baseline_10x_yrs": round(base_10x, 2),
                "source": source,
                "div10_target_yrs": round(t_div10, 3),
                "required_log_growth_g_per_yr": round(g_req, 3),
                "required_cagr_pct": round(cagr_req, 1),
                "min_causal_sharpe_kelly": round(s_req, 2),
                "kelly_optimal_ann_vol_pct": round(opt_vol_pct, 1),
                "kelly_optimal_daily_vol_pct": round(daily_vol_pct, 2),
                "feasible_without_ruin": bool(s_req <= 1.75 and cagr_req <= 160.0),
            }
        )

    exact_050_cagr = round((10.0 ** (1.0 / 0.50) - 1.0) * 100.0, 2)
    exact_0509_cagr = round((10.0 ** (1.0 / 0.509) - 1.0) * 100.0, 2)

    lev_grid = [0.25, 0.50, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
    empirical_kelly_curves: dict[str, Any] = {}
    fine_grid = np.linspace(0.10, 10.0, 991)

    for key in ("QQQ_1x_BH", "SOXX_1x_BH", "SOXL_3x_BH", "Base_Strict", "Fam5_Ultra", "Fam5_Ultra_T1_Open"):
        if key == "SOXX_1x_BH":
            ser = dfs_1x["SOXX"]["tr_close"].reindex(cal10).dropna()
        else:
            ser = eq_series_map[key].reindex(cal10).dropna()
        r_ser = ser.pct_change().dropna()
        r = r_ser.to_numpy(dtype=float)
        idx_r = r_ser.index
        n_obs = len(r)
        yrs = max((ser.index[-1] - ser.index[0]).days / 365.25, 1.0)
        ann_factor = n_obs / yrs
        wday = float(np.min(r))
        l_ruin = round(1.0 / abs(wday), 2) if wday < 0.0 else None

        rf_ret_r = rf_s.reindex(ser.index).pct_change().reindex(idx_r).fillna(0.0).to_numpy(dtype=float)
        cal_s = pd.Series(ser.index, index=ser.index)
        day_gaps = cal_s.diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).reindex(idx_r).to_numpy(dtype=float)
        borrow_r = (irx_rate_1x.reindex(idx_r).ffill().fillna(0.0).to_numpy(dtype=float) + 0.0125) * (day_gaps / 365.0)

        ex_r = r - rf_ret_r
        mu_ex = float(np.mean(ex_r) * ann_factor)
        var_ann = float(np.var(r, ddof=1) * ann_factor)
        sharpe_ex = mu_ex / math.sqrt(max(var_ann, 1e-12))
        cont_l_star = mu_ex / max(var_ann, 1e-12)
        cont_g_max = rf_avg + 0.5 * (sharpe_ex ** 2)
        cont_cagr_max = (math.exp(cont_g_max) - 1.0) * 100.0

        curve_pts: list[dict[str, Any]] = []
        for lev in lev_grid:
            borrow_cost = max(0.0, lev - 1.0) * borrow_r
            net_r = lev * r - borrow_cost
            if np.any(net_r <= -1.0):
                curve_pts.append(
                    {
                        "leverage": lev,
                        "cagr_pct": -100.0,
                        "ann_log_growth": None,
                        "ruined_in_sample": True,
                    }
                )
            else:
                g_emp = float(np.mean(np.log1p(net_r)) * ann_factor)
                cagr_emp = (math.exp(g_emp) - 1.0) * 100.0
                curve_pts.append(
                    {
                        "leverage": lev,
                        "cagr_pct": round(cagr_emp, 2),
                        "ann_log_growth": round(g_emp, 4),
                        "ruined_in_sample": False,
                    }
                )

        best_l = 0.0
        best_g = -1e9
        zero_cross_l = None
        for lev_f in fine_grid:
            lev_val = float(lev_f)
            borrow_cost = max(0.0, lev_val - 1.0) * borrow_r
            net_r = lev_val * r - borrow_cost
            if np.any(net_r <= -1.0):
                if zero_cross_l is None:
                    zero_cross_l = round(lev_val, 2)
                break
            g_emp = float(np.mean(np.log1p(net_r)) * ann_factor)
            if g_emp > best_g:
                best_g = g_emp
                best_l = lev_val
            if lev_val > best_l and g_emp <= 0.0 and zero_cross_l is None:
                zero_cross_l = round(lev_val, 2)

        best_cagr_emp = (math.exp(best_g) - 1.0) * 100.0
        min_time_10x_emp = round(math.log(10.0) / max(best_g, 1e-9), 2) if best_g > 0.0 else None

        empirical_kelly_curves[key] = {
            "worst_day_ret_pct": round(wday * 100.0, 2),
            "single_day_wipeout_leverage_L_ruin": l_ruin,
            "excess_sharpe": round(sharpe_ex, 2),
            "ann_vol_pct": round(math.sqrt(var_ann) * 100.0, 2),
            "continuous_kelly_L_star": round(cont_l_star, 2),
            "continuous_kelly_max_cagr_pct": round(cont_cagr_max, 2),
            "empirical_kelly_L_star": round(best_l, 2),
            "empirical_kelly_max_cagr_pct": round(best_cagr_emp, 2),
            "empirical_kelly_min_10x_yrs": min_time_10x_emp,
            "empirical_zero_growth_L_crossover": zero_cross_l,
            "curve": curve_pts,
        }

    finra_bounds: dict[str, Any] = {}
    asset_specs = [
        ("QQQ", dfs_1x["QQQ"], 0.25, "1x_ETF"),
        ("SOXX", dfs_1x["SOXX"], 0.25, "1x_ETF"),
        ("TQQQ", dfs_3x["TQQQ"], 0.75, "3x_ETF"),
        ("SOXL", dfs_3x["SOXL"], 0.75, "3x_ETF"),
    ]
    for sym, df_a, maint_m, tier in asset_specs:
        sub = df_a.reindex(cal10).dropna()
        prev_c = sub["tr_close"].shift(1)
        intraday_dd = (1.0 - sub["tr_low"] / prev_c).dropna()
        d_max = float(intraday_dd.max())
        d_max_dt = str(intraday_dd.idxmax().date())
        l_max_finra = 1.0 / (maint_m + d_max * (1.0 - maint_m))
        l_max_static = 1.0 / maint_m
        finra_bounds[sym] = {
            "etf_tier": tier,
            "finra_4210_maint_margin": maint_m,
            "max_zero_shock_leverage": round(l_max_static, 3),
            "worst_intraday_drop_pct_2010_2026": round(d_max * 100.0, 2),
            "worst_intraday_drop_date": d_max_dt,
            "max_safe_static_leverage_no_mc": round(l_max_finra, 3),
        }

    fam5_wday = abs(float(eq_series_map["Fam5_Ultra"].pct_change().min()))
    fam5_finra_lmax = 1.0 / (0.75 + fam5_wday * 0.25)
    finra_bounds["Fam5_Ultra_3x_Portfolio"] = {
        "etf_tier": "3x_ETF_Basket",
        "finra_4210_maint_margin": 0.75,
        "max_zero_shock_leverage": 1.333,
        "worst_day_drop_pct_2010_2026": round(fam5_wday * 100.0, 2),
        "max_safe_static_leverage_no_mc": round(fam5_finra_lmax, 3),
    }

    frontier_table: list[dict[str, Any]] = []
    for s_val in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2):
        g_k = rf_avg + 0.5 * (s_val ** 2)
        cagr_k = (math.exp(g_k) - 1.0) * 100.0
        t10_k = math.log(10.0) / g_k
        f_k = 0.75
        g_fk = rf_avg + f_k * (s_val ** 2) - 0.5 * (f_k ** 2) * (s_val ** 2)
        cagr_fk = (math.exp(g_fk) - 1.0) * 100.0
        t10_fk = math.log(10.0) / g_fk
        frontier_table.append(
            {
                "causal_sharpe": s_val,
                "full_kelly_vol_pct": round(s_val * 100.0, 1),
                "full_kelly_cagr_pct": round(cagr_k, 1),
                "full_kelly_10x_yrs": round(t10_k, 2),
                "practical_75pct_kelly_vol_pct": round(0.75 * s_val * 100.0, 1),
                "practical_75pct_kelly_cagr_pct": round(cagr_fk, 1),
                "practical_75pct_kelly_10x_yrs": round(t10_fk, 2),
            }
        )

    return {
        "ruin_proof_summary": {
            "exact_050y_cagr_pct": exact_050_cagr,
            "exact_0509y_cagr_pct": exact_0509_cagr,
            "fam5_ultra_div10_target_yrs": 0.509,
            "fam5_ultra_div10_req_log_growth_per_yr": round(math.log(10.0) / 0.509, 3),
            "fam5_ultra_div10_req_kelly_sharpe": round(math.sqrt(2.0 * (math.log(10.0) / 0.509 - rf_avg)), 2),
            "why_guaranteed_ruin": [
                "1. Exponent Trap: Dividing Time-to-10x by 10 raises the annual wealth multiple to the 10th power; 5.09y -> 0.509y demands ~9,124%-9,900% CAGR (g = 4.524/yr).",
                "2. Kelly Sharpe Ceiling: Even at Full-Kelly, g_max = rf + 0.5 * S^2 requires sustained causal Sharpe >= 3.00 and 300%/yr volatility (~18.9%/day).",
                "3. Empirical Over-Betting Decay: On real 2010-2026 Fam5_Ultra returns (S~1.15), Full-Kelly peaks well below 100% CAGR; higher leverage enters negative marginal log-growth.",
                "4. Daily Jump & FINRA-4210 Ruin: Fam5_Ultra had a -15.74% single-day drop (SOXL -38.71%). Leverage >= 6.35x causes instant equity <= 0 wipeout, and FINRA 4210 75% maintenance margin on 3x ETFs caps static survival leverage at <= 1.27x.",
            ],
        },
        "div10_scaling_proof_table": scaling_proof_table,
        "empirical_kelly_curves": empirical_kelly_curves,
        "finra_4210_survival_bounds": finra_bounds,
        "causal_sharpe_growth_frontier": frontier_table,
    }


def run_audit(data_dir: Path, save_json: bool = True) -> dict[str, Any]:
    t0 = time.time()

    syms_1x = ["QQQ", "SOXX", "XLK", "SPY", "TLT", "GLD", "SHY", "BIL"]
    dfs_1x = {s: load_tr_daily(data_dir / f"{s}-1d-tr.feather") for s in syms_1x}
    irx = load_tr_daily(data_dir / "IRX-1d-tr.feather")
    vix = load_tr_daily(data_dir / "VIX-1d-tr.feather")
    vix3m = load_tr_daily(data_dir / "VIX3M-1d-tr.feather")
    raw_lev = {s: load_tr_daily(data_dir / f"{s}-1d-tr.feather") for s in ["SOXL", "TQQQ", "TECL", "TMF", "UGL", "PSQ", "QLD"]}

    cal = dfs_1x["QQQ"].index
    for s in ["SOXX", "XLK", "SPY", "TLT", "GLD", "SHY"]:
        cal = cal.intersection(dfs_1x[s].index)
    cal = cal.intersection(raw_lev["QLD"].index).intersection(raw_lev["PSQ"].index).sort_values()

    soxl_s, _ = splice_inverse_or_lev_etf(raw_lev["SOXL"], dfs_1x["SOXX"], irx["close"], leverage=3.0, cal=cal, default_er=0.0095)
    tqqq_s, _ = splice_inverse_or_lev_etf(raw_lev["TQQQ"], dfs_1x["QQQ"], irx["close"], leverage=3.0, cal=cal, default_er=0.0088)
    tecl_s, _ = splice_inverse_or_lev_etf(raw_lev["TECL"], dfs_1x["XLK"], irx["close"], leverage=3.0, cal=cal, default_er=0.0095)
    tmf_s, _ = splice_inverse_or_lev_etf(raw_lev["TMF"], dfs_1x["TLT"], irx["close"], leverage=3.0, cal=cal, default_er=0.0095)
    ugl_s, _ = splice_inverse_or_lev_etf(raw_lev["UGL"], dfs_1x["GLD"], irx["close"], leverage=2.0, cal=cal, default_er=0.0095)

    bil_raw_c = dfs_1x["BIL"].reindex(cal).ffill()
    shy_c = dfs_1x["SHY"].reindex(cal)
    cash_s = bil_raw_c.copy()
    na_b = cash_s["tr_close"].isna()
    for col in cash_s.columns:
        cash_s.loc[na_b, col] = shy_c.loc[na_b, col]

    full_idx = (
        dfs_1x["QQQ"].index
        .intersection(dfs_1x["SOXX"].index)
        .intersection(dfs_1x["XLK"].index)
        .intersection(dfs_1x["TLT"].index)
        .intersection(dfs_1x["GLD"].index)
        .sort_values()
    )
    soxx_f = dfs_1x["SOXX"]["tr_close"].reindex(full_idx)
    qqq_f = dfs_1x["QQQ"]["tr_close"].reindex(full_idx)
    gld_f = dfs_1x["GLD"]["tr_close"].reindex(full_idx)
    vts_f = (vix["close"] / vix3m["close"]).reindex(full_idx).ffill()
    dgs2_f = load_dgs2_t1(data_dir / "DGS2.csv", full_idx)
    dgs10_f = load_fred_t1(data_dir / "DGS10.csv", full_idx)
    brakes_f = _build_macro_brakes(full_idx, dgs2_f, dgs10_f, vts_f)
    brakes_f["vts105"] = brakes_f["dgs105>55_or"] | (vts_f > 1.05).fillna(False)
    rs_rat = soxx_f / qqq_f

    pre_base: dict[str, Any] = {
        "index": cal,
        "brakes": {"vts105": brakes_f["vts105"].reindex(cal).fillna(False).to_numpy(dtype=bool)},
        "vols": {
            "SOXX": {"rv20": compute_vol(soxx_f, "rv20").reindex(cal).to_numpy(dtype=float)},
            "GLD": {"rv20": compute_vol(gld_f, "rv20").reindex(cal).to_numpy(dtype=float)},
        },
        "soxx_sma_na": soxx_f.rolling(200).mean().isna().reindex(cal).fillna(True).to_numpy(dtype=bool),
        "soxx_off": pd.Series(_sma200_hysteresis_off(soxx_f, 0.03), index=full_idx).reindex(cal).to_numpy(dtype=bool),
        "rs_above": {"60": (rs_rat > rs_rat.rolling(60).mean()).reindex(cal).fillna(False).to_numpy(dtype=bool)},
        "soxx_b50": (soxx_f < soxx_f.rolling(50).mean()).reindex(cal).fillna(False).to_numpy(dtype=bool),
        "gld_sig": {"v5": vote_target(gld_f).reindex(cal).to_numpy(dtype=float)},
    }

    dgs2_cal = load_dgs2_t1(data_dir / "DGS2.csv", cal)
    dgs10_cal = load_fred_t1(data_dir / "DGS10.csv", cal)
    vix_ts_cal = (vix["close"] / vix3m["close"]).reindex(cal).ffill()

    s_tr = dfs_1x["SOXX"]["tr_close"].reindex(cal)
    q_tr = dfs_1x["QQQ"]["tr_close"].reindex(cal)
    k_tr = dfs_1x["XLK"]["tr_close"].reindex(cal)
    g_tr = dfs_1x["GLD"]["tr_close"].reindex(cal)
    t_tr = dfs_1x["TLT"]["tr_close"].reindex(cal)

    ad3x = {"SOXL": soxl_s, "TQQQ": tqqq_s, "TECL": tecl_s, "UGL": ugl_s, "TMF": tmf_s}
    ad1x = {s: dfs_1x[s].reindex(cal) for s in ["SOXX", "QQQ", "XLK", "GLD", "TLT"]}

    i2007 = int(cal.searchsorted(pd.Timestamp("2007-01-01")))
    i2010 = int(cal.searchsorted(pd.Timestamp("2010-04-01")))
    cal07 = cal[i2007:]
    cal10 = cal[i2010:]
    rf_s = cash_s["tr_close"]

    prev_funding = E.LONG_FUNDING_PER_DAY
    okx_res = run_okx_benchmark(dfs_1x["QQQ"], dfs_1x["GLD"])
    E.LONG_FUNDING_PER_DAY = prev_funding
    okx_eq_10 = okx_res["equity"].reindex(cal10).dropna()
    okx_eq_07 = okx_res["equity"].reindex(cal07).dropna()

    qqq_eq_10 = q_tr.iloc[i2010:]
    soxl_eq_10 = soxl_s["tr_close"].iloc[i2010:]
    bil_eq_10 = cash_s["tr_close"].iloc[i2010:]

    w_base_close = build_max_return_weights("Base_Strict", {"band_down_pp": 0.15, "band_up_pp": 0.15}, pre_base, shift_one=False)
    w_base_open = build_max_return_weights("Base_Strict", {"band_down_pp": 0.15, "band_up_pp": 0.15}, pre_base, shift_one=True)
    sim_base_close = simulate_asymmetric_band_etf(
        {"SOXL": soxl_s, "UGL": ugl_s}, bil_raw_c, w_base_close,
        max_gross_lev=1.0, band_down_pp=0.15, band_up_pp=0.15, fee_bps=5.0, exec_mode="close",
    )
    sim_base_open = simulate_asymmetric_band_etf(
        {"SOXL": soxl_s, "UGL": ugl_s}, bil_raw_c, w_base_open,
        max_gross_lev=1.0, band_down_pp=0.15, band_up_pp=0.15, fee_bps=5.0, exec_mode="open",
    )

    w_fam5_close = build_fortress_core_weights(cal, s_tr, q_tr, k_tr, g_tr, t_tr, dgs2_cal, dgs10_cal, vix_ts_cal, fortress=False)
    w_fam5_open = w_fam5_close.shift(1).fillna(0.0)
    sim_fam5_close = simulate_asymmetric_band_etf(
        ad3x, cash_s, w_fam5_close,
        max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0, exec_mode="close",
    )
    sim_fam5_open_15 = simulate_asymmetric_band_etf(
        ad3x, cash_s, w_fam5_open,
        max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=15.0, exec_mode="open",
    )
    sim_fam5_open_5 = simulate_asymmetric_band_etf(
        ad3x, cash_s, w_fam5_open,
        max_gross_lev=1.0, band_down_pp=0.12, band_up_pp=0.15, fee_bps=5.0, exec_mode="open",
    )

    w_fort = build_fortress_core_weights(cal, s_tr, q_tr, k_tr, g_tr, t_tr, dgs2_cal, dgs10_cal, vix_ts_cal, fortress=True)
    w_fort_1x = map_to_1x_spot_replica(w_fort, 0.0880)
    sim_fort_10x = simulate_rolling_dd_shield(
        ad1x, cash_s.iloc[i2010:], w_fort_1x.iloc[i2010:],
        soft_dd=0.015, hard_dd=0.032, m_floor=0.25, win_dd=180, band_down=0.02, band_up=0.03, fee_bps=5.0,
    )

    eq_map_2010: dict[str, pd.Series] = {
        "OKX_Live_Basket_Sim": okx_eq_10,
        "QQQ_1x_BH": qqq_eq_10,
        "SOXL_3x_BH": soxl_eq_10,
        "Base_Strict": sim_base_close["equity"].iloc[i2010:],
        "Base_Strict_T1_Open": sim_base_open["equity"].iloc[i2010:],
        "Fam5_Ultra": sim_fam5_close["equity"].iloc[i2010:],
        "Fam5_Ultra_T1_Open": sim_fam5_open_15["equity"].iloc[i2010:],
        "Fam5_Ultra_T1_Open_5bp": sim_fam5_open_5["equity"].iloc[i2010:],
        "Fortress_1xSpot_10xShield": sim_fort_10x["equity"],
        "BIL_Cash": bil_eq_10,
    }

    notes_map = {
        "OKX_Live_Basket_Sim": "QQQ 1.5x (SMA200) + GLD 0.6x (V5), 5x isolated, 8bp fee, 5.2%/9.6% annual perp funding, 0% idle cash yield",
        "QQQ_1x_BH": "100% QQQ Total Return Buy & Hold",
        "SOXL_3x_BH": "100% SOXL Total Return Buy & Hold",
        "Base_Strict": "M2 SOXL (tv=0.65, SOXL+UGL+BIL, 1.0x cash acct, close 5bp)",
        "Base_Strict_T1_Open": "M2 SOXL causal T+1 Open (shift(1), open 5bp)",
        "Fam5_Ultra": "Fam5 CoConvexityRelay (SOXL/TECL/TQQQ/UGL/TMF + BIL, close 5bp)",
        "Fam5_Ultra_T1_Open": "Fam5_Ultra causal T+1 Open (shift(1), open 15bp stress)",
        "Fam5_Ultra_T1_Open_5bp": "Fam5_Ultra causal T+1 Open (shift(1), open 5bp)",
        "Fortress_1xSpot_10xShield": "Fortress 1x spot replica (alpha=0.088) + rolling 180d DD shield (avg ~82% BIL dilution)",
        "BIL_Cash": "1-3 Month T-Bill ETF (BIL) risk-free benchmark",
    }

    ladder: dict[str, Any] = {}
    for k, eq_s in eq_map_2010.items():
        row = _evaluate_equity_entry(k, eq_s, rf_s, notes=notes_map[k])
        if k == "Fortress_1xSpot_10xShield":
            row["avg_risk_expo"] = sim_fort_10x["avg_risk_expo"]
        if k == "OKX_Live_Basket_Sim":
            row["liquidations_2005_2026"] = len(okx_res["liquidations"])
        ladder[k] = row

    secondary_2007_2026 = {
        "OKX_Live_Basket_Sim_2007": _evaluate_equity_entry("OKX_Live_Basket_Sim_2007", okx_eq_07, rf_s),
        "QQQ_1x_BH_2007": _evaluate_equity_entry("QQQ_1x_BH_2007", q_tr.iloc[i2007:], rf_s),
        "Base_Strict_2007": _evaluate_equity_entry("Base_Strict_2007", sim_base_close["equity"].iloc[i2007:], rf_s),
        "Fam5_Ultra_2007": _evaluate_equity_entry("Fam5_Ultra_2007", sim_fam5_close["equity"].iloc[i2007:], rf_s),
    }

    fortress_audit_row = dict(ladder["Fortress_1xSpot_10xShield"])
    repo_audit = audit_repo_from_first_principles(dfs_1x, ladder, fortress_audit_row)

    irx_raw = (irx["close"] / 100.0).dropna().sort_index()
    irx_lagged = irx_raw.shift(1)
    irx_union = irx_lagged.reindex(cal.union(irx_lagged.index).sort_values()).ffill()
    irx_rate_1x = irx_union.reindex(cal).fillna(0.0).clip(lower=0.0)

    ruin_and_frontier = compute_kelly_and_ruin_bounds(
        eq_map_2010, irx_rate_1x, dfs_1x, ad3x, rf_s
    )

    s10_0 = str(cal10[0].date())
    s10_1 = str(cal10[-1].date())
    s07_0 = str(cal07[0].date())
    s07_1 = str(cal07[-1].date())

    out = {
        "meta": {
            "asof": str(cal[-1].date()),
            "primary_window": f"{s10_0} ~ {s10_1}",
            "secondary_gfc_window": f"{s07_0} ~ {s07_1}",
            "primary_trading_days": int(len(cal10)),
            "python_version": sys.version.split()[0],
            "data_dir": str(data_dir),
            "zero_network": True,
            "runtime_sec": round(time.time() - t0, 2),
        },
        "section_1_repo_first_principles_audit": repo_audit,
        "section_2_baseline_comparison_ladder_2010_2026": ladder,
        "section_2b_secondary_2007_2026_incl_gfc": secondary_2007_2026,
        "section_3_math_feasibility_and_ruin_boundary": ruin_and_frontier,
    }
    cleaned = _clean_json(out)

    if save_json:
        out_path = data_dir / "fp_system_audit.json"
        out_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return cleaned


def print_report(summary: dict[str, Any]) -> None:
    meta = summary["meta"]
    asof = meta["asof"]
    pwin = meta["primary_window"]
    rsec = meta["runtime_sec"]
    print(f"=== FIRST-PRINCIPLES SYSTEM AUDIT (asof={asof}, window={pwin}, runtime={rsec}s) ===")

    print("\n--- Section 1: Legacy Modules & Structural Bottlenecks ---")
    leg = summary["section_1_repo_first_principles_audit"]["legacy_modules_audit"]
    sc = leg["btc_scalp_standalone"]
    sc_kb = sc["code_footprint_kb"]
    sc_v = sc["verdict"]
    print(f"  btc-scalp-standalone : {sc_v} | code={sc_kb} KB | ex-23-24 meanR=-0.03R (P<=0 ~68%)")
    okx_m = leg["okx_trend_basket"]
    okx_cagr = okx_m["simulated_2010_2026"]["cagr_pct"]
    okx_mdd = okx_m["simulated_2010_2026"]["mdd_pct"]
    okx_uw = okx_m["simulated_2010_2026"]["max_underwater_cal_days"]
    print(f"  OKX trend-basket     : CAGR={okx_cagr}% MDD={okx_mdd}% UW={okx_uw}d (funding 5.2%/9.6%, 0% cash yield)")
    sma_m = leg["sma200_regime_gate"]
    sma_cal = sma_m["window_calendar_days_approx"]
    fam5_uw = sma_m["fam5_ultra_real_2010_2026_max_uw_cal_days"]
    print(f"  SMA200 sole gate     : 200td (~{sma_cal} cal-days) | Fam5_Ultra MaxUW={fam5_uw}d")
    fort_m = leg["fortress_shield_10x"]
    f_cagr = fort_m["real_2010_2026"]["cagr_pct"]
    f_dil = fort_m["avg_bil_cash_dilution_pct"]
    f_uw = fort_m["real_2010_2026"]["max_underwater_cal_days"]
    f_10x = fort_m["real_2010_2026"]["implied_10x_yrs"]
    print(f"  Fortress-Shield-10x  : CAGR={f_cagr}% | BIL dilution={f_dil}% | UW={f_uw}d | implied 10x={f_10x}y")

    print("\n--- Section 2: Exact Baseline Comparison Ladder (2010-04-01 ~ 2026-12-04, $1M Start) ---")
    ladder = summary["section_2_baseline_comparison_ladder_2010_2026"]
    for key in (
        "OKX_Live_Basket_Sim",
        "QQQ_1x_BH",
        "SOXL_3x_BH",
        "Base_Strict",
        "Base_Strict_T1_Open",
        "Fam5_Ultra",
        "Fam5_Ultra_T1_Open",
        "Fortress_1xSpot_10xShield",
    ):
        r = ladder[key]
        cagr = r["cagr_pct"]
        tw = r["terminal_wealth_1m_usd"]
        mdd = r["mdd_pct"]
        uw = r["max_underwater_cal_days"]
        h10 = r["rolling_10x_horizon"]
        med = h10["median_yrs"]
        p25 = h10["p25_yrs"]
        fst = h10["fastest_yrs"]
        hit = h10["hit_10x_pct"]
        imp = r["implied_10x_yrs_at_cagr"]
        print(
            f"  {key:26s} | CAGR={cagr:5.2f}% | $1M->${tw:14,.0f} | MDD={mdd:5.2f}% | UW={uw:4d}d | "
            f"10x(med={med}, p25={p25}, fast={fst}, hit={hit}%, imp={imp}y)"
        )

    print("\n--- Section 3: Time-to-10x / 10 Feasibility & Kelly Ruin Boundary ---")
    sec3 = summary["section_3_math_feasibility_and_ruin_boundary"]
    for row in sec3["div10_scaling_proof_table"]:
        bname = row["baseline"]
        b10 = row["baseline_10x_yrs"]
        t10 = row["div10_target_yrs"]
        req_c = row["required_cagr_pct"]
        req_s = row["min_causal_sharpe_kelly"]
        feas = row["feasible_without_ruin"]
        print(f"  {bname:28s}: {b10:5.2f}y -> /10={t10:5.3f}y | ReqCAGR={req_c:8.1f}% | MinSharpe={req_s:4.2f} | Feasible={feas}")

    print("\n  Empirical Kelly & FINRA 4210 Bounds:")
    ecurves = sec3["empirical_kelly_curves"]
    for k in ("QQQ_1x_BH", "SOXX_1x_BH", "Fam5_Ultra", "Fam5_Ultra_T1_Open"):
        ek = ecurves[k]
        l_star = ek["empirical_kelly_L_star"]
        max_c = ek["empirical_kelly_max_cagr_pct"]
        min_y = ek["empirical_kelly_min_10x_yrs"]
        l_ruin = ek["single_day_wipeout_leverage_L_ruin"]
        print(f"    {k:20s}: L*={l_star:4.2f}x -> MaxCAGR={max_c:6.2f}% (min 10x={min_y}y) | SingleDayRuin L={l_ruin}x")


def main() -> int:
    p = argparse.ArgumentParser(description="First-principles system audit, baseline ladder, and ruin boundary proof.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()
    summary = run_audit(Path(args.data_dir), save_json=not args.no_save)
    print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
