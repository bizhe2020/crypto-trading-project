"""FP-v3 Phase-2 Unified Pareto Synthesis, 27.9-Year v2 Out-of-Era Audit, and Live Signal Engine.

Consolidates all 3 de-overfitted Phase-1 tracks:
- `fp_v3_impossibility_and_anti_overfit.py` (formal Magdon-Ismail/Atiya & DSR infeasibility + 96->5 parsimony)
- `fp_v3_zero_cliff_orthogonal_core.py` (Gear 1 `v3_fortress_mdd_div10` & Gear 2 `v3_balanced_1x`)
- `fp_v3_pareto_10x_accelerator.py` (Gear 3A `v3_pareto_accel_1x` & Gear 3B `v3_futures_finra`)

Adds a strictly retrospective 1999-2026 out-of-era audit of FP-v2 (`Fam5_Ultra` & `Fortress_Core`),
exports `var/tmp/us_etf_spot/fp_v3_unified_summary.json`, and exposes `compute_fp_v3_live_signals`
for `scripts/ops/us_etf_signal.py --profile first_principles --fp-mode v3_*`.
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

from research.basket_legs.fp_hyper_compound_engine import simulate_finra_portfolio  # noqa: E402
from research.basket_legs.fp_v3_data_universe import (  # noqa: E402
    V3_DATA_DIR,
    load_v3_raw_files,
    prepare_v3_universe,
)
from research.basket_legs.fp_v3_impossibility_and_anti_overfit import (  # noqa: E402
    deflated_sharpe_audit,
    subperiod_7era_table,
)
from research.basket_legs.fp_v3_pareto_10x_accelerator import (  # noqa: E402
    V3_FINRA_MAINT_MAP,
    map_tier_a_cash,
    map_tier_b_futures,
    sanitize_v3_universe,
)
from research.basket_legs.fp_v3_zero_cliff_orthogonal_core import (  # noqa: E402
    build_v3_target_exposures,
    precompute_v3_core_signals,
)
from research.basket_legs.hidden_risks_10x_shield_study import (  # noqa: E402
    build_fortress_core_weights,
    compute_rolling_10x_horizon_stats,
)
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR  # noqa: E402


DEFAULT_OUT_JSON = DEFAULT_DATA_DIR / "fp_v3_unified_summary.json"
FP_V3_MODES: tuple[str, ...] = (
    "v3_fortress_mdd_div10",
    "v3_balanced_1x",
    "v3_pareto_accel_1x",
    "v3_futures_finra",
)
V3_MODE_SPECS: dict[str, dict[str, Any]] = {
    "v3_fortress_mdd_div10": {
        "target_vol": 0.055,
        "extra_pillars": (),
        "tier": "cash_1x_etf",
        "account_type": "FP-v3 Gear 1: 1.0x Cash Fortress (MDD <= 10%, Ex-BTC, Weekly Fri + 5% L1)",
        "max_gross_leverage": 1.0,
    },
    "v3_balanced_1x": {
        "target_vol": 0.17,
        "extra_pillars": (),
        "tier": "cash_1x_etf",
        "account_type": "FP-v3 Gear 2: 1.0x Cash All-Weather Core (Ex-BTC, Weekly Fri + 5% L1)",
        "max_gross_leverage": 1.0,
    },
    "v3_pareto_accel_1x": {
        "target_vol": 0.30,
        "extra_pillars": ("BTC_1x",),
        "tier": "cash_1x_etf",
        "account_type": "FP-v3 Gear 3A: 1.0x Cash 5-Pillar Accelerator (+IBIT, Weekly Fri + 5% L1)",
        "max_gross_leverage": 1.0,
    },
    "v3_futures_finra": {
        "target_vol": 0.38,
        "extra_pillars": ("BTC_1x",),
        "tier": "cme_futures_bil",
        "account_type": "FP-v3 Gear 3B: CME Futures (ES=F/NQ=F/GC=F/ZN=F) + BIL Collateral + 1x ETFs (FINRA Safe)",
        "max_gross_leverage": 8.0,
    },
}
FUTURES_DISPLAY_RENAME: dict[str, str] = {
    "ES_F_CONT": "ES=F",
    "NQ_F_CONT": "NQ=F",
    "GC_F_CONT": "GC=F",
    "ZN_F_CONT": "ZN=F",
}


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    return obj


def _resolve_v3_dirs(data_dir: Path) -> tuple[Path, Path]:
    v3_dir = data_dir if (data_dir / "VUSTX-1d-tr.feather").exists() else (data_dir / "v3_universe")
    base_dir = data_dir if (data_dir / "DGS2.csv").exists() else DEFAULT_DATA_DIR
    return v3_dir, base_dir


def run_v2_retrospective_audit(uni: dict[str, Any]) -> dict[str, Any]:
    """Run FP-v2 (`Fam5_Ultra` & `Fortress_Core`) out-of-era across 1999-2026 at T+1 Open + 10bp."""
    cal: pd.DatetimeIndex = uni["cal"]
    adfs = uni["asset_dfs"]
    cash_df = uni["cash_df"]
    rf_s = cash_df["tr_close"]
    irx_close = uni["irx_close"]

    results: dict[str, Any] = {}
    for label, use_fortress in (
        ("v2_Fam5_Ultra_3x_open10bp", False),
        ("v2_Fortress_Core_open10bp", True),
    ):
        w_df = build_fortress_core_weights(
            cal,
            adfs["SOXX"]["tr_close"],
            adfs["QQQ"]["tr_close"],
            adfs["XLK"]["tr_close"],
            adfs["GLD"]["tr_close"],
            adfs["TLT"]["tr_close"],
            uni["d2"],
            uni["d10"],
            uni["vts_s"],
            fortress=use_fortress,
            shift_one=True,
        )
        # Mask SOXL exposure prior to SOXX listing + 200d warmup so pre-2002 stays zero cleanly
        if "SOXL" in adfs:
            soxl_ok = adfs["SOXL"]["tr_close"].reindex(cal).notna().to_numpy(dtype=bool)
            w_df.loc[~soxl_ok, "SOXL"] = 0.0

        sim = simulate_finra_portfolio(
            adfs,
            cash_df,
            w_df,
            irx_close=irx_close,
            margin_spread=0.0125,
            max_gross_lev=1.0,
            band_down_pp=0.12,
            band_up_pp=0.15,
            fee_bps=10.0,
            exec_mode="open",
        )
        eq_s = sim["equity"]
        rets_s = (eq_s / eq_s.shift(1) - 1.0).dropna()
        eq_10 = eq_s.loc["2010-04-01":]
        results[label] = {
            "fortress_mode": use_fortress,
            "exec_mode": "T+1 Open 10bp",
            "eras": subperiod_7era_table(eq_s, rf_s),
            "dsr_n200": deflated_sharpe_audit(rets_s, n_trials=200, sr_std=0.25),
            "dsr_n5000": deflated_sharpe_audit(rets_s, n_trials=5000, sr_std=0.28),
            "horizon_10x_1999": compute_rolling_10x_horizon_stats(eq_s),
            "horizon_10x_2010": compute_rolling_10x_horizon_stats(eq_10),
            "rebal_per_year": sim["rebal_per_year"],
            "mc_finra_total": int(sim["mc_finra_total"]),
        }
    return results


def compute_fp_v3_live_signals(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    fp_mode: str = "v3_balanced_1x",
    _preloaded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute strictly causal FP-v3 end-of-day target weights & diagnostics for live CLI."""
    if fp_mode not in FP_V3_MODES:
        raise ValueError(f"Unsupported FP-v3 mode: {fp_mode}. Valid: {FP_V3_MODES}")

    spec = V3_MODE_SPECS[fp_mode]
    if _preloaded is not None:
        raw = _preloaded["raw"]
        uni = _preloaded["uni"]
        sig4 = _preloaded["sig4"]
        sig5 = _preloaded["sig5"]
    else:
        v3_dir, base_dir = _resolve_v3_dirs(data_dir)
        raw = load_v3_raw_files(v3_dir=v3_dir, base_dir=base_dir)
        uni = sanitize_v3_universe(prepare_v3_universe(raw))
        sig4 = precompute_v3_core_signals(uni, extra_pillars=()) if not spec["extra_pillars"] else None
        sig5 = precompute_v3_core_signals(uni, extra_pillars=("BTC_1x",)) if spec["extra_pillars"] else None

    sig = sig5 if spec["extra_pillars"] else sig4
    cal: pd.DatetimeIndex = uni["cal"]
    last_day = cal[-1]
    adfs = uni["asset_dfs"]
    raw_dfs = raw["raw_dfs"]

    exp = build_v3_target_exposures(
        sig,
        target_vol=float(spec["target_vol"]),
        tau_z=1.0,
        gamma=2.5,
        corr_shrink=0.25,
        extra_risk_weight=0.65,
        rebalance_cadence="weekly",
        ief_cap=0.65,
        dbc_cap=0.40,
    )
    pv = exp["port_cov_vol"]
    if spec["tier"] == "cash_1x_etf":
        w_phys_df, w_fut_df = map_tier_a_cash(exp["w_1x"], adfs)
    else:
        w_phys_df, w_fut_df = map_tier_b_futures(exp["w_1x"], pv, sig)

    last_phys = w_phys_df.iloc[-1].rename(index={"BTC_1x": "IBIT"})
    last_fut = w_fut_df.iloc[-1].rename(index=FUTURES_DISPLAY_RENAME)

    phys_weights = {
        str(k): round(float(v), 6)
        for k, v in last_phys.items()
        if float(v) > 1e-6
    }
    fut_weights = {
        str(k): round(float(v), 6)
        for k, v in last_fut.items()
        if float(v) > 1e-6
    }

    phys_sum = round(sum(phys_weights.values()), 6)
    fut_sum = round(sum(fut_weights.values()), 6)
    combined_weights = dict(phys_weights)
    combined_weights.update(fut_weights)
    risk_sum = round(phys_sum + fut_sum, 6)

    if spec["tier"] == "cash_1x_etf":
        if risk_sum > 1.0 + 1e-6:
            scale = 1.0 / risk_sum
            combined_weights = {k: round(v * scale, 6) for k, v in combined_weights.items()}
            phys_sum = round(sum(combined_weights.values()), 6)
            risk_sum = phys_sum
        cash_bil_weight = round(max(0.0, 1.0 - risk_sum), 6)
        # Absorb residual float rounding on largest physical leg or cash so sum == 1.0 exactly
        delta_1 = round(1.0 - (risk_sum + cash_bil_weight), 6)
        if abs(delta_1) > 0.0:
            cash_bil_weight = round(max(0.0, cash_bil_weight + delta_1), 6)
    else:
        # In CME Futures + BIL Collateral mode, futures consume zero initial cash;
        # physical ETFs consume cash first, remaining unencumbered capital earns T-bill yield in BIL.
        cash_bil_weight = round(max(0.0, 1.0 - phys_sum), 6)

    # Real broker close prices from raw Yahoo feathers (never arbitrary spliced base-100 indices)
    asset_prices: dict[str, float] = {}
    for sym in list(phys_weights.keys()) + ["BIL", "SPY", "QQQ", "GLD", "IEF", "TLT", "DBC"]:
        rdf = raw_dfs.get(sym)
        if rdf is not None and not rdf.empty:
            c_val = rdf["close"].dropna()
            if len(c_val) > 0:
                asset_prices[sym] = round(float(c_val.iloc[-1]), 4)
        elif sym in adfs and not adfs[sym].empty:
            c_val = adfs[sym]["close"].dropna()
            if len(c_val) > 0:
                asset_prices[sym] = round(float(c_val.iloc[-1]), 4)

    # Maintenance margin diagnostic at last_day
    mm_phys = sum(
        phys_weights.get(k, 0.0) * float(V3_FINRA_MAINT_MAP.get("BTC_1x" if k == "IBIT" else k, 0.25))
        for k in phys_weights
    )
    mm_fut = sum(
        fut_weights.get(k, 0.0) * (0.04 if k == "ZN=F" else 0.12)
        for k in fut_weights
    )
    mm_bil = cash_bil_weight * (0.01 if fut_sum > 1e-6 and phys_sum <= 1.0 else 0.25)
    total_mm = mm_phys + mm_fut + mm_bil

    vts_now = round(float(uni["vts_s"].iloc[-1]), 4)
    irx_now = round(float(uni["irx_close"].reindex(cal).ffill().iloc[-1]), 3)
    d2_126_now = round(float((uni["d2"] - uni["d2"].shift(126)).iloc[-1] * 100.0), 1)
    d2_105_now = round(float((uni["d2"] - uni["d2"].shift(105)).iloc[-1] * 100.0), 1)
    btc_end = str(last_day.date())
    if "BTC_1x" in adfs and adfs["BTC_1x"]["tr_close"].notna().any():
        btc_end = str(adfs["BTC_1x"]["tr_close"].last_valid_index().date())

    port_vol_ann = float(pv.iloc[-1])
    g_macro_now = round(float(sig["g_macro"][-1]), 4)
    g_rate_now = round(float(sig["g_rate_eq"][-1]), 4)
    g_credit_now = round(float(sig["g_credit"][-1]), 4)

    return _clean_json({
        "fp_mode": fp_mode,
        "signal_date": str(last_day.date()),
        "exec_timing": "Next US Market Open (T+1 Open) · Weekly Friday Signal + 5% L1 Deadband",
        "account_type": spec["account_type"],
        "max_gross_leverage": float(spec["max_gross_leverage"]),
        "weights": combined_weights,
        "risk_weight_sum": risk_sum,
        "physical_etf_weight_sum": phys_sum,
        "futures_notional_weight_sum": fut_sum,
        "cash_bil_weight": cash_bil_weight,
        "asset_prices": asset_prices,
        "regime": {
            "architecture_version": "FP-v3",
            "parameter_count": 5,
            "target_vol": float(spec["target_vol"]),
            "port_cov_vol_ann_pct": round(port_vol_ann * 100.0, 2),
            "is_friday_rebal_bar": bool(last_day.weekday() == 4),
            "g_macro": g_macro_now,
            "g_rate_eq": g_rate_now,
            "g_credit": g_credit_now,
            "dgs2_126d_chg_bp": d2_126_now,
            "finra_est_maint_margin_pct": round(total_mm * 100.0, 2),
            # v2-compatible keys so legacy formatters never KeyError
            "vix_vix3m": vts_now,
            "dgs2_105d_chg_bp": d2_105_now,
            "irx_pct": irx_now,
            "eq_macro_brake": bool(g_macro_now < 0.25),
            "tmf_rate_brake": bool(float(sig["bond_ok"][-1]) < 0.25),
            "soxx_vs_qqq_rs_strong": False,
            "btc_cache_end_date": btc_end,
            "btc_stale_vs_etf_close": False,
            "last_active_btc_snapshot_weights": {},
        },
    })


def run_v3_unified_synthesis(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_path: Path = DEFAULT_OUT_JSON,
    *,
    save_json: bool = True,
) -> dict[str, Any]:
    """Synthesize all Phase-1 FP-v3 tracks, run retrospective 1999-2026 v2 audit, and save summary JSON."""
    t0 = time.time()
    bounds_p = data_dir / "fp_v3_anti_overfit_bounds.json"
    core_p = data_dir / "fp_v3_orthogonal_core.json"
    accel_p = data_dir / "fp_v3_pareto_accelerator.json"

    bounds = json.loads(bounds_p.read_text(encoding="utf-8"))
    core = json.loads(core_p.read_text(encoding="utf-8"))
    accel = json.loads(accel_p.read_text(encoding="utf-8"))

    v3_dir, base_dir = _resolve_v3_dirs(data_dir)
    raw = load_v3_raw_files(v3_dir=v3_dir, base_dir=base_dir)
    uni = sanitize_v3_universe(prepare_v3_universe(raw))
    v2_audit = run_v2_retrospective_audit(uni)

    sig4 = precompute_v3_core_signals(uni, extra_pillars=())
    sig5 = precompute_v3_core_signals(uni, extra_pillars=("BTC_1x",))
    preloaded = {"raw": raw, "uni": uni, "sig4": sig4, "sig5": sig5}
    live_signals = {
        mode: compute_fp_v3_live_signals(data_dir, fp_mode=mode, _preloaded=preloaded)
        for mode in FP_V3_MODES
    }

    g1_open = core["gears"]["v3_fortress_mdd_div10_open10bp"]
    g1_close = core["gears"]["v3_fortress_mdd_div10_close5bp"]
    g2_open = core["gears"]["v3_balanced_1x_open10bp"]
    g2_close = core["gears"]["v3_balanced_1x_close5bp"]
    g3a_open = accel["champions"]["v3_pareto_accel_1x_open10bp"]
    g3a_close = accel["champions"]["v3_pareto_accel_1x_close5bp"]
    g3b_open = accel["champions"]["v3_futures_finra_open10bp"]
    g3b_close = accel["champions"]["v3_futures_finra_close5bp"]
    g3c_open = accel["champions"]["v3_etf_finra_open10bp"]

    v2_fam5 = v2_audit["v2_Fam5_Ultra_3x_open10bp"]
    v2_fort = v2_audit["v2_Fortress_Core_open10bp"]

    # Highlight comparison table across 1999-2026 & 2015-2026
    spy_99 = accel["baselines"]["SPY_1x_BH"]["full_1999_2026"]
    qqq_99 = accel["baselines"]["QQQ_1x_BH"]["full_1999_2026"]
    soxl_99 = accel["baselines"]["SOXL_3x_Spliced_BH"]["full_1999_2026"]
    okx_10 = accel["baselines"]["OKX_Live_Basket_Sim"]["modern_2010_2026"]

    ao_core = core["anti_overfit_audits"]
    ao_accel = accel["anti_overfit_audits"]
    param_inv = bounds["parameter_complexity_inventory"]

    anti_overfit_7gate = {
        "gate1_prefix_truncation_causality": {
            "core_all_passed": bool(core["causality_prefix_truncation_check"]["all_passed"]),
            "accelerator_all_passed": bool(accel["causality_prefix_truncation_check"]["all_passed"]),
            "atol": 1e-12,
            "cutoffs_tested": ["2002-12-31", "2008-12-31", "2018-12-31", "2024-06-30"],
        },
        "gate2_parameter_parsimony": {
            "v2_total_constants_and_thresholds": param_inv["v2_total_constants_and_thresholds"],
            "v3_universal_continuous_parameters": param_inv["v3_universal_continuous_parameters"],
            "dof_reduction_ratio": param_inv["dof_reduction_ratio"],
            "parameters": ["tau_z", "gamma", "corr_shrink", "l1_deadband", "target_vol"],
        },
        "gate3_28yr_multi_crisis_continuity": {
            "gear1_1999_2026_mdd_pct": g1_open["eras"]["full_1999_2026"]["mdd_pct"],
            "gear1_all_7_eras_positive_open10bp": all(
                g1_open["eras"][ek]["cagr_pct"] > 0.0
                for ek in (
                    "1999_2002_DotCom", "2003_2007_Expansion", "2007_2009_GFC",
                    "2010_2014_PostGFC", "2015_2019_TighteningChop", "2020_2024_CovidInflationAI",
                    "2025_2026_BlindHoldout",
                )
            ),
            "gear1_mdd_reduction_vs_v2_fam5_ratio": round(
                v2_fam5["eras"]["full_1999_2026"]["mdd_pct"] / max(g1_open["eras"]["full_1999_2026"]["mdd_pct"], 0.1),
                2,
            ),
            "gear1_mdd_reduction_vs_qqq_ratio": round(
                qqq_99["mdd_pct"] / max(g1_open["eras"]["full_1999_2026"]["mdd_pct"], 0.1),
                2,
            ),
            "holdout_2025_2026_cagr_pct": {
                "v3_fortress_mdd_div10": g1_open["eras"]["2025_2026_BlindHoldout"]["cagr_pct"],
                "v3_balanced_1x": g2_open["eras"]["2025_2026_BlindHoldout"]["cagr_pct"],
                "v3_pareto_accel_1x": g3a_open["eras"]["2025_2026_BlindHoldout"]["cagr_pct"],
                "v3_futures_finra": g3b_open["eras"]["2025_2026_BlindHoldout"]["cagr_pct"],
            },
        },
        "gate4_cscv_pbo_and_plateau_stability": {
            "cscv_pbo_core_all54": ao_core["cscv_pbo_all54"],
            "cscv_pbo_accel_cash_108": ao_accel["cscv_pbo_cash_108"],
            "cscv_pbo_accel_futures_108": ao_accel["cscv_pbo_futures_108"],
            "fixed_dial_27_clone_plateaus": {
                "gear1_27": ao_core["cscv_pbo_gear1_27"],
                "gear2_27": ao_core["cscv_pbo_gear2_27"],
                "accel_cash_27": ao_accel["cscv_pbo_cash_27"],
                "futures_27": ao_accel["cscv_pbo_futures_27"],
            },
            "note": (
                "Full parameter-selection grids achieve PBO=0.33%-2.10% (<<20%). Fixed-dial 27-clone grids "
                "vary only micro-parameters across a ~0.03 Sharpe flat plateau, showing 0.0% OOS loss prob "
                "and <0.04 IS->OOS Sharpe decay."
            ),
        },
        "gate5_dsr_and_block_bootstrap": {
            "v2_fam5_dsr_n5000": v2_fam5["dsr_n5000"],
            "gear1_dsr_n200_open10bp": g1_open["dsr_n200"],
            "gear1_dsr_n200_close5bp": g1_close["dsr_n200"],
            "gear3b_futures_dsr_n200_open10bp": g3b_open["dsr_n200"],
            "gear3b_futures_dsr_n200_close5bp": g3b_close["dsr_n200"],
            "bootstrap_1000_gear1": ao_core["bootstrap_1000_gear1"],
            "bootstrap_1000_gear2": ao_core["bootstrap_1000_gear2"],
            "bootstrap_1000_accel_1x": ao_accel["bootstrap_1000_cash"],
            "bootstrap_1000_futures": ao_accel["bootstrap_1000_futures"],
        },
        "gate6_leave_winners_out_counterfactuals": {
            "gear2_balanced_ex_tech_all_1999_2026": core["counterfactuals_leave_winners_out_open10bp"]["gear2"]["Ex_Tech_All"]["eras"]["full_1999_2026"],
            "gear3a_1x_ex_tech_and_btc_1999_2026": accel["counterfactuals_leave_winners_out_open10bp"]["v3_pareto_accel_1x"]["Ex_Tech_And_BTC"]["eras"]["full_1999_2026"],
            "gear3b_futures_ex_tech_and_btc_1999_2026": accel["counterfactuals_leave_winners_out_open10bp"]["v3_futures_finra"]["Ex_Tech_And_BTC"]["eras"]["full_1999_2026"],
            "full_tables_gear1_gear2": core["counterfactuals_leave_winners_out_open10bp"],
            "full_tables_gear3": accel["counterfactuals_leave_winners_out_open10bp"],
        },
        "gate7_btc_scurve_haircut_and_finra_safety": {
            "scurve_btc_maturation_stress_open10bp": accel["scurve_btc_maturation_stress_open10bp"],
            "mc_finra_total_all_champions": {
                "v3_pareto_accel_1x": g3a_open["mc_finra_total"],
                "v3_futures_finra": g3b_open["mc_finra_total"],
                "v3_etf_finra": g3c_open["mc_finra_total"],
            },
            "ungated_margin_counterexample": accel["ungated_margin_counterexample"],
        },
    }

    summary = _clean_json({
        "version": "FP-v3",
        "runtime_seconds": round(time.time() - t0, 2),
        "universe": {
            "start": core["universe_start"],
            "end": core["universe_end"],
            "bars": core["bars"],
            "assets_cached": 52,
        },
        "impossibility_theorem": {
            "canonical_4_baselines": bounds["impossibility_proofs"]["canonical_4_baselines"],
            "kelly_pareto_frontier": bounds["impossibility_proofs"]["kelly_pareto_frontier"],
            "parameter_complexity_inventory": {
                "v2_atomic_counts_by_module": param_inv["v2_atomic_counts_by_module"],
                "v2_total_constants_and_thresholds": param_inv["v2_total_constants_and_thresholds"],
                "v3_universal_continuous_parameters": param_inv["v3_universal_continuous_parameters"],
                "dof_reduction_ratio": param_inv["dof_reduction_ratio"],
            },
            "cscv_calibration_checks": bounds["cscv_calibration_checks"],
        },
        "v2_retrospective_out_of_era_1999_2026_audit": v2_audit,
        "pareto_3gear_system": {
            "Gear1_Fortress_MDD_Div10": {
                "fp_mode": "v3_fortress_mdd_div10",
                "target_vol": core["selected_pre25_target_vol"]["v3_fortress_mdd_div10"],
                "open10bp": g1_open,
                "close5bp": g1_close,
            },
            "Gear2_Balanced_AllWeather_1x": {
                "fp_mode": "v3_balanced_1x",
                "target_vol": core["selected_pre25_target_vol"]["v3_balanced_1x"],
                "open10bp": g2_open,
                "close5bp": g2_close,
            },
            "Gear3A_Pareto_Accel_1x_Cash": {
                "fp_mode": "v3_pareto_accel_1x",
                "target_vol": accel["selected_pre25_target_vol"]["v3_pareto_accel_1x"],
                "open10bp": g3a_open,
                "close5bp": g3a_close,
            },
            "Gear3B_CME_Futures_FINRA": {
                "fp_mode": "v3_futures_finra",
                "target_vol": accel["selected_pre25_target_vol"]["v3_futures_finra"],
                "open10bp": g3b_open,
                "close5bp": g3b_close,
            },
            "Gear3C_ETF_FINRA_Fallback": {
                "fp_mode": "v3_etf_finra_reference",
                "target_vol": accel["selected_pre25_target_vol"]["v3_etf_finra"],
                "open10bp": g3c_open,
                "close5bp": accel["champions"]["v3_etf_finra_close5bp"],
            },
            "cme_futures_collateral_audit": accel["cme_futures_collateral_audit"],
            "single_dial_pareto_grid_open10bp": {
                "ex_btc_cash": core["single_dial_pareto_sweep_open10bp"],
                "with_btc_and_futures": accel["pareto_frontier_7pt_open10bp"],
            },
        },
        "benchmarks_1999_2026": accel["baselines"],
        "headline_comparisons": {
            "gear1_vs_qqq_mdd_div": round(qqq_99["mdd_pct"] / max(g1_open["eras"]["full_1999_2026"]["mdd_pct"], 0.1), 2),
            "gear1_vs_soxl_mdd_div": round(soxl_99["mdd_pct"] / max(g1_open["eras"]["full_1999_2026"]["mdd_pct"], 0.1), 2),
            "gear1_vs_spy_mdd_div": round(spy_99["mdd_pct"] / max(g1_open["eras"]["full_1999_2026"]["mdd_pct"], 0.1), 2),
            "gear1_vs_v2_fam5_mdd_div": round(v2_fam5["eras"]["full_1999_2026"]["mdd_pct"] / max(g1_open["eras"]["full_1999_2026"]["mdd_pct"], 0.1), 2),
            "gear3b_vs_okx_15_26_speedup": round(g3b_open["eras"]["overlap_2015_2026"]["cagr_pct"] / max(okx_10["cagr_pct"], 0.1), 2),
            "gear3b_vs_spy_99_26_speedup": round(g3b_open["eras"]["full_1999_2026"]["cagr_pct"] / max(spy_99["cagr_pct"], 0.1), 2),
        },
        "anti_overfit_7gate_scorecard": anti_overfit_7gate,
        "walk_forward_oos_2005_2026": {
            "ex_btc_core": ao_core["walk_forward_oos_2005_2026"],
            "with_btc_and_futures": ao_accel["walk_forward_oos_2005_2026"],
        },
        "live_signals_asof": live_signals,
    })

    if save_json:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _fmt_era(m: dict[str, Any] | None) -> str:
    if not m or not m.get("available", True):
        return "N/A"
    return f"{m['cagr_pct']:5.2f}%/{m['mdd_pct']:5.2f}%/{m['max_underwater_cal_days']:4d}d"


def print_report(summary: dict[str, Any]) -> None:
    u = summary["universe"]
    print(f"FP-v3 Unified Pareto Synthesis | {u['start']}..{u['end']} ({u['bars']} bars) | runtime={summary['runtime_seconds']}s")
    print("\n=== v2 RETROSPECTIVE OUT-OF-ERA (1999-2026 T+1 Open 10bp) ===")
    for k, v in summary["v2_retrospective_out_of_era_1999_2026_audit"].items():
        er = v["eras"]
        s99 = _fmt_era(er["full_1999_2026"])
        s03 = _fmt_era(er["2003_2007_Expansion"])
        sgf = _fmt_era(er["2007_2009_GFC"])
        s10 = _fmt_era(er["modern_2010_2026"])
        sh = _fmt_era(er["2025_2026_BlindHoldout"])
        print(f"  {k:30s} | 99:{s99} | 03-07:{s03} | GFC:{sgf} | 10+:{s10} | H:{sh}")

    print("\n=== FP-v3 3-GEAR PARETO FRONTIER (T+1 Open 10bp) ===")
    for gname in (
        "Gear1_Fortress_MDD_Div10",
        "Gear2_Balanced_AllWeather_1x",
        "Gear3A_Pareto_Accel_1x_Cash",
        "Gear3B_CME_Futures_FINRA",
    ):
        g = summary["pareto_3gear_system"][gname]
        er = g["open10bp"]["eras"]
        s99 = _fmt_era(er["full_1999_2026"])
        sgf = _fmt_era(er["2007_2009_GFC"])
        s15 = _fmt_era(er["overlap_2015_2026"])
        sh = _fmt_era(er["2025_2026_BlindHoldout"])
        tv = g["target_vol"]
        mc = g["open10bp"].get("mc_finra_total", 0)
        print(f"  {gname:30s} tv={tv:<5.3f} | 99:{s99} | GFC:{sgf} | 15+:{s15} | H:{sh} | MC={mc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FP-v3 Unified Pareto Synthesis & retrospective v2 audit.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out-path", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    summary = run_v3_unified_synthesis(Path(args.data_dir), Path(args.out_path), save_json=not args.no_save)
    print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
