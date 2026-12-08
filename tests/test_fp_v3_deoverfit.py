from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.fp_v3_data_universe import (  # noqa: E402
    V3_DATA_DIR,
    load_v3_raw_files,
    prepare_v3_universe,
)
from research.basket_legs.fp_v3_pareto_10x_accelerator import (  # noqa: E402
    map_tier_a_cash,
    map_tier_b_futures,
    sanitize_v3_universe,
)
from research.basket_legs.fp_v3_unified_pareto import FP_V3_MODES  # noqa: E402
from research.basket_legs.fp_v3_zero_cliff_orthogonal_core import (  # noqa: E402
    build_v3_target_exposures,
    precompute_v3_core_signals,
)
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR  # noqa: E402
from scripts.ops.us_etf_signal import compute_first_principles_signals  # noqa: E402


def _load_json(name: str) -> dict:
    p = DEFAULT_DATA_DIR / name
    assert p.exists(), f"Missing expected FP-v3 output JSON: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_fp_v3_impossibility_and_parsimony() -> None:
    """Verify formal simultaneous 10x CAGR / div-10 MDD impossibility bounds and 96->5 DoF reduction."""
    bounds = _load_json("fp_v3_anti_overfit_bounds.json")
    unified = _load_json("fp_v3_unified_summary.json")

    by_name = {row["name"]: row for row in bounds["impossibility_proofs"]["canonical_4_baselines"]}
    row_4p = by_name["FP_Orthogonal_4Pillar_LowDD_1x"]
    assert row_4p["simultaneous_target"]["target_calmar"] >= 150.0
    assert row_4p["joint_infeasibility_verdict"]["binding_sharpe_min"] >= 19.0
    assert row_4p["joint_infeasibility_verdict"]["simultaneous_fixed_dial_feasible"] is False

    inv = bounds["parameter_complexity_inventory"]
    assert inv["v2_total_constants_and_thresholds"] >= 80
    assert inv["v3_universal_continuous_parameters"] == 5

    v2_retro = unified["v2_retrospective_out_of_era_1999_2026_audit"]["v2_Fam5_Ultra_3x_open10bp"]
    assert v2_retro["eras"]["full_1999_2026"]["mdd_pct"] >= 65.0


def test_fp_v3_prefix_truncation_causality() -> None:
    """Verify strict prefix-truncation invariance (atol=1e-12) in JSON reports and direct engine call."""
    core = _load_json("fp_v3_orthogonal_core.json")
    accel = _load_json("fp_v3_pareto_accelerator.json")
    assert core["causality_prefix_truncation_check"]["all_passed"] is True
    assert accel["causality_prefix_truncation_check"]["all_passed"] is True
    for row in accel["causality_prefix_truncation_check"]["cutoffs"]:
        assert row["passed"] is True
        assert row["cash_w_diff"] <= 1e-12
        assert row["fut_w_diff"] <= 1e-12

    cutoff = pd.Timestamp("2024-06-30")
    raw_full = load_v3_raw_files(v3_dir=V3_DATA_DIR, base_dir=DEFAULT_DATA_DIR)
    uni_full = sanitize_v3_universe(prepare_v3_universe(raw_full))
    sig_full = precompute_v3_core_signals(uni_full, extra_pillars=("BTC_1x",))
    exp_full = build_v3_target_exposures(sig_full, target_vol=0.38, rebalance_cadence="weekly", ief_cap=0.65, dbc_cap=0.40)
    wp_c_full, _ = map_tier_a_cash(exp_full["w_1x"], uni_full["asset_dfs"])
    wp_f_full, wf_f_full = map_tier_b_futures(exp_full["w_1x"], exp_full["port_cov_vol"], sig_full)

    raw_cut = load_v3_raw_files(v3_dir=V3_DATA_DIR, base_dir=DEFAULT_DATA_DIR, cutoff=cutoff)
    uni_cut = sanitize_v3_universe(prepare_v3_universe(raw_cut))
    sig_cut = precompute_v3_core_signals(uni_cut, extra_pillars=("BTC_1x",))
    exp_cut = build_v3_target_exposures(sig_cut, target_vol=0.38, rebalance_cadence="weekly", ief_cap=0.65, dbc_cap=0.40)
    wp_c_cut, _ = map_tier_a_cash(exp_cut["w_1x"], uni_cut["asset_dfs"])
    wp_f_cut, wf_f_cut = map_tier_b_futures(exp_cut["w_1x"], exp_cut["port_cov_vol"], sig_cut)

    cal_cut = uni_cut["cal"]
    assert uni_full["cal"][: len(cal_cut)].equals(cal_cut)
    assert np.allclose(wp_c_full.loc[cal_cut, wp_c_cut.columns].to_numpy(), wp_c_cut.to_numpy(), atol=1e-12)
    assert np.allclose(wp_f_full.loc[cal_cut, wp_f_cut.columns].to_numpy(), wp_f_cut.to_numpy(), atol=1e-12)
    assert np.allclose(wf_f_full.loc[cal_cut, wf_f_cut.columns].to_numpy(), wf_f_cut.to_numpy(), atol=1e-12)
    assert float(wp_c_cut.sum(axis=1).max()) <= 1.0 + 1e-9


def test_fp_v3_3gear_pareto_and_anti_overfit_gates() -> None:
    """Verify 28y multi-crisis MDD/CAGR gates, CSCV PBO, counterfactuals, S-curve BTC stress, and FINRA safety."""
    core = _load_json("fp_v3_orthogonal_core.json")
    accel = _load_json("fp_v3_pareto_accelerator.json")
    unified = _load_json("fp_v3_unified_summary.json")

    g1 = core["gears"]["v3_fortress_mdd_div10_open10bp"]
    assert g1["eras"]["full_1999_2026"]["mdd_pct"] <= 10.0
    assert g1["eras"]["modern_2010_2026"]["mdd_pct"] <= 10.0
    assert g1["eras"]["1999_2002_DotCom"]["cagr_pct"] > 0.0
    assert g1["eras"]["2007_2009_GFC"]["cagr_pct"] > 0.0
    assert g1["eras"]["2025_2026_BlindHoldout"]["cagr_pct"] > 0.0

    g2 = core["gears"]["v3_balanced_1x_open10bp"]
    assert g2["eras"]["full_1999_2026"]["mdd_pct"] <= 20.0
    assert g2["eras"]["2025_2026_BlindHoldout"]["cagr_pct"] > 0.0
    ex_tech_g2 = core["counterfactuals_leave_winners_out_open10bp"]["gear2"]["Ex_Tech_All"]["eras"]["full_1999_2026"]
    assert ex_tech_g2["cagr_pct"] > 6.5

    for champ_key in (
        "v3_pareto_accel_1x_open10bp",
        "v3_pareto_accel_1x_close5bp",
        "v3_futures_finra_open10bp",
        "v3_futures_finra_close5bp",
        "v3_etf_finra_open10bp",
        "v3_etf_finra_close5bp",
    ):
        c_obj = accel["champions"][champ_key]
        assert c_obj["mc_finra_total"] == 0
        assert c_obj["eras"]["2025_2026_BlindHoldout"]["cagr_pct"] > 0.0

    assert accel["ungated_margin_counterexample"]["mc_finra_total"] > 0

    for strat_key in ("v3_pareto_accel_1x", "v3_futures_finra"):
        ex_all = accel["counterfactuals_leave_winners_out_open10bp"][strat_key]["Ex_Tech_And_BTC"]["eras"]["full_1999_2026"]
        assert ex_all["cagr_pct"] > 0.0

    zero_drift = accel["scurve_btc_maturation_stress_open10bp"]["btc_0pct_zero_excess_drift"]
    for sk in ("v3_pareto_accel_1x_open10bp", "v3_futures_finra_open10bp"):
        assert zero_drift[sk]["mc_finra_total"] == 0
        assert zero_drift[sk]["eras"]["full_1999_2026"]["cagr_pct"] > 0.0
        assert zero_drift[sk]["eras"]["overlap_2015_2026"]["cagr_pct"] > 0.0

    g4_pbo = unified["anti_overfit_7gate_scorecard"]["gate4_cscv_pbo_and_plateau_stability"]
    assert g4_pbo["cscv_pbo_core_all54"]["pbo"] < 0.05
    assert g4_pbo["cscv_pbo_accel_cash_108"]["pbo"] < 0.05
    assert g4_pbo["cscv_pbo_accel_futures_108"]["pbo"] < 0.05

    for pkey, pobj in g4_pbo["fixed_dial_27_clone_plateaus"].items():
        assert pobj["oos_loss_prob"] == 0.0, pkey
        assert abs(pobj["is_oos_sharpe_degradation"]) < 0.06, pkey
        assert pobj["median_oos_rank_pct"] > 50.0, pkey


def test_fp_v3_live_signals_and_cli_all_modes() -> None:
    """Verify compute_first_principles_signals and CLI JSON/text outputs for all 4 v3 modes."""
    for mode in FP_V3_MODES:
        sig, _ = compute_first_principles_signals(DEFAULT_DATA_DIR, fp_mode=mode)
        assert sig["fp_mode"] == mode
        assert sig["regime"]["architecture_version"] == "FP-v3"
        assert sig["regime"]["parameter_count"] == 5
        assert sig["cash_bil_weight"] >= 0.0

        if mode == "v3_futures_finra":
            tot_parts = round(sig["physical_etf_weight_sum"] + sig["futures_notional_weight_sum"], 6)
            assert abs(tot_parts - sig["risk_weight_sum"]) <= 1e-5
            assert sig["regime"]["finra_est_maint_margin_pct"] < 90.0
        else:
            assert 0.0 <= sig["risk_weight_sum"] <= 1.0 + 1e-6
            assert abs(sum(sig["weights"].values()) + sig["cash_bil_weight"] - 1.0) <= 1e-5

    for mode in ("v3_fortress_mdd_div10", "v3_futures_finra"):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/ops/us_etf_signal.py"),
                "--profile", "first_principles",
                "--fp-mode", mode,
                "--no-refresh",
                "--capital", "1000000",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        assert payload["profile"] == "first_principles"
        assert payload["fp_mode"] == mode
        assert payload["capital_usd"] == 1000000.0
        assert payload["cash_weight"] >= 0.0

    proc_txt = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/ops/us_etf_signal.py"),
            "--profile", "first_principles",
            "--fp-mode", "v3_futures_finra",
            "--no-refresh",
            "--capital", "1000000",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "FP-v3" in proc_txt.stdout
    assert "BIL" in proc_txt.stdout
