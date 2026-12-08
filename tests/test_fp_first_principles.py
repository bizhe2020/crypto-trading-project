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

from research.basket_legs.fp_fast_recovery_engine import (  # noqa: E402
    _build_causal_features,
    _build_cash_series,
    _load_fred_raw,
    build_fast_recovery_weights,
    causal_splice_etf,
    simulate_fast_recovery,
)
from research.basket_legs.fp_hyper_compound_engine import (  # noqa: E402
    build_calm_bull_overlay,
    build_track_a_weights,
    load_raw_datasets,
    prepare_universe_from_raw,
    simulate_finra_portfolio,
)
from research.basket_legs.fp_system_audit import (  # noqa: E402
    _required_cagr_for_10x_years,
)
from research.basket_legs.fp_unified_first_principles import (  # noqa: E402
    BALANCED_PURE_ETF_PARAMS,
    FINRA_OVERLAY_PARAMS,
    FOUR_PILLAR_PRESETS,
    SUPERCYCLE_1X_PARAMS,
    _attach_ief_state,
    _load_fr_features,
    build_fp_4pillar_weights,
)
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR, load_tr_daily  # noqa: E402
from scripts.ops.us_etf_signal import (  # noqa: E402
    compute_broker_relay_signals,
    compute_first_principles_signals,
    compute_fortress_shield_signals,
)


def test_prefix_truncation_causality_all_engines() -> None:
    """Bit-for-bit prefix-truncation invariance (atol=1e-12) across all 3 causal engines."""
    cutoff = pd.Timestamp("2022-06-30")

    raw_full = load_raw_datasets(DEFAULT_DATA_DIR)
    st_full = prepare_universe_from_raw(
        raw_full["raw_us"], raw_full["btc_1d_raw"], raw_full["btc_4h_raw"],
        raw_full["dgs2_raw"], raw_full["dgs10_raw"], sqqq_real_raw=raw_full["sqqq_real_raw"],
    )
    _attach_ief_state(st_full, DEFAULT_DATA_DIR)
    feat_full = _load_fr_features(DEFAULT_DATA_DIR)

    raw_cut = load_raw_datasets(DEFAULT_DATA_DIR, cutoff=cutoff)
    st_cut = prepare_universe_from_raw(
        raw_cut["raw_us"], raw_cut["btc_1d_raw"], raw_cut["btc_4h_raw"],
        raw_cut["dgs2_raw"], raw_cut["dgs10_raw"], sqqq_real_raw=raw_cut["sqqq_real_raw"],
    )
    _attach_ief_state(st_cut, DEFAULT_DATA_DIR, cutoff=cutoff)
    feat_cut = _load_fr_features(DEFAULT_DATA_DIR, cutoff=cutoff)

    cal_c = st_cut["cal"]
    n_c = len(cal_c)
    assert st_full["cal"][:n_c].equals(cal_c)

    # 1. Pure ETF Fast-Recovery weights
    w_fr_full = build_fast_recovery_weights(BALANCED_PURE_ETF_PARAMS, feat_full, target_idx=st_full["cal"], shift_one=True)
    w_fr_cut = build_fast_recovery_weights(BALANCED_PURE_ETF_PARAMS, feat_cut, target_idx=cal_c, shift_one=True)
    assert np.allclose(w_fr_full.iloc[:n_c].to_numpy(), w_fr_cut.to_numpy(), atol=1e-12)

    # 2. Cross-Market Track A (Spot BTC + 3x Tech) weights
    w_ta_full = build_track_a_weights(st_full, SUPERCYCLE_1X_PARAMS, shift_one=True)
    w_ta_cut = build_track_a_weights(st_cut, SUPERCYCLE_1X_PARAMS, shift_one=True)
    assert np.allclose(w_ta_full.iloc[:n_c].to_numpy(), w_ta_cut.to_numpy(), atol=1e-12)

    # 3. 4-Pillar Orthogonal Synthesis weights & equity
    preset = FOUR_PILLAR_PRESETS["orthogonal_lowdd"]
    w4_full = build_fp_4pillar_weights(
        st_full, feat_full,
        eq_scale=float(preset["eq_scale"]),
        btc_cap=float(preset["btc_cap"]),
        btc_tv=float(preset["btc_tv"]),
        use_ief_zirp_detox=bool(preset["use_ief_zirp_detox"]),
        shift_one=True,
    )
    w4_cut = build_fp_4pillar_weights(
        st_cut, feat_cut,
        eq_scale=float(preset["eq_scale"]),
        btc_cap=float(preset["btc_cap"]),
        btc_tv=float(preset["btc_tv"]),
        use_ief_zirp_detox=bool(preset["use_ief_zirp_detox"]),
        shift_one=True,
    )
    assert np.allclose(w4_full.iloc[:n_c].to_numpy(), w4_cut.to_numpy(), atol=1e-12)


def test_zero_margin_budget_and_finra_4210_rules() -> None:
    """Verify 1.0x zero-margin invariants and FINRA-4210 maintenance + margin-call behavior."""
    raw = load_raw_datasets(DEFAULT_DATA_DIR)
    st = prepare_universe_from_raw(
        raw["raw_us"], raw["btc_1d_raw"], raw["btc_4h_raw"],
        raw["dgs2_raw"], raw["dgs10_raw"], sqqq_real_raw=raw["sqqq_real_raw"],
    )
    _attach_ief_state(st, DEFAULT_DATA_DIR)
    feat = _load_fr_features(DEFAULT_DATA_DIR)
    cal = st["cal"]
    cal_10 = cal[cal >= pd.Timestamp("2010-04-01")]

    # 1.0x invariants for 4-pillar synthesis & Track A
    w4 = build_fp_4pillar_weights(st, feat, eq_scale=0.75, btc_cap=0.32, btc_tv=0.55, use_ief_zirp_detox=True, shift_one=True)
    assert float(w4.min().min()) >= -1e-12
    assert float(w4.sum(axis=1).max()) <= 1.0 + 1e-9

    w_ta = build_track_a_weights(st, SUPERCYCLE_1X_PARAMS, shift_one=True)
    assert float(w_ta.min().min()) >= -1e-12
    assert float(w_ta.sum(axis=1).max()) <= 1.0 + 1e-9

    # Calm-bull Track B FINRA-4210 overlay: 0 margin calls and positive margin interest charged
    ov = build_calm_bull_overlay(st, w_ta, FINRA_OVERLAY_PARAMS, shift_one=True)
    cols_b = list(dict.fromkeys(list(w_ta.columns) + list(ov.columns)))
    sim_b = simulate_finra_portfolio(
        {c: st["asset_dfs"][c].reindex(cal_10) for c in cols_b},
        st["cash_df"].reindex(cal_10),
        w_ta.reindex(cal_10).fillna(0.0),
        irx_close=st["irx_close"].reindex(cal_10),
        margin_spread=0.0125,
        max_gross_lev=float(FINRA_OVERLAY_PARAMS["max_gross_lev"]),
        band_down_pp=0.08,
        band_up_pp=0.14,
        fee_bps=10.0,
        btc_fee_bps=10.0,
        exec_mode="open",
        overlay_df=ov.reindex(cal_10).fillna(0.0),
        overlay_dd_cap=float(FINRA_OVERLAY_PARAMS["overlay_dd_cap"]),
        mm_cap=FINRA_OVERLAY_PARAMS["mm_cap"],
    )
    assert sim_b["mc_finra_total"] == 0
    assert sim_b["cum_interest"] > 0.0
    assert sim_b["min_finra_excess_liq_pct"] > 0.0

    # Synthetic stress: 2.2x un-gated 3x ETF exposure must trigger FINRA Rule 4210 margin call on SOXL/TQQQ shocks
    w_reckless = pd.DataFrame({"SOXL": 1.1, "TQQQ": 1.1}, index=cal_10[:120])
    sim_bad = simulate_finra_portfolio(
        {"SOXL": st["asset_dfs"]["SOXL"].reindex(cal_10[:120]), "TQQQ": st["asset_dfs"]["TQQQ"].reindex(cal_10[:120])},
        st["cash_df"].reindex(cal_10[:120]),
        w_reckless,
        irx_close=st["irx_close"].reindex(cal_10[:120]),
        margin_spread=0.0125,
        max_gross_lev=2.5,
        exec_mode="open",
    )
    assert sim_bad["mc_finra_total"] > 0


def test_audit_math_and_verified_json_reports() -> None:
    """Check mathematical feasibility bounds and verified Phase-1/Phase-2 summary schemas."""
    cagr_req = _required_cagr_for_10x_years(0.509)
    assert cagr_req is not None and 9100.0 <= cagr_req <= 9200.0

    for fname in (
        "fp_system_audit.json",
        "fp_fast_recovery.json",
        "fp_hyper_compound.json",
        "fp_unified_summary.json",
    ):
        p = DEFAULT_DATA_DIR / fname
        assert p.exists(), f"Missing generated artifact {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    unified = json.loads((DEFAULT_DATA_DIR / "fp_unified_summary.json").read_text(encoding="utf-8"))
    for k in (
        "first_principles_theorems",
        "legacy_retirement_decisions",
        "orthogonal_4pillar_models",
        "strategy_comparison_matrix",
        "live_signals_asof",
    ):
        assert k in unified
    assert unified["orthogonal_4pillar_models"]["FP_Orthogonal_4Pillar_LowDD_1x"]["causality_prefix_truncation_check"]["all_passed"] is True
    assert unified["orthogonal_4pillar_models"]["FP_Orthogonal_4Pillar_UltraShortUW_1x"]["causality_prefix_truncation_check"]["all_passed"] is True


def test_us_etf_signal_cli_first_principles_and_backwards_compat() -> None:
    """Verify `--profile first_principles` JSON output and legacy profiles remain unbroken."""
    sig_o, _ = compute_first_principles_signals(DEFAULT_DATA_DIR, fp_mode="orthogonal_lowdd")
    assert 0.0 <= sig_o["risk_weight_sum"] <= 1.0 + 1e-9
    assert abs(sig_o["risk_weight_sum"] + sig_o["cash_bil_weight"] - 1.0) <= 1e-6

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/ops/us_etf_signal.py"),
            "--profile", "first_principles",
            "--fp-mode", "pure_etf",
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
    assert payload["fp_mode"] == "pure_etf"
    assert payload["capital_usd"] == 1000000.0
    assert abs(sum(payload["target_usd"].values()) - 1000000.0) < 1.0

    # Backwards-compatibility check on existing signal helpers
    fs_sig, _ = compute_fortress_shield_signals(DEFAULT_DATA_DIR, risk_tier="10x_cut", rolling_dd=0.0)
    assert "meta" in fs_sig
    br_sig, _ = compute_broker_relay_signals(DEFAULT_DATA_DIR, mode="ultra")
    assert "SOXL" in br_sig
