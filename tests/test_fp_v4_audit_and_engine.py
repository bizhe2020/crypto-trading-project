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

from research.basket_legs.fp_v4_critical_audit_and_engine import (  # noqa: E402
    CORE_3PILLARS,
    FULL_4PILLARS,
    FUTURES_SET,
    V4_PRESETS,
    compute_v4_dynamic_4pillar_signal,
    compute_v4_live_signal,
    compute_v4_pillar_weights,
    load_clean_v4_data,
    map_to_cash_1x_carriers,
    simulate_v4_track,
)


def test_v4_prefix_truncation_zero_lookahead() -> None:
    full_data = load_clean_v4_data(start="2014-01-01")
    w_full = compute_v4_pillar_weights(full_data, FULL_4PILLARS, 0.121)

    for cutoff in ("2018-12-24", "2020-03-23", "2022-10-14", "2024-08-05"):
        sub_data = load_clean_v4_data(start="2014-01-01", cutoff=cutoff)
        w_sub = compute_v4_pillar_weights(sub_data, FULL_4PILLARS, 0.121)
        diff = float((w_sub - w_full.loc[w_sub.index]).abs().max().max())
        assert diff <= 1e-13, f"Lookahead leak detected at {cutoff}: max diff = {diff}"


def test_v4_no_arbitrage_futures_parity_no_double_count() -> None:
    """Verify 1x futures + 1x BIL collateral never earns phantom roll profit above 1x spot total return."""
    data = load_clean_v4_data(start="2005-01-01")
    cal = data["cal"]
    for sym in ("SPY", "QQQ", "GLD", "IEF"):
        w1 = pd.DataFrame({sym: 1.0}, index=cal)
        fut_sim = simulate_v4_track(
            data, w1, track="futures_tbill", fut_cost_bps=0.0, etf_cost_bps=0.0, band=0.0, start="2008-01-02"
        )
        spot_c = data["C"][sym].loc["2008-01-02":]
        yrs = (spot_c.index[-1] - spot_c.index[0]).days / 365.25
        spot_cagr = (float(spot_c.iloc[-1] / spot_c.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0
        fut_bil_cagr = fut_sim["stats"]["cagr_pct"]
        # Futures + BIL pays ~35bp repo spread + 14bp BIL ER => must trail spot TR by ~0.3-0.7%/yr, never beat it!
        assert spot_cagr - 1.0 <= fut_bil_cagr <= spot_cagr + 0.05, (
            f"{sym} futures+BIL CAGR ({fut_bil_cagr}%) violated no-arbitrage parity vs spot ({spot_cagr}%)"
        )


def test_v4_legal_collateral_and_zero_intraday_margin_breaches() -> None:
    data = load_clean_v4_data()
    # 1. Strict 1.0x Cash ETF track
    w_cash_t = compute_v4_pillar_weights(data, FULL_4PILLARS, 0.16)
    car = map_to_cash_1x_carriers(data, w_cash_t)
    assert float(car.sum(axis=1).max()) <= 1.0 + 1e-9
    sim_c = simulate_v4_track(data, w_cash_t, track="cash_1x")
    assert sim_c["stats"]["max_gross_x"] <= 1.01
    assert sim_c["stats"]["margin_breaches"] == 0

    # 2. Segregated CME Futures + T-Bill track (even at OKX-matched 35.5% MDD risk dial)
    w_fut_t = compute_v4_pillar_weights(data, FULL_4PILLARS, 0.244)
    sim_f = simulate_v4_track(data, w_fut_t, track="futures_tbill")
    w_eff = sim_f["weights"]
    im_vec = np.array([
        0.04 if c == "IEF" else (0.07 if c == "TLT" else (0.10 if c == "GLD" else (0.12 if c in FUTURES_SET else 1.0)))
        for c in w_eff.columns
    ])
    max_cap_usage = float((w_eff.to_numpy(dtype=float) @ im_vec).max())
    assert max_cap_usage <= 0.9501, f"Collateral cap exceeded: {max_cap_usage}"
    assert sim_f["stats"]["margin_breaches"] == 0
    assert sim_f["stats"]["min_intraday_excess_liq_pct"] > 15.0


def test_v4_live_clis_json_roundtrip() -> None:
    for mode in ("v4_cash_accel", "v4_futures_balanced"):
        plan = compute_v4_live_signal(mode=mode, capital=1_000_000.0)
        assert plan["margin_loan_weight"] == 0.0
        assert abs(plan["physical_etf_weight_sum"] + plan["bil_collateral_weight"] - 1.0) <= 1e-3

    r1 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ops" / "v4_signal.py"), "--mode", "v4_futures_balanced", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    d1 = json.loads(r1.stdout)
    assert d1["mode"] == "v4_futures_balanced"
    assert d1["gross_exposure_x"] >= 0.0

    r2 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ops" / "us_etf_signal.py"),
            "--no-refresh",
            "--profile",
            "first_principles",
            "--fp-mode",
            "v4_cash_accel",
            "--capital",
            "1000000",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    d2 = json.loads(r2.stdout)
    assert d2["fp_mode"] == "v4_cash_accel"
    assert d2["risk_weight_sum"] <= 1.0 + 1e-5


def test_v4_dynamic_4pillar_signal_bounds_and_circuit_breaker() -> None:
    p_norm = compute_v4_dynamic_4pillar_signal(
        base_mode="v4_cash_growth", max_4pillar=0.65, account_1y_dd=0.0, capital=1_000_000.0
    )
    assert 0.0 <= p_norm["dynamic_4pillar_alpha"] <= 0.65
    assert abs(p_norm["dynamic_4pillar_alpha"] + p_norm["dynamic_fpv4_weight"] - 1.0) <= 1e-6
    assert abs(p_norm["physical_etf_weight_sum"] + p_norm["bil_collateral_weight"] - 1.0) <= 1e-3
    assert p_norm["margin_loan_weight"] == 0.0
    assert 0.0 <= p_norm["sleeve_4pillar_1y_dd_cushion"] <= 1.0

    # Hard circuit breaker: account 1-year drawdown >= 30% must shut dynamic 4Pillar sleeve to 0.0%
    p_cb = compute_v4_dynamic_4pillar_signal(
        base_mode="v4_cash_growth", max_4pillar=0.65, account_1y_dd=0.32, capital=1_000_000.0
    )
    assert p_cb["account_1y_dd_cushion"] == 0.0
    assert p_cb["dynamic_4pillar_alpha"] == 0.0

    r_cli = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ops" / "v4_signal.py"),
            "--mode",
            "v4_cash_growth",
            "--dyn-4pillar-max",
            "0.65",
            "--account-1y-dd",
            "0.0",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    d_cli = json.loads(r_cli.stdout)
    assert d_cli["mode"] == "v4_cash_growth+dyn_4pillar_65"
    assert 0.0 <= d_cli["dynamic_4pillar_alpha"] <= 0.65

    # Full-power <=45% MDD (<50% limit) profile check (26% -> 44% circuit breaker)
    p_full_cb = compute_v4_dynamic_4pillar_signal(
        base_mode="v4_cash_okx_match",
        max_4pillar=1.0,
        account_1y_dd=0.45,
        capital=1_000_000.0,
        sleeve_profile="full",
    )
    assert p_full_cb["cb_range"] == [0.26, 0.44]
    assert p_full_cb["account_1y_dd_cushion"] == 0.0
    assert p_full_cb["dynamic_4pillar_alpha"] == 0.0

    # Test one-click --preset plan_a with --peak-nav auto drawdown calculation (30% DD -> cushion=(0.44-0.30)/0.18=0.7778)
    r_pa = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ops" / "v4_signal.py"),
            "--preset",
            "plan_a",
            "--capital",
            "700000",
            "--peak-nav",
            "1000000",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    d_pa = json.loads(r_pa.stdout)
    assert d_pa["mode"] == "v4_cash_okx_match+dyn_4pillar_100_full"
    assert abs(d_pa["account_1y_dd_cushion"] - (0.14 / 0.18)) <= 1e-3



