from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.capital_entry_allocator import (  # noqa: E402
    compute_self_positioning,
    evaluate_rolling_deployment,
    simulate_dynamic_sniper_allocation,
    simulate_state_aware_ratchet_path,
)


def test_self_positioning_prefix_invariance_and_stats() -> None:
    n = 320
    cut = 250
    dates = pd.bdate_range("2020-01-02", periods=n)
    rng = np.random.default_rng(11)
    rets = 0.0012 + 0.015 * rng.standard_normal(n)
    eq_base = pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates)

    eq_shock = eq_base.copy()
    eq_shock.iloc[cut:] *= 0.25

    res_pre = compute_self_positioning(eq_base.iloc[:cut])
    res_full = compute_self_positioning(eq_shock)

    for key in ("dd_pct", "dist_sma200_pct", "above_sma200"):
        pd.testing.assert_series_equal(
            res_pre["series"][key],
            res_full["series"][key].iloc[:cut],
            atol=1e-12,
        )

    # Purely rising equity must have 0 drawdown everywhere and 100% time above SMA200.
    eq_up = pd.Series(100.0 * np.cumprod(np.full(260, 1.002)), index=dates[:260])
    res_up = compute_self_positioning(eq_up)
    assert res_up["summary"]["current_dd_pct"] == 0.0
    assert res_up["summary"]["above_sma200_pct"] == 100.0
    assert res_up["summary"]["dd_within_pct"]["le_2"] == 100.0


def test_dynamic_sniper_causality_full_weight_parity_and_state_machine() -> None:
    n = 120
    cut = 75
    rng = np.random.default_rng(29)
    r_s = 0.0015 + 0.025 * rng.standard_normal(n)
    r_c = np.full(n, 0.00015)
    eq_s = np.cumprod(1.0 + r_s)
    dd_s = (1.0 - eq_s / np.maximum.accumulate(eq_s)) * 100.0

    # 1. Prefix-truncation invariance against future crash/spike at [cut:]
    r_s_shock = r_s.copy()
    r_s_shock[cut:] = -0.35
    eq_shock = np.cumprod(1.0 + r_s_shock)
    dd_shock = (1.0 - eq_shock / np.maximum.accumulate(eq_shock)) * 100.0

    out_pre = simulate_dynamic_sniper_allocation(r_s[:cut], r_c[:cut], dd_s[:cut])
    out_full = simulate_dynamic_sniper_allocation(r_s_shock, r_c, dd_shock)[:cut]
    np.testing.assert_allclose(out_pre, out_full, atol=1e-12)

    # 2. All-1.0 weights match exact pure strategy compounding
    out_100 = simulate_dynamic_sniper_allocation(
        r_s, r_c, dd_s, base_w=1.0, tier1_w=1.0, tier2_w=1.0, rebal_step=21
    )
    expected_100 = np.cumprod(np.concatenate(([1.0], 1.0 + r_s[1:])))
    np.testing.assert_allclose(out_100, expected_100, atol=1e-12)

    # 3. Step-by-step causal state transition check (tier1 -> tier2 -> hold -> ATH reset)
    r_toy = np.array([0.0, 0.10, -0.10, 0.20, -0.10, 0.30, 0.10, -0.20])
    rc_toy = np.zeros(len(r_toy))
    dd_toy = np.array([0.0, 0.0, 14.0, 25.0, 15.0, 0.0, 0.0, 12.0])

    # 3a. With daily tier==0 rebalance (rebal_step=1), weights reset to exact eff_w every day:
    # Effective weights for bars 1..7 governed strictly by dd_toy[0..6]:
    # b1: dd0=0 -> 0.70 | b2: dd1=0 -> 0.70 | b3: dd2=14 -> 0.85 | b4: dd3=25 -> 1.00 |
    # b5: dd4=15 -> 1.00 (no downgrade mid-DD) | b6: dd5=0 -> reset 0.70 | b7: dd6=0 -> 0.70
    got_daily = simulate_dynamic_sniper_allocation(
        r_toy, rc_toy, dd_toy, base_w=0.70, tier1_dd=12.0, tier1_w=0.85, tier2_dd=22.0, tier2_w=1.00, rebal_step=1
    )
    eff_w = np.array([0.70, 0.70, 0.85, 1.00, 1.00, 0.70, 0.70])
    expected_daily = np.cumprod(np.concatenate(([1.0], 1.0 + eff_w * r_toy[1:])))
    np.testing.assert_allclose(got_daily, expected_daily, atol=1e-12)

    # 3b. With rebal_step=999, weights drift naturally between tier transitions:
    got_drift = simulate_dynamic_sniper_allocation(
        r_toy, rc_toy, dd_toy, base_w=0.70, tier1_dd=12.0, tier1_w=0.85, tier2_dd=22.0, tier2_w=1.00, rebal_step=999
    )
    b1 = 0.70 * 1.10 + 0.30
    b2 = (0.70 * 1.10) * 0.90 + 0.30  # drifted equity weight on bar 2
    b3 = b2 * (1.0 + 0.85 * 0.20)  # dd2=14 rebalances to tier1=0.85
    b4 = b3 * (1.0 + 1.00 * (-0.10))  # dd3=25 escalates to tier2=1.00
    b5 = b4 * (1.0 + 1.00 * 0.30)  # dd4=15 holds tier2=1.00
    b6 = b5 * (1.0 + 0.70 * 0.10)  # dd5=0 resets to base_w=0.70
    b7 = b5 * ((0.70 * 1.10) * 0.80 + 0.30)  # drifted equity weight on bar 7
    np.testing.assert_allclose(got_drift, np.array([1.0, b1, b2, b3, b4, b5, b6, b7]), atol=1e-12)


def test_rolling_deployment_monotone_wait_never_triggers() -> None:
    n = 120
    horizon = 20
    eq_up = np.cumprod(np.full(n, 1.005))
    cash_up = np.cumprod(np.full(n, 1.0001))

    wait_res = evaluate_rolling_deployment(eq_up, cash_up, horizon=horizon, mode="wait_dd", dd_thresh=15.0)
    lump_res = evaluate_rolling_deployment(eq_up, cash_up, horizon=horizon, mode="lump")

    assert wait_res["trigger_pct"] == 0.0
    assert np.isclose(wait_res["median_total_ret_pct"], round((1.0001 ** horizon - 1.0) * 100.0, 1), atol=1e-6)
    assert lump_res["trigger_pct"] == 100.0
    assert np.isclose(lump_res["median_total_ret_pct"], round((1.005 ** horizon - 1.0) * 100.0, 1), atol=1e-6)


def test_state_aware_ratchet_prefix_invariance_safe_start_and_oneway_lock() -> None:
    n = 90
    s0 = 15
    cut = 60
    rng = np.random.default_rng(77)
    r_s = 0.0018 + 0.025 * rng.standard_normal(n)
    r_c = np.full(n, 0.00015)
    eq_s = np.cumprod(1.0 + r_s)
    dd_s = (1.0 - eq_s / np.maximum.accumulate(eq_s)) * 100.0
    eq_expo = np.where(np.arange(n) == 20, 0.0, 0.85)

    # 1. Prefix-truncation invariance against post-cut crash
    r_shock = r_s.copy()
    r_shock[cut:] = -0.45
    eq_shock = np.cumprod(1.0 + r_shock)
    dd_shock = (1.0 - eq_shock / np.maximum.accumulate(eq_shock)) * 100.0
    p_pre = simulate_state_aware_ratchet_path(r_s[:cut], r_c[:cut], dd_s[:cut], eq_expo[:cut], s0=s0)
    p_full = simulate_state_aware_ratchet_path(r_shock, r_c, dd_shock, eq_expo, s0=s0)[: cut - s0]
    np.testing.assert_allclose(p_pre, p_full, atol=1e-12)

    # 2. Node 0 Safe-Brake (eq_expo[s0] == 0.0) immediately deploys 100% parity
    eq_expo_brake = eq_expo.copy()
    eq_expo_brake[s0] = 0.0
    p_brake = simulate_state_aware_ratchet_path(r_s, r_c, dd_s, eq_expo_brake, s0=s0)
    expected_100 = np.cumprod(np.concatenate(([1.0], 1.0 + r_s[s0 + 1 :])))
    np.testing.assert_allclose(p_brake, expected_100, atol=1e-12)

    # 3. Hot-peak one-way ratchet state machine: 0.50 -> 0.75 (at dd>=10%) -> 1.00 locked (at dd>=18%, no reset on dd=0)
    r_toy = np.array([0.0, 0.10, -0.05, 0.10, 0.10, 0.20, 0.10, -0.10, 0.05])
    rc_toy = np.zeros(len(r_toy))
    dd_toy = np.array([0.0, 0.0, 12.0, 5.0, 19.0, 0.0, 0.0, 0.0, 0.0])
    ex_toy = np.ones(len(r_toy))
    got = simulate_state_aware_ratchet_path(
        r_toy, rc_toy, dd_toy, ex_toy, s0=0, base_hot=0.50, th1_dd=10.0, w1=0.75, th2_dd=18.0, cushion_mult=999.0, perm_reset=False
    )
    k1 = 0.50 * 1.10 + 0.50  # 1.05
    k2 = (0.50 * 1.10) * 0.95 + 0.50  # drifted equity
    k3 = k2 * (1.0 + 0.75 * 0.10)  # dd_toy[2]=12 -> w=0.75
    k4 = (0.75 * k2 * 1.10) * 1.10 + (0.25 * k2)  # drifted w=0.75 at dd_toy[3]=5
    k5_8 = k4 * np.cumprod(1.0 + r_toy[5:])  # dd_toy[4]=19 -> locked 100% even through dd_toy[5..8]=0!
    expected_toy = np.concatenate(([1.0, k1, k2, k3, k4], k5_8))
    np.testing.assert_allclose(got, expected_toy, atol=1e-12)

    # 4. Profit cushion >= 1.30 permanently locks 100% even with dd==0 everywhere
    r_bull = np.full(12, 0.15)
    r_bull[0] = 0.0
    rc_bull = np.zeros(12)
    dd_bull = np.zeros(12)
    ex_bull = np.ones(12)
    got_cush = simulate_state_aware_ratchet_path(
        r_bull, rc_bull, dd_bull, ex_bull, s0=0, base_hot=0.50, cushion_mult=1.30
    )
    # 0.50 grows at 15%: bar1 1.075, bar2 1.16125, bar3 1.2604375, bar4 1.374503125 >= 1.30 -> bar5+ 100%!
    v4 = 0.50 * (1.15 ** 4) + 0.50
    assert np.isclose(got_cush[4], v4, atol=1e-12)
    assert np.isclose(got_cush[5], v4 * 1.15, atol=1e-12)

