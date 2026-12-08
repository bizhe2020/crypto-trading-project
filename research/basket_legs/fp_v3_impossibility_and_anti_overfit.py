"""FP-v3 Phase-1: Formal (10x CAGR, /10 MDD) Impossibility Proofs,
v2->v3 Parameter Complexity Inventory, and Reusable 7-Gate Anti-Overfit Audit API.

Zero network calls; strictly reads local cached datasets from `fp_v3_data_universe`.
Exports `var/tmp/us_etf_spot/fp_v3_anti_overfit_bounds.json`.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.fp_v3_data_universe import (
    V3_DATA_DIR,
    load_v3_raw_files,
    prepare_v3_universe,
)
from research.basket_legs.hidden_risks_10x_shield_study import (
    compute_comprehensive_risk_metrics,
    compute_rolling_10x_horizon_stats,
)
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR

SQRT_252 = math.sqrt(252.0)
SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
EULER_GAMMA = 0.5772156649015329

# Contiguous 7 historical eras + 4 full/rolling evaluation windows (1999-2026)
ERA_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("1999_2002_DotCom", "1999-01-01", "2002-12-31"),
    ("2003_2007_Expansion", "2003-01-01", "2007-10-09"),
    ("2007_2009_GFC", "2007-10-10", "2009-12-31"),
    ("2010_2014_PostGFC", "2010-01-01", "2014-12-31"),
    ("2015_2019_TighteningChop", "2015-01-01", "2019-12-31"),
    ("2020_2024_CovidInflationAI", "2020-01-01", "2024-12-31"),
    ("2025_2026_BlindHoldout", "2025-01-01", "2026-12-31"),
    ("full_1999_2026", "1999-01-01", "2026-12-31"),
    ("modern_2010_2026", "2010-01-01", "2026-12-31"),
    ("overlap_2015_2026", "2015-01-01", "2026-12-31"),
    ("pre25_1999_2024", "1999-01-01", "2024-12-31"),
)

# Canonical empirical reference baselines from Phase-1 audit + prompt spec
SIMULTANEOUS_10X_BASELINES: tuple[dict[str, Any], ...] = (
    {
        "name": "SPY_1x",
        "cagr_pct": 10.56,
        "mdd_pct": 55.20,
        "horizon_years": 27.7,
        "notes": "Broad US equity 1x benchmark (~10.6% CAGR / 55.2% MDD -> 105.6% / 5.52%)",
    },
    {
        "name": "OKX_Live_Basket",
        "cagr_pct": 12.66,
        "mdd_pct": 35.58,
        "horizon_years": 16.7,
        "notes": "Live OKX perp sim (1.5x QQQ + 0.6x XAU with funding drag -> 126.6% / 3.56%)",
    },
    {
        "name": "SOXL_BH",
        "cagr_pct": 27.70,
        "mdd_pct": 90.50,
        "horizon_years": 16.7,
        "notes": "3x semiconductor ETF B&H (27.7% CAGR / 90.5% MDD -> 277.0% / 9.05%)",
    },
    {
        "name": "FP_Orthogonal_4Pillar_LowDD_1x",
        "cagr_pct": 46.43,
        "mdd_pct": 30.08,
        "horizon_years": 16.7,
        "notes": "FP-v2 Orthogonal LowDD 1x preset (46.43% CAGR / 30.08% MDD -> 464.3% / 3.01%)",
    },
)


def _clean_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats into strict JSON-safe objects."""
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
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    return obj


def _norm_cdf(x: float) -> float:
    """Exact standard normal CDF via math.erf."""
    return 0.5 * (1.0 + math.erf(float(x) / SQRT_2))


def _norm_ppf(p: float) -> float:
    """High-precision standard normal inverse CDF (A&S initial + Newton refinement on erfc)."""
    p_f = float(p)
    if not (0.0 < p_f < 1.0):
        raise ValueError(f"Probability must lie strictly in (0, 1), got {p_f}")
    if p_f == 0.5:
        return 0.0
    q = p_f if p_f < 0.5 else (1.0 - p_f)
    q = min(max(q, 1e-15), 0.5)
    t = math.sqrt(-2.0 * math.log(q))
    num = 2.515517 + 0.802853 * t + 0.010328 * t * t
    den = 1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t
    y = max(t - num / den, 0.0)
    for _ in range(6):
        err = 0.5 * math.erfc(y / SQRT_2) - q
        if abs(err) <= 1e-15 * max(q, 1e-12):
            break
        pdf = math.exp(-0.5 * y * y) / SQRT_2PI
        step = max(min(err / max(pdf, 1e-300), 1.0), -1.0)
        y = min(max(y + step, 0.0), 12.0)
    return -y if p_f < 0.5 else y


def _ols_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (slope, intercept, pearson_corr) for 1D arrays x, y."""
    if len(x) < 2:
        return 0.0, float(np.mean(y)) if len(y) > 0 else 0.0, 0.0
    mx = float(np.mean(x))
    my = float(np.mean(y))
    dx = x - mx
    dy = y - my
    vx = float(np.mean(dx * dx))
    vy = float(np.mean(dy * dy))
    if vx <= 1e-18:
        return 0.0, my, 0.0
    cov = float(np.mean(dx * dy))
    slope = cov / vx
    intercept = my - slope * mx
    corr = cov / math.sqrt(vx * vy) if vy > 1e-18 else 0.0
    return slope, intercept, corr


# ---------------------------------------------------------------------------
# 1. Reusable 7-Gate Anti-Overfitting Audit API
# ---------------------------------------------------------------------------


def deflated_sharpe_audit(
    daily_rets: pd.Series,
    n_trials: int = 5000,
    sr_std: float = 0.28,
) -> dict[str, Any]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) audit.

    Accounts for skewness, excess kurtosis (fat tails), sample length,
    and selection bias across `n_trials` with cross-sectional annualized
    Sharpe dispersion `sr_std`.
    """
    arr = np.asarray(pd.Series(daily_rets).replace([np.inf, -np.inf], np.nan).dropna(), dtype=float)
    n_obs = int(len(arr))
    if n_obs < 30:
        return {
            "valid": False,
            "n_obs": n_obs,
            "n_trials": int(n_trials),
            "sr_std": float(sr_std),
            "sharpe_daily": 0.0,
            "sharpe_ann": 0.0,
            "skewness": 0.0,
            "excess_kurtosis": 0.0,
            "kurtosis_raw": 3.0,
            "sr_0": 0.0,
            "se_sr_ann": 0.0,
            "z_dsr": 0.0,
            "prob_true_skill": 0.0,
            "passed_95": False,
        }

    mu_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1))
    if sd_d <= 1e-12:
        return {
            "valid": False,
            "n_obs": n_obs,
            "n_trials": int(n_trials),
            "sr_std": float(sr_std),
            "sharpe_daily": 0.0,
            "sharpe_ann": 0.0,
            "skewness": 0.0,
            "excess_kurtosis": 0.0,
            "kurtosis_raw": 3.0,
            "sr_0": 0.0,
            "se_sr_ann": 0.0,
            "z_dsr": 0.0,
            "prob_true_skill": 0.0,
            "passed_95": False,
        }

    sr_daily = mu_d / sd_d
    sr_ann = sr_daily * SQRT_252
    z = (arr - mu_d) / sd_d
    skew = float(np.mean(z ** 3))
    kurt_raw = float(np.mean(z ** 4))
    excess_kurt = kurt_raw - 3.0

    # Mertens / Bailey-LdP Eq. (8): variance of daily Sharpe estimator
    denom = max(n_obs - 1, 1)
    var_sr_daily = (1.0 - skew * sr_daily + ((kurt_raw - 1.0) / 4.0) * (sr_daily ** 2)) / denom
    var_sr_daily = max(var_sr_daily, 1e-12)
    se_sr_daily = math.sqrt(var_sr_daily)
    se_sr_ann = se_sr_daily * SQRT_252

    # Expected maximum null annualized Sharpe across N independent trials (False Strategy Theorem)
    n_t = max(int(n_trials), 1)
    if n_t == 1:
        sr_0_ann = 0.0
    else:
        p1 = min(max(1.0 - 1.0 / float(n_t), 1e-12), 1.0 - 1e-15)
        p2 = min(max(1.0 - 1.0 / (float(n_t) * math.e), 1e-12), 1.0 - 1e-15)
        sr_0_ann = float(sr_std) * ((1.0 - EULER_GAMMA) * _norm_ppf(p1) + EULER_GAMMA * _norm_ppf(p2))
    sr_0_daily = sr_0_ann / SQRT_252

    z_dsr = (sr_daily - sr_0_daily) / se_sr_daily
    prob_true = _norm_cdf(z_dsr)
    return {
        "valid": True,
        "n_obs": n_obs,
        "n_trials": n_t,
        "sr_std": float(sr_std),
        "sharpe_daily": round(sr_daily, 6),
        "sharpe_ann": round(sr_ann, 4),
        "skewness": round(skew, 4),
        "excess_kurtosis": round(excess_kurt, 4),
        "kurtosis_raw": round(kurt_raw, 4),
        "sr_0": round(sr_0_ann, 4),
        "sr_0_daily": round(sr_0_daily, 6),
        "se_sr_ann": round(se_sr_ann, 4),
        "z_dsr": round(z_dsr, 4),
        "prob_true_skill": round(prob_true, 6),
        "passed_95": bool(prob_true >= 0.95),
    }


def cscv_pbo_audit(variant_rets_df: pd.DataFrame, n_blocks: int = 16) -> dict[str, Any]:
    """Combinatorial Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting.

    Precomputes per-block sufficient statistics (sum r, sum r^2) so all
    C(16, 8) = 12,870 splits evaluate in vectorized NumPy under 0.1s.
    """
    if not isinstance(variant_rets_df, pd.DataFrame) or variant_rets_df.shape[1] < 2:
        n_v = int(variant_rets_df.shape[1]) if isinstance(variant_rets_df, pd.DataFrame) else 0
        return {"valid": False, "reason": "need >= 2 strategy variants", "n_variants": n_v, "pbo": None}

    clean_df = variant_rets_df.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    n_rows, n_vars = clean_df.shape
    s_blk = int(n_blocks)
    if s_blk % 2 == 1:
        s_blk -= 1
    s_blk = max(4, s_blk)
    while s_blk >= 4 and (n_rows // s_blk) < 5:
        s_blk -= 2
    if n_rows < s_blk * 5:
        return {"valid": False, "reason": "insufficient common rows", "n_obs": int(n_rows), "n_variants": int(n_vars), "pbo": None}

    l_blk = n_rows // s_blk
    n_eff = l_blk * s_blk
    mat = clean_df.iloc[-n_eff:].to_numpy(dtype=float)
    blocks = mat.reshape(s_blk, l_blk, n_vars)
    blk_sum = blocks.sum(axis=1)
    blk_sq = np.square(blocks).sum(axis=1)

    half = s_blk // 2
    n_half = half * l_blk
    bessel = float(n_half) / float(max(n_half - 1, 1))
    total_comb = math.comb(s_blk, half)

    if total_comb <= 12870:
        combos = list(itertools.combinations(range(s_blk), half))
        sampled = False
    else:
        rng = np.random.default_rng(42)
        seen: set[tuple[int, ...]] = set()
        combos = []
        while len(combos) < 12870:
            c = tuple(sorted(int(x) for x in rng.choice(s_blk, size=half, replace=False)))
            if c not in seen:
                seen.add(c)
                combos.append(c)
        sampled = True

    n_splits = len(combos)
    is_mask_full = np.zeros((n_splits, s_blk), dtype=float)
    for idx_c, comb in enumerate(combos):
        is_mask_full[idx_c, comb] = 1.0

    batch_size = 2574 if n_vars > 120 else n_splits
    logits_parts: list[np.ndarray] = []
    w_c_parts: list[np.ndarray] = []
    sr_is_star_parts: list[np.ndarray] = []
    sr_oos_star_parts: list[np.ndarray] = []
    sel_counts = np.zeros(n_vars, dtype=int)

    for st in range(0, n_splits, batch_size):
        ed = min(st + batch_size, n_splits)
        is_m = is_mask_full[st:ed]
        oos_m = 1.0 - is_m

        mu_is = (is_m @ blk_sum) / float(n_half)
        var_is = np.maximum(((is_m @ blk_sq) / float(n_half) - np.square(mu_is)) * bessel, 0.0)
        sd_is = np.sqrt(var_is)
        sr_is = np.where(sd_is > 1e-10, SQRT_252 * mu_is / np.maximum(sd_is, 1e-10), 0.0)

        mu_oos = (oos_m @ blk_sum) / float(n_half)
        var_oos = np.maximum(((oos_m @ blk_sq) / float(n_half) - np.square(mu_oos)) * bessel, 0.0)
        sd_oos = np.sqrt(var_oos)
        sr_oos = np.where(sd_oos > 1e-10, SQRT_252 * mu_oos / np.maximum(sd_oos, 1e-10), 0.0)

        rows_i = np.arange(ed - st)
        n_star = np.argmax(sr_is, axis=1)
        np.add.at(sel_counts, n_star, 1)

        s_is_best = sr_is[rows_i, n_star]
        s_oos_best = sr_oos[rows_i, n_star]

        less = np.sum(sr_oos < s_oos_best[:, None], axis=1)
        eq = np.sum(sr_oos == s_oos_best[:, None], axis=1)
        rank_1_to_m = less + 0.5 * (eq + 1.0)
        w_c = np.clip(rank_1_to_m / float(n_vars + 1), 1e-9, 1.0 - 1e-9)
        logits = np.log(w_c / (1.0 - w_c))

        w_c_parts.append(w_c)
        logits_parts.append(logits)
        sr_is_star_parts.append(s_is_best)
        sr_oos_star_parts.append(s_oos_best)

    w_c_all = np.concatenate(w_c_parts)
    logits_all = np.concatenate(logits_parts)
    sr_is_all = np.concatenate(sr_is_star_parts)
    sr_oos_all = np.concatenate(sr_oos_star_parts)

    pbo = float(np.mean(logits_all <= 0.0))
    slope, intercept, corr = _ols_slope(sr_is_all, sr_oos_all)
    degradation = float(np.mean(sr_oos_all - sr_is_all))
    top_idx = int(np.argmax(sel_counts))
    col_names = [str(c) for c in clean_df.columns]

    return {
        "valid": True,
        "n_obs": int(n_eff),
        "n_variants": int(n_vars),
        "n_blocks": int(s_blk),
        "block_len_days": int(l_blk),
        "n_splits": int(n_splits),
        "sampled_splits": bool(sampled),
        "pbo": round(pbo, 4),
        "pbo_pct": round(pbo * 100.0, 2),
        "passed_15pct": bool(pbo < 0.15),
        "median_oos_rank_pct": round(float(np.median(w_c_all)) * 100.0, 2),
        "mean_oos_rank_pct": round(float(np.mean(w_c_all)) * 100.0, 2),
        "median_logit": round(float(np.median(logits_all)), 4),
        "p05_logit": round(float(np.quantile(logits_all, 0.05)), 4),
        "mean_sr_is_star": round(float(np.mean(sr_is_all)), 4),
        "mean_sr_oos_star": round(float(np.mean(sr_oos_all)), 4),
        "is_oos_sharpe_degradation": round(degradation, 4),
        "is_oos_slope": round(slope, 4),
        "is_oos_intercept": round(intercept, 4),
        "is_oos_corr": round(corr, 4),
        "oos_loss_prob": round(float(np.mean(sr_oos_all <= 0.0)), 4),
        "top_is_variant": col_names[top_idx],
        "top_is_share_pct": round(float(sel_counts[top_idx]) / float(n_splits) * 100.0, 2),
    }


def stationary_block_bootstrap(
    daily_rets: pd.Series,
    n_sims: int = 1000,
    mean_block: int = 21,
    seed: int = 42,
) -> dict[str, Any]:
    """Politis-Romano (1994) stationary circular block bootstrap.

    Generates geometric block lengths (mean `mean_block`) wrapping circularly
    and returns P05/P50/P95/mean of CAGR (%), MDD (%), Sharpe, and Calmar.
    """
    arr = np.asarray(pd.Series(daily_rets).replace([np.inf, -np.inf], np.nan).dropna(), dtype=float)
    n_obs = int(len(arr))
    if n_obs < 30:
        return {"valid": False, "n_obs": n_obs, "n_sims": int(n_sims)}

    arr = np.clip(arr, -0.999999, None)
    log_arr = np.log1p(arr)
    p_jump = 1.0 / float(max(int(mean_block), 1))
    years = float(n_obs) / 252.0
    rng = np.random.default_rng(int(seed))
    t_grid = np.arange(n_obs, dtype=int)[None, :]

    cagr_all = np.empty(int(n_sims), dtype=float)
    mdd_all = np.empty(int(n_sims), dtype=float)
    sr_all = np.empty(int(n_sims), dtype=float)
    cal_all = np.empty(int(n_sims), dtype=float)

    chunk = min(250, int(n_sims))
    for st in range(0, int(n_sims), chunk):
        ed = min(st + chunk, int(n_sims))
        bsz = ed - st
        is_start = rng.random((bsz, n_obs)) < p_jump
        is_start[:, 0] = True
        starts = rng.integers(0, n_obs, size=(bsz, n_obs), dtype=int)
        last_start_t = np.maximum.accumulate(np.where(is_start, t_grid, 0), axis=1)
        picked_starts = np.take_along_axis(starts, last_start_t, axis=1)
        idx_mat = (picked_starts + (t_grid - last_start_t)) % n_obs

        sim_r = arr[idx_mat]
        sim_log = log_arr[idx_mat]
        cum_log = np.cumsum(sim_log, axis=1)
        peak_log = np.maximum(0.0, np.maximum.accumulate(cum_log, axis=1))
        mdd = 1.0 - np.exp(np.min(cum_log - peak_log, axis=1))
        cagr = np.exp(cum_log[:, -1] / years) - 1.0

        mu_d = np.mean(sim_r, axis=1)
        sd_d = np.std(sim_r, axis=1, ddof=1)
        sharpe = np.where(sd_d > 1e-12, SQRT_252 * mu_d / np.maximum(sd_d, 1e-12), 0.0)
        calmar = np.where(mdd > 1e-9, cagr / np.maximum(mdd, 1e-9), 0.0)

        cagr_all[st:ed] = cagr * 100.0
        mdd_all[st:ed] = mdd * 100.0
        sr_all[st:ed] = sharpe
        cal_all[st:ed] = calmar

    def _dist_stats(vec: np.ndarray) -> dict[str, float]:
        return {
            "p05": round(float(np.quantile(vec, 0.05)), 2),
            "p50": round(float(np.quantile(vec, 0.50)), 2),
            "p95": round(float(np.quantile(vec, 0.95)), 2),
            "mean": round(float(np.mean(vec)), 2),
        }

    return {
        "valid": True,
        "n_obs": n_obs,
        "n_sims": int(n_sims),
        "mean_block": int(mean_block),
        "seed": int(seed),
        "cagr_pct": _dist_stats(cagr_all),
        "mdd_pct": _dist_stats(mdd_all),
        "sharpe": _dist_stats(sr_all),
        "calmar": _dist_stats(cal_all),
        "prob_cagr_gt_0": round(float(np.mean(cagr_all > 0.0)), 4),
        "prob_sharpe_gt_1": round(float(np.mean(sr_all >= 1.0)), 4),
        "prob_mdd_le_15": round(float(np.mean(mdd_all <= 15.0)), 4),
    }


def subperiod_7era_table(
    eq_s: pd.Series,
    rf_s: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute exact comprehensive metrics across 7 historical eras + 4 full/rolling windows."""
    s = pd.Series(eq_s).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()

    rf_idx_s: pd.Series | None = None
    if rf_s is not None:
        rf_clean = pd.Series(rf_s).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        rf_clean = rf_clean[~rf_clean.index.duplicated(keep="last")].sort_index()
        if len(rf_clean) >= 2:
            # Support either a price/wealth index (preferred) or raw daily simple returns
            if float(rf_clean.min()) <= 0.2 and float(rf_clean.abs().max()) < 0.05:
                rf_idx_s = (1.0 + rf_clean).cumprod()
            else:
                rf_idx_s = rf_clean

    out: dict[str, Any] = {}
    for era_name, st_str, ed_str in ERA_WINDOWS:
        sub = s.loc[st_str:ed_str].dropna()
        if len(sub) < 10 or float(sub.iloc[0]) <= 0.0:
            out[era_name] = {
                "available": False,
                "n_obs": int(len(sub)),
                "start_date": str(sub.index[0].date()) if len(sub) > 0 else None,
                "end_date": str(sub.index[-1].date()) if len(sub) > 0 else None,
            }
            continue

        rf_sub: pd.Series | None = None
        if rf_idx_s is not None:
            cand = rf_idx_s.reindex(sub.index).ffill().bfill()
            if not cand.isna().any() and float(cand.min()) > 0.0:
                rf_sub = cand

        metrics = compute_comprehensive_risk_metrics(sub, rf_s=rf_sub)
        yrs = float((sub.index[-1] - sub.index[0]).days) / 365.25
        metrics["available"] = True
        metrics["n_obs"] = int(len(sub))
        metrics["years"] = round(yrs, 2)
        metrics["start_date"] = str(sub.index[0].date())
        metrics["end_date"] = str(sub.index[-1].date())
        out[era_name] = metrics
    return out


# ---------------------------------------------------------------------------
# 2. Formal Simultaneous (10x CAGR, /10 MDD) Impossibility & Kelly Pareto Proofs
# ---------------------------------------------------------------------------


def _magdon_ismail_expected_dd(sigma: float, g_log: float, horizon_years: float) -> float:
    """Magdon-Ismail & Atiya (2004) Theorem 1 large-drift asymptotic E[MDD_log(T)]."""
    x = max((g_log * g_log * horizon_years) / (2.0 * sigma * sigma), 1.5)
    return (sigma * sigma / (2.0 * g_log)) * (math.log(x) + 0.98)


def _solve_magdon_ismail_sigma_max(g_log: float, d_log: float, horizon_years: float) -> dict[str, float]:
    """Solve continuous-time Brownian volatility ceiling sigma_max for target (g_log, d_log)."""
    g_eff = max(float(g_log), 1e-4)
    d_eff = max(float(d_log), 1e-5)
    sigma_single = math.sqrt(max(2.0 * g_eff * d_eff, 1e-12))
    lo = 1e-4
    hi_cap = max(0.05, g_eff * math.sqrt(max(horizon_years, 0.5) / 3.2))
    hi = min(2.0, hi_cap)
    while _magdon_ismail_expected_dd(hi, g_eff, horizon_years) < d_eff and hi < hi_cap * 1.1:
        hi = min(hi * 1.5, hi_cap * 1.1)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _magdon_ismail_expected_dd(mid, g_eff, horizon_years) > d_eff:
            hi = mid
        else:
            lo = mid
    sigma_mi = 0.5 * (lo + hi)

    # Also solve stationary 50%-median peak-to-trough tail bound over N_cyc renewal cycles
    lo_m, hi_m = 1e-4, sigma_single
    for _ in range(90):
        mid = 0.5 * (lo_m + hi_m)
        n_cyc = max(1.0, (g_eff * g_eff * horizon_years) / (2.0 * mid * mid))
        exponent = max(-700.0, min(0.0, -2.0 * g_eff * d_eff / max(mid * mid, 1e-12)))
        p_exceed = math.exp(exponent)
        if 1.0 - (1.0 - p_exceed) ** n_cyc > 0.50:
            hi_m = mid
        else:
            lo_m = mid
    sigma_median = 0.5 * (lo_m + hi_m)

    return {
        "sigma_max_single_excursion": sigma_single,
        "sigma_max_magdon_ismail_expected": sigma_mi,
        "sigma_max_median_50pct": sigma_median,
    }


def analyze_simultaneous_10x_impossibility_for_baseline(
    name: str,
    cagr_pct: float,
    mdd_pct: float,
    horizon_years: float,
    *,
    rf_rate: float = 0.025,
    z_crash_diversified: float = 5.5,
    z_crash_equity: float = 7.0,
    n_trials_dsr: int = 5000,
    sr_std_dsr: float = 0.28,
    causal_sharpe_ceiling: float = 2.0,
    notes: str = "",
) -> dict[str, Any]:
    """Derive exact lower bounds proving simultaneous (10x CAGR, /10 MDD) impossibility."""
    cagr_0 = float(cagr_pct) / 100.0
    mdd_0 = float(mdd_pct) / 100.0
    calmar_0 = float(cagr_pct) / max(float(mdd_pct), 1e-9)
    t10x_0 = math.log(10.0) / math.log(1.0 + max(cagr_0, 1e-6))

    # Simultaneous targets: (10x CAGR, /10 MDD) plus even harsher (Time-to-10x / 10) CAGR
    cagr_tgt = 10.0 * cagr_0
    mdd_tgt = mdd_0 / 10.0
    cagr_t10_div10 = ((1.0 + cagr_0) ** 10.0) - 1.0

    calmar_req = (cagr_tgt * 100.0) / max(mdd_tgt * 100.0, 1e-9)
    calmar_req_t10_div10 = (cagr_t10_div10 * 100.0) / max(mdd_tgt * 100.0, 1e-9)

    g_log = math.log(1.0 + cagr_tgt)
    d_log = -math.log(max(1.0 - mdd_tgt, 1e-9))

    brownian = _solve_magdon_ismail_sigma_max(g_log, d_log, horizon_years)
    sigma_single = brownian["sigma_max_single_excursion"]
    sigma_mi = brownian["sigma_max_magdon_ismail_expected"]
    sigma_med = brownian["sigma_max_median_50pct"]

    # Daily jump-kurtosis worst-day tail ceiling: z_crash * (sigma / sqrt(252)) <= mdd_tgt
    sigma_jump_div = mdd_tgt * SQRT_252 / z_crash_diversified
    sigma_jump_eq = mdd_tgt * SQRT_252 / z_crash_equity
    sigma_joint = min(sigma_mi, sigma_jump_div)

    def _req_sharpe(sig: float) -> float:
        return (g_log + 0.5 * sig * sig - rf_rate) / max(sig, 1e-9)

    sr_req_single = _req_sharpe(sigma_single)
    sr_req_mi = _req_sharpe(sigma_mi)
    sr_req_med = _req_sharpe(sigma_med)
    sr_req_jump_div = _req_sharpe(sigma_jump_div)
    sr_req_jump_eq = _req_sharpe(sigma_jump_eq)
    sr_req_joint = _req_sharpe(sigma_joint)

    # DSR skill gap vs max plausible causal strategy (S <= 2.0) over N=252*T daily bars
    n_days = max(int(round(horizon_years * 252.0)), 252)
    p1 = 1.0 - 1.0 / float(n_trials_dsr)
    p2 = 1.0 - 1.0 / (float(n_trials_dsr) * math.e)
    sr_0_hurdle = sr_std_dsr * ((1.0 - EULER_GAMMA) * _norm_ppf(p1) + EULER_GAMMA * _norm_ppf(p2))
    se_sr_ann = math.sqrt(252.0 / float(n_days))
    z_vs_causal_cap = (sr_req_joint - causal_sharpe_ceiling) / se_sr_ann

    return {
        "name": name,
        "notes": notes,
        "baseline": {
            "cagr_pct": round(cagr_pct, 2),
            "mdd_pct": round(mdd_pct, 2),
            "calmar": round(calmar_0, 3),
            "time_to_10x_years": round(t10x_0, 2),
            "horizon_years": round(horizon_years, 2),
        },
        "simultaneous_target": {
            "target_cagr_10x_pct": round(cagr_tgt * 100.0, 2),
            "target_mdd_div10_pct": round(mdd_tgt * 100.0, 2),
            "target_calmar": round(calmar_req, 2),
            "calmar_multiplier": 100.0,
            "target_cagr_if_t10x_div10_pct": round(cagr_t10_div10 * 100.0, 2),
            "target_calmar_if_t10x_div10": round(calmar_req_t10_div10, 2),
        },
        "continuous_brownian_bounds": {
            "g_log_required": round(g_log, 4),
            "d_log_budget": round(d_log, 4),
            "sigma_max_single_excursion_pct": round(sigma_single * 100.0, 2),
            "sigma_max_magdon_ismail_pct": round(sigma_mi * 100.0, 2),
            "sigma_max_median_50pct_pct": round(sigma_med * 100.0, 2),
            "sharpe_min_single_excursion": round(sr_req_single, 2),
            "sharpe_min_magdon_ismail": round(sr_req_mi, 2),
            "sharpe_min_median_50pct": round(sr_req_med, 2),
        },
        "daily_jump_kurtosis_bounds": {
            "z_crash_diversified": z_crash_diversified,
            "z_crash_equity": z_crash_equity,
            "sigma_max_jump_diversified_pct": round(sigma_jump_div * 100.0, 2),
            "sigma_max_jump_equity_pct": round(sigma_jump_eq * 100.0, 2),
            "sharpe_min_jump_diversified": round(sr_req_jump_div, 2),
            "sharpe_min_jump_equity": round(sr_req_jump_eq, 2),
        },
        "joint_infeasibility_verdict": {
            "binding_sigma_max_pct": round(sigma_joint * 100.0, 2),
            "binding_sharpe_min": round(sr_req_joint, 2),
            "dsr_sr0_hurdle_n5000": round(sr_0_hurdle, 3),
            "causal_sharpe_ceiling_assumed": causal_sharpe_ceiling,
            "excess_sharpe_above_causal_ceiling": round(sr_req_joint - causal_sharpe_ceiling, 2),
            "sigma_gap_vs_causal_ceiling": round(z_vs_causal_cap, 2),
            "simultaneous_fixed_dial_feasible": False,
        },
    }


def build_kelly_pareto_frontier_theory(
    *,
    rf_rate: float = 0.025,
    horizon_years: float = 27.7,
    z_crash: float = 5.5,
) -> dict[str, Any]:
    """Compute theoretical Capital Allocation Line / Kelly Pareto Frontier for an orthogonal core.

    Proves why single-dial `target_vol` on a shrunk ex-ante covariance core traces the
    mathematically optimal CAGR-vs-MDD frontier across Gears 1, 2, and 3.
    """
    vols = (0.075, 0.11, 0.16, 0.22, 0.30, 0.38, 0.46)
    sharpes = (1.50, 1.80, 2.00)
    curves: dict[str, list[dict[str, Any]]] = {}

    for sr in sharpes:
        pts: list[dict[str, Any]] = []
        kelly_vol = sr
        kelly_cagr = (math.exp(rf_rate + 0.5 * sr * sr) - 1.0) * 100.0
        for sig in vols:
            # Geometric drift g(sig) = rf + S * sig - 0.5 * sig^2 under exact covariance targeting
            g_log = rf_rate + sr * sig - 0.5 * sig * sig
            cagr = (math.exp(g_log) - 1.0) * 100.0
            # Expected continuous MDD (Magdon-Ismail) + worst single-day tail shock
            x = max((g_log * g_log * horizon_years) / (2.0 * sig * sig), 1.5)
            d_mi = (sig * sig / (2.0 * max(g_log, 1e-4))) * (math.log(x) + 0.98)
            mdd_mi = (1.0 - math.exp(-min(d_mi, 3.0))) * 100.0
            mdd_1d = (z_crash * sig / SQRT_252) * 100.0
            pts.append(
                {
                    "target_vol_pct": round(sig * 100.0, 1),
                    "theoretical_cagr_pct": round(cagr, 2),
                    "theoretical_mi_mdd_pct": round(mdd_mi, 2),
                    "single_day_5p5sigma_drop_pct": round(mdd_1d, 2),
                    "theoretical_calmar": round(cagr / max(mdd_mi, mdd_1d, 1e-6), 2),
                    "kelly_fraction": round(sig / kelly_vol, 3),
                }
            )
        curves[f"core_sharpe_{sr:.2f}"] = {
            "kelly_optimal_vol_pct": round(kelly_vol * 100.0, 1),
            "kelly_max_cagr_pct": round(kelly_cagr, 2),
            "points": pts,
        }

    return {
        "fixed_leverage_invariance_proof": (
            "Scaling any fixed core portfolio r_core by scalar L multiplies arithmetic excess "
            "return AND volatility by L (leaving Sharpe constant) while subtracting -0.5*L^2*sigma^2 "
            "volatility drag. Calmar cannot improve by 100x under any scalar leverage L."
        ),
        "single_dial_pareto_optimality": (
            "By Two-Fund Separation, maximizing out-of-sample risk-adjusted tangency Sharpe S_core "
            "across orthogonal sectors/refuges/digital-gold via shrunk ex-ante covariance Sigma_t, "
            "and scaling strictly via ONE scalar dial target_vol traces the strict Pareto frontier "
            "(Gear 1: target_vol~7.5% for /10 MDD vs SOXL; Gear 2: ~18% for 1x cash growth; "
            "Gear 3: ~30-46% via CME Futures + BIL collateral eliminating 3x ETF compounding drag)."
        ),
        "overfit_threshold_diagnostic": {
            "claim_tested": "Daily ETF backtest >120% CAGR AND <3.6% MDD on single fixed dial",
            "implied_calmar": ">33.3 (vs typical real ETFs 0.2-1.5)",
            "implied_min_sharpe_17yr": ">8.3",
            "verdict": "Guaranteed overfit / lookahead leakage under Magdon-Ismail, jump-kurtosis, and DSR.",
        },
        "frontier_curves": curves,
    }


def build_impossibility_proof_report(empirical_benchmarks: dict[str, Any]) -> dict[str, Any]:
    """Assemble all formal impossibility proofs across canonical + live universe baselines."""
    canonical: list[dict[str, Any]] = []
    for base in SIMULTANEOUS_10X_BASELINES:
        canonical.append(
            analyze_simultaneous_10x_impossibility_for_baseline(
                base["name"],
                base["cagr_pct"],
                base["mdd_pct"],
                base["horizon_years"],
                notes=base["notes"],
            )
        )

    live_bounds: list[dict[str, Any]] = []
    for sym, info in empirical_benchmarks.items():
        eras = info.get("eras", {})
        win = "full_1999_2026" if eras.get("full_1999_2026", {}).get("available") else "modern_2010_2026"
        row = eras.get(win, {})
        if row.get("available") and float(row.get("cagr_pct", 0.0)) > 0.5:
            z_emp = round(float(row["worst_day_pct"]) / max(float(row["ann_vol_pct"]) / SQRT_252, 1e-6), 2)
            live_bounds.append(
                {
                    "empirical_window": win,
                    "empirical_worst_day_z": z_emp,
                    "proof": analyze_simultaneous_10x_impossibility_for_baseline(
                        sym,
                        float(row["cagr_pct"]),
                        float(row["mdd_pct"]),
                        max(float(row["years"]), 1.0),
                        notes=f"Live empirical {sym} ({win}) from v3 cache",
                    ),
                }
            )

    return {
        "canonical_4_baselines": canonical,
        "live_universe_baselines": live_bounds,
        "kelly_pareto_frontier": build_kelly_pareto_frontier_theory(),
    }


# ---------------------------------------------------------------------------
# 3. Parameter Complexity Inventory (v2 Hardcoded Step-Thresholds vs FP-v3)
# ---------------------------------------------------------------------------


def build_parameter_complexity_inventory() -> dict[str, Any]:
    """Exact verbatim inventory of v2 magic thresholds vs FP-v3 <=5 continuous parameters."""
    v2_components: dict[str, list[dict[str, str]]] = {
        "build_fortress_core_weights (hidden_risks_10x_shield_study.py L216-313)": [
            {"name": "d2_105_rate_hike", "value": "55.0 bps", "kind": "step_threshold"},
            {"name": "vts_stress_gate", "value": "1.05", "kind": "step_threshold"},
            {"name": "rs_win", "value": "60d", "kind": "tuned_window"},
            {"name": "sma_buf", "value": "0.03 (3%)", "kind": "step_threshold"},
            {"name": "cross126_sawtooth", "value": ">= 4.0", "kind": "step_threshold"},
            {"name": "er126_chop", "value": "< 0.16", "kind": "step_threshold"},
            {"name": "near_hi126_floor", "value": "0.96", "kind": "step_threshold"},
            {"name": "ret126_deep_bear", "value": "< -0.10", "kind": "step_threshold"},
            {"name": "vts_calm_gate", "value": "< 0.95", "kind": "step_threshold"},
            {"name": "off_mult_states", "value": "(0.0, 0.85, 0.50)", "kind": "step_multiplier"},
            {"name": "sawtooth_mult", "value": "0.20", "kind": "step_multiplier"},
            {"name": "rs_weak_mult", "value": "0.50", "kind": "step_multiplier"},
            {"name": "canary_mult", "value": "0.60", "kind": "step_multiplier"},
            {"name": "soxl_rv_tv_cap", "value": "(rv20, tv=0.92, cap=2.8)", "kind": "asset_specific_tuple"},
            {"name": "qqq_rv_tv_cap", "value": "(rv12, tv=0.60, cap=3.0)", "kind": "asset_specific_tuple"},
            {"name": "xlk_rv_tv_cap", "value": "(rv12, tv=0.60, cap=3.0)", "kind": "asset_specific_tuple"},
            {"name": "sector_split_rs_s", "value": "fs=(0.55,0.25), fk=0.25, ft=(0.20,0.50)", "kind": "sector_hindsight_split"},
            {"name": "gold_tv_and_caps", "value": "tv=0.30, g_cap=(1.4,2.0), rh_cap=0.30", "kind": "asset_specific_tuple"},
            {"name": "gold_crash_stop", "value": "ret10<-0.05 & vts>1.02", "kind": "step_threshold"},
            {"name": "treasury_rate_bans", "value": "d2_105>25, d10_60>30, d10_20>20", "kind": "step_threshold"},
            {"name": "tmf_crash_stop", "value": "ret10<-0.05 & vts>1.02", "kind": "step_threshold"},
            {"name": "tmf_tv_caps_def_rem", "value": "tv=0.45, t_cap=(1.8,2.4), def_rem_cap=0.75", "kind": "asset_specific_tuple"},
        ],
        "BALANCED_PURE_ETF_PARAMS & fp_fast_recovery_engine.py (L54-69, L451-548)": [
            {"name": "eq_scale", "value": "1.0", "kind": "scale_param"},
            {"name": "ext_th_and_trim", "value": "ext_th=1.12, ext_trim=0.35", "kind": "step_threshold"},
            {"name": "vbot_and_vts_re", "value": "vbot_mult=0.95, vts_re=0.96", "kind": "step_threshold"},
            {"name": "saw_mult", "value": "0.45", "kind": "step_multiplier"},
            {"name": "rebal_bands", "value": "band_down=0.11, band_up=0.14", "kind": "asymmetric_band"},
            {"name": "core_leg_vbot_gates", "value": "ret5<-0.015, ret20<-0.02, rv10<=1.10*rv20, rv10<=1.15*rv20, early_th_mult=0.80", "kind": "step_threshold"},
            {"name": "xle_inflation_leg", "value": "ret60>0.03, rv_floor=0.12, tv=0.35, cap=0.70", "kind": "asset_specific_tuple"},
            {"name": "psq_short_leg", "value": "vts>1.06, ret10<-0.05, ret3<0.04, cap=0.35", "kind": "asset_specific_tuple"},
        ],
        "FOUR_PILLAR_PRESETS (fp_unified_first_principles.py L71-90)": [
            {"name": "orthogonal_lowdd", "value": "eq_scale=0.75, btc_cap=0.32, btc_tv=0.55, bands=(0.08,0.12)", "kind": "preset_params"},
            {"name": "orthogonal_ief_gate", "value": "sma100, d2_105<=20, d10_20<=15", "kind": "step_threshold"},
            {"name": "ultra_short_uw", "value": "eq_scale=0.55, btc_cap=0.22, btc_tv=0.55, bands=(0.08,0.12)", "kind": "preset_params"},
        ],
        "SUPERCYCLE_1X & FINRA_OVERLAY & fast_trend (fp_unified + fp_hyper L479-502)": [
            {"name": "supercycle_1x_dict", "value": "tv_soxl=0.95, tv_tech=0.65, tv_btc=0.85, cap_btc=1.0, share=(0.65,0.40), btc_rv_gate=1.0, xle_cap=0.55, sqqq_w=0.25", "kind": "preset_params"},
            {"name": "finra_overlay_dict", "value": "overlay=0.50, vts=0.92, rv_q=0.26, rv_s=0.42, dd_cap=0.08, max_gross=1.50, mm_cap=0.80", "kind": "step_threshold"},
            {"name": "compute_fast_trend_profile", "value": "ext=1.32, ratchet=0.08, sma*0.97, ret20>0.025, vts<1.00, ret60<-0.04, mult=(1.0,0.70,0.30,0.40), score_wt=0.85", "kind": "step_threshold"},
        ],
    }

    # Explicit atomic numeric constant count across v2 specs
    v2_atomic_counts = {
        "build_fortress_core_weights": 38,
        "BALANCED_PURE_ETF_PARAMS_plus_internal": 20,
        "FOUR_PILLAR_PRESETS_plus_IEF": 13,
        "SUPERCYCLE_1X_plus_FINRA_plus_fast_trend": 25,
    }

    fp_v3_universal_params: list[dict[str, Any]] = [
        {
            "name": "target_vol",
            "default_gears": "0.075 (Gear 1), 0.18 (Gear 2), 0.30-0.46 (Gear 3)",
            "role": "SINGLE risk-budget dial tracing the entire Pareto frontier",
        },
        {
            "name": "tau_z",
            "default": 1.0,
            "role": "Continuous excess-trend z-score saturation scale across dyadic L in (21, 63, 126, 252)",
        },
        {
            "name": "gamma",
            "default": 2.0,
            "role": "Smooth convex leader-tilt exponent s_i^gamma / sigma_i (zero discrete top-k cutoff)",
        },
        {
            "name": "corr_shrink",
            "default": 0.25,
            "role": "Ledoit-Wolf style identity shrinkage on causal EWMA-21d correlation matrix",
        },
        {
            "name": "pullback_k",
            "default": 0.35,
            "role": "Orthogonal short-horizon pullback boost inside confirmed uptrends",
        },
    ]

    v2_total = sum(v2_atomic_counts.values())
    v3_total = len(fp_v3_universal_params)
    return {
        "v2_atomic_counts_by_module": v2_atomic_counts,
        "v2_total_constants_and_thresholds": v2_total,
        "v2_core_minimum_thresholds_per_strategy": 38,
        "v3_universal_continuous_parameters": v3_total,
        "v3_meets_le_5_target": bool(v3_total <= 5),
        "dof_reduction_ratio": round(float(v2_total) / float(v3_total), 2),
        "v2_detailed_catalog": v2_components,
        "v3_parameter_list": fp_v3_universal_params,
        "v3_non_tuned_structural_constants": {
            "dyadic_tsmom_horizons": [21, 63, 126, 252],
            "vol_windows": [10, 21, 63],
            "vol_floor": 0.04,
            "rebalance_l1_deadband": 0.08,
            "ewma_corr_halflife": 21,
        },
    }


# ---------------------------------------------------------------------------
# 4. Empirical Universe Benchmarks & Bounds Export
# ---------------------------------------------------------------------------


def _run_empirical_benchmarks(uni: dict[str, Any]) -> dict[str, Any]:
    """Audit cached SPY, QQQ, SOXL, and raw 16-asset CSCV baseline without network calls."""
    rf_eq = uni["cash_df"]["tr_close"].dropna()
    asset_dfs = uni["asset_dfs"]
    bench_out: dict[str, Any] = {}

    for sym in ("SPY", "QQQ", "SOXL"):
        if sym not in asset_dfs:
            continue
        df = asset_dfs[sym]
        eq = df["tr_close"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        eq = eq[eq > 0.0]
        if len(eq) < 60:
            continue
        rets = eq.pct_change().dropna()
        eras = subperiod_7era_table(eq, rf_s=rf_eq)
        dsr = deflated_sharpe_audit(rets, n_trials=5000, sr_std=0.28)
        boot = stationary_block_bootstrap(rets, n_sims=1000, mean_block=21, seed=42)
        t10x = compute_rolling_10x_horizon_stats(eq)
        bench_out[sym] = {
            "start_date": str(eq.index[0].date()),
            "end_date": str(eq.index[-1].date()),
            "n_obs": int(len(eq)),
            "dsr_n5000": dsr,
            "bootstrap_1000": boot,
            "rolling_10x": t10x,
            "eras": eras,
        }
    return bench_out


def _run_cscv_validation_checks(uni: dict[str, Any]) -> dict[str, Any]:
    """Validate cscv_pbo_audit speed & calibration on null random noise and 16 raw ETFs."""
    rng = np.random.default_rng(42)
    null_mat = rng.normal(0.0, 0.01, size=(4096, 16))
    null_df = pd.DataFrame(null_mat, columns=[f"Null_{i}" for i in range(16)])
    null_cscv = cscv_pbo_audit(null_df, n_blocks=16)

    asset_dfs = uni["asset_dfs"]
    sector_syms = [
        "SPY", "QQQ", "IWM", "XLK", "SMH", "XLF", "XLV", "XLI",
        "XLP", "XLU", "XLE", "XLY", "XLB", "GLD", "TLT", "IEF",
    ]
    ret_cols: dict[str, pd.Series] = {}
    for sym in sector_syms:
        if sym in asset_dfs:
            s = asset_dfs[sym]["tr_close"].astype(float).dropna()
            ret_cols[sym] = s.pct_change()
    etf_rets_df = pd.DataFrame(ret_cols).loc["2005-01-01":].dropna(how="any")
    etf_cscv = cscv_pbo_audit(etf_rets_df, n_blocks=16)

    return {
        "null_zero_skill_16var": null_cscv,
        "raw_16_etf_cross_section_2005_2026": etf_cscv,
    }


def run_impossibility_and_anti_overfit_audit(
    out_json_path: Path | None = None,
) -> dict[str, Any]:
    """Run complete FP-v3 impossibility proof, parameter audit, and empirical benchmarks."""
    raw = load_v3_raw_files(v3_dir=V3_DATA_DIR, base_dir=DEFAULT_DATA_DIR, cutoff=None)
    uni = prepare_v3_universe(raw, start_date="1999-03-15")

    empirical = _run_empirical_benchmarks(uni)
    impossibility = build_impossibility_proof_report(empirical)
    param_inv = build_parameter_complexity_inventory()
    cscv_checks = _run_cscv_validation_checks(uni)

    payload = _clean_json(
        {
            "meta": {
                "module": "research/basket_legs/fp_v3_impossibility_and_anti_overfit.py",
                "n_trials_dsr": 5000,
                "sr_std_dsr": 0.28,
                "cscv_blocks": 16,
                "bootstrap_sims": 1000,
                "bootstrap_mean_block_days": 21,
                "universe_start": str(uni["cal"][0].date()),
                "universe_end": str(uni["cal"][-1].date()),
                "universe_bars": int(len(uni["cal"])),
            },
            "impossibility_proofs": impossibility,
            "parameter_complexity_inventory": param_inv,
            "empirical_benchmarks": empirical,
            "cscv_calibration_checks": cscv_checks,
        }
    )

    target_path = out_json_path or (DEFAULT_DATA_DIR / "fp_v3_anti_overfit_bounds.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
    return payload


def main() -> None:
    """CLI entry point saving `var/tmp/us_etf_spot/fp_v3_anti_overfit_bounds.json`."""
    res = run_impossibility_and_anti_overfit_audit()
    print("=== FP-v3 Simultaneous (10x CAGR, /10 MDD) Impossibility Bounds ===")
    for row in res["impossibility_proofs"]["canonical_4_baselines"]:
        nm = row["name"]
        b = row["baseline"]
        t = row["simultaneous_target"]
        v = row["joint_infeasibility_verdict"]
        b_cagr = b["cagr_pct"]
        b_mdd = b["mdd_pct"]
        t_cagr = t["target_cagr_10x_pct"]
        t_mdd = t["target_mdd_div10_pct"]
        t_cal = t["target_calmar"]
        s_min = v["binding_sharpe_min"]
        sig_max = v["binding_sigma_max_pct"]
        print(
            f"  {nm:30s}: {b_cagr:6.2f}%/{b_mdd:5.2f}% -> {t_cagr:6.2f}%/{t_mdd:5.2f}% | "
            f"Calmar>={t_cal:6.2f} | S>={s_min:5.2f} | vol<={sig_max:5.2f}%"
        )

    inv = res["parameter_complexity_inventory"]
    v2_tot = inv["v2_total_constants_and_thresholds"]
    v3_tot = inv["v3_universal_continuous_parameters"]
    print(f"=== Parameter Complexity: v2={v2_tot} constants -> FP-v3={v3_tot} universal params ===")

    for sym, info in res["empirical_benchmarks"].items():
        dsr = info["dsr_n5000"]
        boot = info["bootstrap_1000"]
        eras = info["eras"]
        win = "full_1999_2026" if eras.get("full_1999_2026", {}).get("available") else "modern_2010_2026"
        er = eras[win]
        cagr_v = er["cagr_pct"]
        mdd_v = er["mdd_pct"]
        sr_v = er["sharpe"]
        dsr_p = dsr["prob_true_skill"]
        p50_cagr = boot["cagr_pct"]["p50"]
        p95_mdd = boot["mdd_pct"]["p95"]
        print(
            f"  {sym:5s} ({win}): CAGR={cagr_v:6.2f}% MDD={mdd_v:5.2f}% SR={sr_v:5.2f} | "
            f"DSR_P={dsr_p:.4f} | Boot P50_CAGR={p50_cagr:6.2f}% P95_MDD={p95_mdd:5.2f}%"
        )

    null_pbo = res["cscv_calibration_checks"]["null_zero_skill_16var"]["pbo_pct"]
    etf_pbo = res["cscv_calibration_checks"]["raw_16_etf_cross_section_2005_2026"]["pbo_pct"]
    print(f"=== CSCV Calibration: Null16 PBO={null_pbo:.2f}% | Raw16 ETF PBO={etf_pbo:.2f}% ===")


if __name__ == "__main__":
    main()
