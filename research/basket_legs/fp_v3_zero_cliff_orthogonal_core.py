"""FP-v3 Zero-Cliff, Scale-Invariant 27.9-Year (1999-2026) Multi-Sector Orthogonal Core Engine (v2)."""
from __future__ import annotations

import argparse
import itertools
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
from research.basket_legs.fp_v3_data_universe import load_v3_raw_files, prepare_v3_universe  # noqa: E402
from research.basket_legs.hidden_risks_10x_shield_study import (  # noqa: E402
    compute_comprehensive_risk_metrics,
    compute_rolling_10x_horizon_stats,
)
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR, run_okx_benchmark  # noqa: E402


EQUITY_MENU: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "RSP", "XLK", "SMH", "SOXX",
    "XLF", "XLV", "XLI", "XLP", "XLU", "XLE", "XLY", "XLB", "EFA", "EEM",
)
REFUGE_MENU: tuple[str, ...] = ("GLD", "IEF", "TLT", "DBC")
CORE_1X_ASSETS: tuple[str, ...] = tuple(dict.fromkeys(list(EQUITY_MENU) + list(REFUGE_MENU)))
HORIZONS: tuple[int, ...] = (21, 63, 126, 252)

CARRIER_2X_QQQ: tuple[str, str, float] = ("QQQ", "QLD", 2.0)
CARRIER_3X_SPECS: tuple[tuple[str, str, float], ...] = (
    ("SPY", "UPRO", 3.0),
    ("QQQ", "TQQQ", 3.0),
    ("QLD", "TQQQ", 1.5),
    ("XLK", "TECL", 3.0),
    ("SMH", "SOXL", 3.0),
    ("SOXX", "SOXL", 3.0),
    ("GLD", "UGL", 2.0),
    ("TLT", "TMF", 3.0),
)
DEFAULT_OUT_JSON = DEFAULT_DATA_DIR / "fp_v3_orthogonal_core.json"

ERA_BOUNDS: tuple[tuple[str, str, str], ...] = (
    ("1999_2002_DotCom", "1999-03-15", "2002-12-31"),
    ("2003_2007_Expansion", "2003-01-01", "2006-12-31"),
    ("2007_2009_GFC", "2007-01-01", "2009-12-31"),
    ("2010_2014_PostGFC", "2010-01-01", "2014-12-31"),
    ("2015_2019_TighteningChop", "2015-01-01", "2019-12-31"),
    ("2020_2024_CovidInflationAI", "2020-01-01", "2024-12-31"),
    ("2025_2026_BlindHoldout", "2025-01-01", "2026-12-04"),
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def _fallback_deflated_sharpe_audit(daily_rets: pd.Series, n_trials: int = 5000, sr_std: float = 0.28) -> dict[str, Any]:
    r = daily_rets.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 30:
        return {"n_obs": n, "ann_sharpe": 0.0, "sr_0": 0.0, "z_dsr": 0.0, "prob_true_skill": 0.0, "passed_95": False}
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return {"n_obs": n, "ann_sharpe": 0.0, "sr_0": 0.0, "z_dsr": 0.0, "prob_true_skill": 0.0, "passed_95": False}
    sr_d = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    emc = 0.5772156649
    nt = max(int(n_trials), 2)
    z1 = _norm_ppf(1.0 - 1.0 / nt)
    z2 = _norm_ppf(1.0 - 1.0 / (nt * math.e))
    sr0_ann = float(sr_std) * ((1.0 - emc) * z1 + emc * z2)
    sr0_d = sr0_ann / math.sqrt(252.0)
    denom_sq = max(1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2), 1e-9)
    z_dsr = (sr_d - sr0_d) * math.sqrt(max(n - 1, 1) / denom_sq)
    prob = _norm_cdf(z_dsr)
    return {
        "n_obs": n,
        "n_trials": nt,
        "sharpe_ann": round(sr_d * math.sqrt(252.0), 4),
        "sr_0": round(sr0_ann, 4),
        "z_dsr": round(z_dsr, 4),
        "prob_true_skill": round(prob, 6),
        "passed_95": bool(prob >= 0.95),
    }


def _fallback_cscv_pbo_audit(variant_rets_df: pd.DataFrame, n_blocks: int = 16) -> dict[str, Any]:
    mat = variant_rets_df.dropna().to_numpy(dtype=float)
    t_len, n_v = mat.shape
    nb = int(n_blocks)
    usable = (t_len // nb) * nb
    bsz = usable // nb
    blocks = mat[:usable].reshape(nb, bsz, n_v)
    b_sum = blocks.sum(axis=1)
    b_sq = (blocks * blocks).sum(axis=1)
    combos = list(itertools.combinations(range(nb), nb // 2))
    mask = np.zeros((len(combos), nb), dtype=float)
    for idx_c, c_tup in enumerate(combos):
        mask[idx_c, list(c_tup)] = 1.0
    is_n = (nb // 2) * bsz
    oos_n = (nb - nb // 2) * bsz
    is_mu = (mask @ b_sum) / is_n
    is_var = np.maximum((mask @ b_sq) / is_n - is_mu * is_mu, 1e-16)
    is_sr = is_mu / np.sqrt(is_var)
    omask = 1.0 - mask
    oos_mu = (omask @ b_sum) / oos_n
    oos_var = np.maximum((omask @ b_sq) / oos_n - oos_mu * oos_mu, 1e-16)
    oos_sr = oos_mu / np.sqrt(oos_var)
    best_idx = np.argmax(is_sr, axis=1)
    best_oos_sr = oos_sr[np.arange(len(combos)), best_idx]
    ranks = np.clip(np.sum(oos_sr <= best_oos_sr[:, None], axis=1) / float(n_v + 1), 1e-6, 1.0 - 1e-6)
    logits = np.log(ranks / (1.0 - ranks))
    pbo = float(np.mean(logits <= 0.0))
    return {"n_splits": len(combos), "n_variants": int(n_v), "pbo": round(pbo, 4), "pbo_pct": round(pbo * 100.0, 2), "passed_15pct": bool(pbo < 0.15)}


def _fallback_stationary_block_bootstrap(daily_rets: pd.Series, n_sims: int = 1000, mean_block: int = 21, seed: int = 42) -> dict[str, Any]:
    r = daily_rets.dropna().to_numpy(dtype=float)
    n = len(r)
    rng = np.random.default_rng(seed)
    p = 1.0 / max(float(mean_block), 1.0)
    cagrs, mdds, sharpes, calmars = np.empty(n_sims), np.empty(n_sims), np.empty(n_sims), np.empty(n_sims)
    yrs = n / 252.0
    for s in range(n_sims):
        idx = np.empty(n, dtype=int)
        pos = int(rng.integers(0, n))
        u = rng.random(n)
        jumps = rng.integers(0, n, size=n)
        for t in range(n):
            idx[t] = pos
            pos = int(jumps[t]) if u[t] < p else (pos + 1) % n
        sr_path = r[idx]
        eq = np.cumprod(1.0 + sr_path)
        cagr = (eq[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
        mdd = float(np.max(1.0 - eq / np.maximum.accumulate(eq))) * 100.0
        sd = float(np.std(sr_path, ddof=1))
        sh = (float(np.mean(sr_path)) / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        cagrs[s], mdds[s], sharpes[s], calmars[s] = cagr, mdd, sh, cagr / max(mdd, 1e-6)
    def _d(v: np.ndarray) -> dict[str, float]:
        return {"p05": round(float(np.quantile(v, 0.05)), 2), "p50": round(float(np.quantile(v, 0.50)), 2), "p95": round(float(np.quantile(v, 0.95)), 2), "mean": round(float(np.mean(v)), 2)}
    return {"n_sims": n_sims, "mean_block": mean_block, "cagr_pct": _d(cagrs), "mdd_pct": _d(mdds), "sharpe": _d(sharpes), "calmar": _d(calmars)}


def _fallback_subperiod_7era_table(eq_s: pd.Series, rf_s: pd.Series | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ename, st, en in ERA_BOUNDS:
        sub = eq_s.loc[st:en]
        if len(sub) >= 10:
            out[ename] = compute_comprehensive_risk_metrics(sub, rf_s)
            out[ename]["available"] = True
    for k, st, en in [("full_1999_2026", "1999-03-15", "2026-12-04"), ("pre25_1999_2024", "1999-03-15", "2024-12-31"), ("modern_2010_2026", "2010-04-01", "2026-12-04"), ("overlap_2015_2026", "2015-01-02", "2026-12-04")]:
        sub = eq_s.loc[st:en]
        if len(sub) >= 10:
            out[k] = compute_comprehensive_risk_metrics(sub, rf_s)
            out[k]["available"] = True
    return out


try:
    from research.basket_legs.fp_v3_impossibility_and_anti_overfit import (  # type: ignore  # noqa: E402
        cscv_pbo_audit,
        deflated_sharpe_audit,
        stationary_block_bootstrap,
        subperiod_7era_table,
    )
except ImportError:
    deflated_sharpe_audit = _fallback_deflated_sharpe_audit
    cscv_pbo_audit = _fallback_cscv_pbo_audit
    stationary_block_bootstrap = _fallback_stationary_block_bootstrap
    subperiod_7era_table = _fallback_subperiod_7era_table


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
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def precompute_v3_core_signals(
    uni: dict[str, Any],
    *,
    extra_pillars: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Precompute canonical {21,63,126,252} dual-momentum signals, smooth macro gates & causal EWMA covariance."""
    cal: pd.DatetimeIndex = uni["cal"]
    asset_dfs: dict[str, pd.DataFrame] = uni["asset_dfs"]
    t_len = len(cal)
    all_syms = tuple(dict.fromkeys(list(CORE_1X_ASSETS) + list(extra_pillars)))
    m_len = len(all_syms)

    rf_c = asset_dfs["SHY"]["tr_close"].reindex(cal).ffill()
    rf_rets: dict[int, np.ndarray] = {hz: (rf_c / rf_c.shift(hz) - 1.0).to_numpy(dtype=float) for hz in HORIZONS}

    eligible = np.zeros((t_len, m_len), dtype=bool)
    sigma_mat = np.full((t_len, m_len), 0.25, dtype=float)
    rz_mat = np.zeros((t_len, m_len), dtype=float)
    ts_mat = np.zeros((t_len, m_len), dtype=float)
    r_cov_mat = np.full((t_len, m_len), np.nan, dtype=float)

    floor_vec = np.full(t_len, 0.045, dtype=float)
    for j, sym in enumerate(all_syms):
        df = asset_dfs.get(sym)
        if df is None or df.empty or not df["tr_close"].notna().any():
            continue
        c = df["tr_close"].reindex(cal)
        r_raw = c / c.shift(1) - 1.0
        moved = (c.notna() & (r_raw.abs().fillna(0.0) > 1e-12)).cummax()
        active = moved.to_numpy(dtype=bool)
        v_cnt = np.cumsum(active)
        r_act = r_raw.where(moved)

        rv21 = (r_act.rolling(21).std(ddof=1) * math.sqrt(252.0)).fillna(0.045).to_numpy(dtype=float)
        rv63 = (r_act.rolling(63).std(ddof=1) * math.sqrt(252.0)).fillna(0.045).to_numpy(dtype=float)
        rv126 = (r_act.rolling(126).std(ddof=1) * math.sqrt(252.0)).fillna(0.045).to_numpy(dtype=float)
        sig = np.maximum.reduce([rv21, rv63, rv126, floor_vec])
        sig = np.where(np.isfinite(sig) & (sig >= 0.045), sig, 0.25)
        sigma_mat[:, j] = sig
        r_cov_mat[:, j] = r_act.to_numpy(dtype=float)

        el = active & (v_cnt >= 253)
        rz_acc = np.zeros(t_len, dtype=float)
        ts_acc = np.zeros(t_len, dtype=float)
        c_arr = c.to_numpy(dtype=float)
        for hz in HORIZONS:
            ret_h = (c / c.shift(hz) - 1.0).to_numpy(dtype=float)
            z_h = (ret_h - rf_rets[hz]) / (sig * math.sqrt(hz / 252.0))
            sma_h = c.rolling(hz).mean().to_numpy(dtype=float)
            ok_h = el & np.isfinite(z_h) & np.isfinite(sma_h)
            el = el & ok_h
            rz_acc += np.where(ok_h, z_h, 0.0)
            ab_h = np.where(ok_h, c_arr > sma_h, False).astype(float)
            ts_acc += ab_h
        rz_mat[:, j] = np.where(el, rz_acc / float(len(HORIZONS)), 0.0)
        ts_mat[:, j] = np.where(el, ts_acc / float(len(HORIZONS)), 0.0)
        eligible[:, j] = el

    # Zero-warning macro attenuator: g_macro = g_rate_eq * g_credit * g_vts
    d2 = uni["d2"].reindex(cal)
    d10 = uni["d10"].reindex(cal)
    d2_chg = np.maximum((d2 - d2.shift(63)).fillna(0.0).to_numpy(dtype=float), (d2 - d2.shift(126)).fillna(0.0).to_numpy(dtype=float))
    d10_chg = np.maximum((d10 - d10.shift(63)).fillna(0.0).to_numpy(dtype=float), (d10 - d10.shift(126)).fillna(0.0).to_numpy(dtype=float))

    g_rate_eq = np.clip((1.05 - np.maximum(d2_chg, 0.70 * d10_chg)) / 0.50, 0.0, 1.0)
    g_rate_bd = np.clip((0.50 - np.maximum(d10_chg, 0.80 * d2_chg)) / 0.40, 0.0, 1.0)

    hyg_c = asset_dfs["HYG"]["tr_close"].reindex(cal)
    ief_c = asset_dfs["IEF"]["tr_close"].reindex(cal)
    diff_r = (hyg_c / hyg_c.shift(1) - 1.0) - (ief_c / ief_c.shift(1) - 1.0)
    sig_cred = np.maximum((diff_r.rolling(63).std(ddof=1) * math.sqrt(252.0)).fillna(0.02).to_numpy(dtype=float), 0.02)
    zc63 = ((hyg_c / hyg_c.shift(63) - 1.0) - (ief_c / ief_c.shift(63) - 1.0)).fillna(0.0).to_numpy(dtype=float) / (sig_cred * math.sqrt(63.0 / 252.0))
    g_credit = np.clip((zc63 + 0.75) / 1.0, 0.0, 1.0)

    vts_a = uni["vts_s"].reindex(cal).ffill().fillna(1.0).to_numpy(dtype=float)
    g_vts = np.clip((1.10 - vts_a) / 0.12, 0.0, 1.0)
    g_macro = g_rate_eq * g_credit * g_vts

    spy_c = asset_dfs["SPY"]["tr_close"].reindex(cal)
    tlt_c = asset_dfs["TLT"]["tr_close"].reindex(cal)
    corr_sb = (spy_c / spy_c.shift(1) - 1.0).rolling(63).corr(tlt_c / tlt_c.shift(1) - 1.0).fillna(0.0).to_numpy(dtype=float)
    bond_ok = g_rate_bd * np.clip((0.25 - corr_sb) / 0.50, 0.0, 1.0)

    # Causal EWMA correlation matrix (halflife=21d, float64)
    decay = math.exp(-math.log(2.0) / 21.0)
    alpha = 1.0 - decay
    cov_mat = np.eye(m_len, dtype=np.float64) * (0.045 ** 2)
    pair_cnt = np.zeros((m_len, m_len), dtype=np.int32)
    c_ewm_hist = np.zeros((t_len, m_len, m_len), dtype=np.float64)

    for t in range(t_len):
        r_t = r_cov_mat[t]
        msk = np.isfinite(r_t)
        if np.any(msk):
            m2 = np.outer(msk, msk)
            rc = np.where(msk, r_t, 0.0)
            cov_mat = np.where(m2, decay * cov_mat + alpha * np.outer(rc, rc), cov_mat)
            pair_cnt += m2
        diag = np.maximum(np.diag(cov_mat), 1e-10)
        denom = np.sqrt(np.outer(diag, diag))
        ct = np.where(pair_cnt >= 21, cov_mat / denom, 0.0)
        np.fill_diagonal(ct, 1.0)
        c_ewm_hist[t] = ct

    sym_to_idx = {s: i for i, s in enumerate(all_syms)}
    return {
        "cal": cal,
        "all_syms": all_syms,
        "sym_to_idx": sym_to_idx,
        "extra_pillars": tuple(extra_pillars),
        "eligible": eligible,
        "sigma_mat": sigma_mat,
        "rz_mat": rz_mat,
        "ts_mat": ts_mat,
        "g_macro": g_macro,
        "g_rate_eq": g_rate_eq,
        "g_rate_bd": g_rate_bd,
        "g_credit": g_credit,
        "g_vts": g_vts,
        "bond_ok": bond_ok,
        "c_ewm_hist": c_ewm_hist,
    }


def build_v3_target_exposures(
    signals: dict[str, Any],
    *,
    target_vol: float,
    tau_z: float = 1.0,
    gamma: float = 2.5,
    corr_shrink: float = 0.25,
    drop_syms: tuple[str, ...] = (),
    extra_risk_weight: float = 0.65,
    rebalance_cadence: str = "weekly",
    ief_cap: float | None = 0.65,
    dbc_cap: float | None = 0.40,
    z_mats_cache: dict[float, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute Weekly-Friday Dual-Momentum + Shrunk-Covariance targeted 1x exposures."""
    _ = z_mats_cache
    cal: pd.DatetimeIndex = signals["cal"]
    all_syms: tuple[str, ...] = signals["all_syms"]
    sym_idx: dict[str, int] = signals["sym_to_idx"]
    drop_set = set(drop_syms)

    elig = signals["eligible"].copy()
    for dsym in drop_set:
        if dsym in sym_idx:
            elig[:, sym_idx[dsym]] = False

    tz = max(float(tau_z), 1e-4)
    rz = signals["rz_mat"]
    ts_bin = signals["ts_mat"]
    rz_thresh = (tz - 1.0) * 0.25
    ts_on = np.where(elig & (rz > rz_thresh), ts_bin, 0.0)

    sigma = signals["sigma_mat"]
    g_macro = signals["g_macro"]
    g_rate_eq = signals["g_rate_eq"]
    bond_ok = signals["bond_ok"]

    t_len, m_len = sigma.shape
    u_raw = np.zeros((t_len, m_len), dtype=np.float64)

    # 1. Agnostic Equity Softmax across listed eligible sectors
    eq_cols = [sym_idx[s] for s in EQUITY_MENU if s in sym_idx and s not in drop_set]
    if eq_cols:
        el_eq = elig[:, eq_cols]
        ts_eq = ts_on[:, eq_cols]
        rz_eq = rz[:, eq_cols]
        eq_act_mask = el_eq & (ts_eq > 0.25)
        breadth = np.sum(eq_act_mask, axis=1) / np.maximum(np.sum(el_eq, axis=1), 1).astype(float)

        logits = float(gamma) * np.clip(rz_eq / tz, 0.0, 3.0)
        logits_m = np.where(eq_act_mask, logits, -1e9)
        l_max = np.max(logits_m, axis=1, keepdims=True)
        exp_eq = np.where(eq_act_mask, np.exp(logits_m - l_max), 0.0)
        sum_exp = np.sum(exp_eq, axis=1, keepdims=True)
        eq_sh = np.where(sum_exp > 1e-12, exp_eq / np.maximum(sum_exp, 1e-12), 0.0)
        u_eq = eq_sh * ts_eq * g_macro[:, None]
        for k_i, col_j in enumerate(eq_cols):
            u_raw[:, col_j] += u_eq[:, k_i]
    else:
        breadth = np.zeros(t_len, dtype=np.float64)

    # 2. 4-Asset Orthogonal Refuges (GLD, IEF, TLT, DBC)
    if "GLD" in sym_idx and "GLD" not in drop_set:
        jg = sym_idx["GLD"]
        u_raw[:, jg] = 0.70 * ts_on[:, jg]
    if "IEF" in sym_idx and "IEF" not in drop_set:
        ji = sym_idx["IEF"]
        u_raw[:, ji] = 0.45 * ts_on[:, ji] * bond_ok
    if "TLT" in sym_idx and "TLT" not in drop_set:
        jt = sym_idx["TLT"]
        u_raw[:, jt] = 0.45 * ts_on[:, jt] * bond_ok
    if "DBC" in sym_idx and "DBC" not in drop_set:
        jd = sym_idx["DBC"]
        u_raw[:, jd] = 0.35 * ts_on[:, jd] * (1.0 - 0.50 * g_rate_eq)

    # 3. Optional Orthogonal Extra Pillars (e.g. BTC_1x)
    extra_cols = [sym_idx[s] for s in signals["extra_pillars"] if s in sym_idx and s not in drop_set]
    for col_j in extra_cols:
        u_raw[:, col_j] = float(extra_risk_weight) * ts_on[:, col_j]

    # 4. Exact shrunk-covariance risk targeting
    cs = float(corr_shrink)
    quad_c = np.einsum("ti,tij,tj->t", u_raw, signals["c_ewm_hist"], u_raw)
    quad_i = np.sum(u_raw * u_raw, axis=1)
    port_vol = np.sqrt(np.maximum((1.0 - cs) * quad_c + cs * quad_i, 0.0))

    act_tot = np.clip(np.sum(u_raw, axis=1), 0.0, 1.0)
    des_vol = float(target_vol) * act_tot
    scale = np.where(port_vol > 1e-12, des_vol / np.maximum(port_vol, 1e-12), 0.0)
    w_1x = (u_raw / np.maximum(sigma, 0.045)) * scale[:, None]
    w_1x[~elig] = 0.0

    # Strict caps on low-vol bonds/commodities so 1x cash is never starved
    if ief_cap is not None and "IEF" in sym_idx:
        ji = sym_idx["IEF"]
        w_1x[:, ji] = np.minimum(w_1x[:, ji], float(ief_cap))
    if dbc_cap is not None and "DBC" in sym_idx:
        jd = sym_idx["DBC"]
        w_1x[:, jd] = np.minimum(w_1x[:, jd], float(dbc_cap))

    u_fin = w_1x * sigma
    qc_f = np.einsum("ti,tij,tj->t", u_fin, signals["c_ewm_hist"], u_fin)
    qi_f = np.sum(u_fin * u_fin, axis=1)
    port_vol_fin = np.sqrt(np.maximum((1.0 - cs) * qc_f + cs * qi_f, 0.0))

    w_df = pd.DataFrame(w_1x, index=cal, columns=list(all_syms))
    pv_s = pd.Series(port_vol_fin, index=cal, name="port_cov_vol")
    if rebalance_cadence == "weekly":
        is_fri = cal.weekday == 4
        w_df = w_df.copy()
        w_df.loc[~is_fri] = np.nan
        w_df = w_df.ffill().fillna(0.0)
        pv_s = pv_s.where(is_fri).ffill().fillna(0.0)

    return {
        "w_1x": w_df,
        "port_cov_vol": pv_s,
        "eq_menu": tuple(s for s in EQUITY_MENU if s not in drop_set),
        "refuge_menu": tuple(s for s in REFUGE_MENU if s not in drop_set),
        "breadth": pd.Series(breadth, index=cal, name="breadth"),
        "g_macro": pd.Series(g_macro, index=cal, name="g_macro"),
    }


def map_risk_weights_to_cash_carriers(
    w_1x_df: pd.DataFrame,
    *,
    max_gross_cash: float = 1.0,
    prefer_qld: bool = True,
) -> pd.DataFrame:
    """Continuously map 1x beta targets onto 1x/2x/3x ETFs with zero cliff edges & sum <= max_gross_cash."""
    out_cols = list(dict.fromkeys(list(w_1x_df.columns) + ["QLD", "UPRO", "TQQQ", "TECL", "SOXL", "UGL", "TMF"]))
    car = pd.DataFrame(0.0, index=w_1x_df.index, columns=out_cols, dtype=float)
    for c in w_1x_df.columns:
        car[c] = np.maximum(w_1x_df[c].to_numpy(dtype=float), 0.0)

    arr = car.to_numpy(dtype=float)
    cidx = {c: j for j, c in enumerate(out_cols)}
    cap = float(max_gross_cash)

    if prefer_qld and "QQQ" in cidx and "QLD" in cidx:
        jq, j2 = cidx["QQQ"], cidx["QLD"]
        tot = arr.sum(axis=1)
        excess = np.maximum(0.0, tot - cap)
        max_sav = 0.5 * arr[:, jq]
        a_qld = np.clip(np.where(max_sav > 1e-12, excess / np.maximum(max_sav, 1e-12), 0.0), 0.0, 1.0)
        mv = a_qld * arr[:, jq]
        arr[:, jq] -= mv
        arr[:, j2] += 0.5 * mv

    pairs = [(cidx[src], cidx[dst], mult) for src, dst, mult in CARRIER_3X_SPECS if src in cidx and dst in cidx]
    tot = arr.sum(axis=1)
    excess = np.maximum(0.0, tot - cap)
    sav = np.zeros(len(arr), dtype=float)
    for js, _, mult in pairs:
        sav += arr[:, js] * (1.0 - 1.0 / mult)
    a_3x = np.clip(np.where(sav > 1e-12, excess / np.maximum(sav, 1e-12), 0.0), 0.0, 1.0)
    for js, jd, mult in pairs:
        mv = a_3x * arr[:, js]
        arr[:, js] -= mv
        arr[:, jd] += mv / mult

    tot = arr.sum(axis=1)
    over = tot > cap
    if np.any(over):
        arr[over] *= cap / tot[over, None]

    return pd.DataFrame(arr, index=w_1x_df.index, columns=out_cols)


def simulate_l1_deadband_portfolio(
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    *,
    l1_deadband: float = 0.05,
    fee_bps: float = 5.0,
    exec_mode: str = "close",
) -> dict[str, Any]:
    """Strict 1.0x zero-margin cash ETF simulator with smooth L1 portfolio deadband (no daily churn)."""
    if exec_mode not in {"open", "close"}:
        raise ValueError("exec_mode must be open or close")
    cal = weights_df.index
    assets = list(weights_df.columns)
    na = len(assets)
    nd = len(cal)
    f_tr = "tr_open" if exec_mode == "open" else "tr_close"

    px_tr_raw = np.column_stack([
        asset_dfs[a][f_tr].reindex(cal).to_numpy(dtype=float) if (a in asset_dfs and not asset_dfs[a].empty) else np.full(nd, np.nan)
        for a in assets
    ])
    px_cl_raw = np.column_stack([
        asset_dfs[a]["tr_close"].reindex(cal).to_numpy(dtype=float) if (a in asset_dfs and not asset_dfs[a].empty) else np.full(nd, np.nan)
        for a in assets
    ])
    valid_px = np.isfinite(px_tr_raw) & (px_tr_raw > 0.0) & np.isfinite(px_cl_raw) & (px_cl_raw > 0.0)
    px_tr = np.where(valid_px, px_tr_raw, 1.0)
    px_cl = np.where(valid_px, px_cl_raw, 1.0)

    s_tr = cash_df[f_tr].reindex(cal).ffill().bfill().to_numpy(dtype=float)
    s_cl = cash_df["tr_close"].reindex(cal).ffill().bfill().to_numpy(dtype=float)

    w_mat = np.where(valid_px, np.maximum(np.nan_to_num(weights_df.to_numpy(dtype=float), nan=0.0), 0.0), 0.0)
    rs = w_mat.sum(axis=1)
    over = rs > 1.0
    if np.any(over):
        w_mat[over] /= rs[over, None]

    fee_r = float(fee_bps) * 1e-4
    db = float(l1_deadband)
    cash = 1.0
    shares = np.zeros(na, dtype=float)
    s_sh = 0.0
    eq_hist = np.ones(nd, dtype=float)
    rebal_days = 0
    cum_fees = 0.0
    gross_sum = 0.0

    for i in range(nd):
        tw = w_mat[i]
        p_row = px_tr[i]
        sp = float(s_tr[i])
        cur_mv = shares * p_row
        eq_now = cash + float(np.sum(cur_mv)) + s_sh * sp

        cw = (cur_mv / eq_now) if eq_now > 1e-12 else np.zeros(na, dtype=float)
        l1 = float(np.sum(np.abs(tw - cw)))
        need = l1 > db

        if need:
            rebal_days += 1
            deltas = tw * max(eq_now, 0.0) - cur_mv
            sell_mask = deltas < -1e-12
            if np.any(sell_mask):
                for j in np.flatnonzero(sell_mask):
                    sa = min(-float(deltas[j]), float(cur_mv[j]))
                    fee = sa * fee_r
                    cash += sa - fee
                    cum_fees += fee
                    if sa >= float(cur_mv[j]) - 1e-12:
                        shares[j] = 0.0
                    else:
                        shares[j] = max(0.0, shares[j] - sa / float(p_row[j]))

            buy_mask = (deltas > 1e-12) & valid_px[i]
            if np.any(buy_mask):
                tb = float(np.sum(deltas[buy_mask]))
                av = cash + s_sh * sp * (1.0 - fee_r)
                nc = tb * (1.0 + fee_r)
                sc = min(1.0, max(0.0, av) / nc) if nc > 0.0 else 1.0
                if cash < tb * sc * (1.0 + fee_r) and s_sh > 0.0 and sp > 0.0:
                    sf = tb * sc * (1.0 + fee_r) - cash
                    ss = min(s_sh * sp, sf / max(1.0 - fee_r, 1e-9))
                    fee_s = ss * fee_r
                    cash += ss - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0 if ss >= s_sh * sp - 1e-12 else max(0.0, s_sh - ss / sp)
                for j in np.flatnonzero(buy_mask):
                    ba = float(deltas[j]) * sc
                    if ba <= 1e-12:
                        continue
                    fee = ba * fee_r
                    cash -= ba + fee
                    cum_fees += fee
                    shares[j] += ba / float(p_row[j])

        cur_s = s_sh * sp
        cash_tgt = max(0.0, cash + cur_s)
        if cash_tgt <= 1e-12 and s_sh > 0.0:
            fee_s = cur_s * fee_r
            cash += cur_s - fee_s
            cum_fees += fee_s
            s_sh = 0.0
        elif cash < -1e-12 and s_sh > 0.0 and sp > 0.0:
            ss = min(cur_s, -cash / max(1.0 - fee_r, 1e-9))
            if ss > 1e-12:
                fee_s = ss * fee_r
                cash += ss - fee_s
                cum_fees += fee_s
                s_sh = 0.0 if ss >= cur_s - 1e-12 else max(0.0, s_sh - ss / sp)
        elif cash_tgt > 1e-12 and sp > 0.0 and (need or abs(cash_tgt - cur_s) > 0.02 * max(eq_now, 1e-9)):
            ds = cash_tgt - cur_s
            if ds > 1e-12:
                bs = min(ds, max(0.0, cash / (1.0 + fee_r)))
                if bs > 1e-12:
                    fee_s = bs * fee_r
                    cash -= bs + fee_s
                    cum_fees += fee_s
                    s_sh += bs / sp
            elif ds < -1e-12:
                ss = min(-ds, cur_s)
                if ss > 1e-12:
                    fee_s = ss * fee_r
                    cash += ss - fee_s
                    cum_fees += fee_s
                    s_sh = 0.0 if ss >= cur_s - 1e-12 else max(0.0, s_sh - ss / sp)

        if abs(cash) < 1e-12:
            cash = 0.0
        assert cash >= -1e-9, "1.0x zero-margin violation"

        mv_risk_cl = float(np.sum(shares * px_cl[i]))
        eq_cl = cash + mv_risk_cl + s_sh * float(s_cl[i])
        eq_hist[i] = eq_cl
        if eq_cl > 0.0:
            gross_sum += mv_risk_cl / eq_cl

    yrs = max((cal[-1] - cal[0]).days / 365.25, 1e-9)
    return {
        "equity": pd.Series(eq_hist, index=cal, name="equity"),
        "equity_arr": eq_hist,
        "rebal_per_year": round(rebal_days / yrs, 1),
        "avg_risk_expo": round(gross_sum / max(nd, 1), 3),
        "cum_fees": round(cum_fees, 4),
    }


def _eval_v3_variant(
    signals: dict[str, Any],
    asset_dfs: dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    rf_s: pd.Series,
    *,
    target_vol: float,
    tau_z: float = 1.0,
    gamma: float = 2.5,
    corr_shrink: float = 0.25,
    l1_deadband: float = 0.05,
    drop_syms: tuple[str, ...] = (),
    exec_mode: str = "open",
    fee_bps: float = 10.0,
) -> dict[str, Any]:
    exp = build_v3_target_exposures(
        signals,
        target_vol=target_vol,
        tau_z=tau_z,
        gamma=gamma,
        corr_shrink=corr_shrink,
        drop_syms=drop_syms,
        rebalance_cadence="weekly",
    )
    w_car_raw = map_risk_weights_to_cash_carriers(exp["w_1x"], max_gross_cash=1.0, prefer_qld=True)
    w_car = w_car_raw.shift(1).fillna(0.0) if exec_mode == "open" else w_car_raw
    sim = simulate_l1_deadband_portfolio(asset_dfs, cash_df, w_car, l1_deadband=l1_deadband, fee_bps=fee_bps, exec_mode=exec_mode)
    eq_s = sim["equity"]
    rets_s = (eq_s / eq_s.shift(1) - 1.0).dropna()
    return {
        "eq": eq_s,
        "eq_arr": sim["equity_arr"],
        "rets": rets_s,
        "w_1x": exp["w_1x"],
        "w_car": w_car,
        "rebal_per_year": sim["rebal_per_year"],
        "avg_risk_expo": sim["avg_risk_expo"],
        "cum_fees": sim["cum_fees"],
        "eras": subperiod_7era_table(eq_s, rf_s),
        "dsr_n200": deflated_sharpe_audit(rets_s, n_trials=200, sr_std=0.25),
        "dsr_n5000": deflated_sharpe_audit(rets_s, n_trials=5000, sr_std=0.28),
        "horizon_10x_1999": compute_rolling_10x_horizon_stats(eq_s),
        "horizon_10x_2010": compute_rolling_10x_horizon_stats(eq_s.loc["2010-04-01":]),
    }


def _pack_public_metrics(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "eras": res["eras"],
        "dsr": res["dsr_n5000"],
        "dsr_n200": res["dsr_n200"],
        "dsr_n5000": res["dsr_n5000"],
        "horizon_10x_1999": res["horizon_10x_1999"],
        "horizon_10x_2010": res["horizon_10x_2010"],
        "rebal_per_year": res["rebal_per_year"],
        "avg_risk_expo": res["avg_risk_expo"],
        "cum_fees": res["cum_fees"],
    }


def _run_prefix_truncation_audit(
    label: str,
    target_vol: float,
    full_w_open: pd.DataFrame,
    full_eq_open: pd.Series,
    cutoffs: tuple[str, ...] = ("2002-12-31", "2008-12-31", "2018-12-31", "2024-06-30"),
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    all_passed = True
    for c_str in cutoffs:
        raw_t = load_v3_raw_files(cutoff=pd.Timestamp(c_str))
        uni_t = prepare_v3_universe(raw_t)
        sig_t = precompute_v3_core_signals(uni_t)
        exp_t = build_v3_target_exposures(sig_t, target_vol=target_vol, tau_z=1.0, gamma=2.5, corr_shrink=0.25, rebalance_cadence="weekly")
        w_t = map_risk_weights_to_cash_carriers(exp_t["w_1x"], max_gross_cash=1.0, prefer_qld=True).shift(1).fillna(0.0)
        sim_t = simulate_l1_deadband_portfolio(uni_t["asset_dfs"], uni_t["cash_df"], w_t, l1_deadband=0.05, fee_bps=10.0, exec_mode="open")
        cal_t = uni_t["cal"]
        w_ref = full_w_open.loc[cal_t, w_t.columns]
        eq_ref = full_eq_open.loc[cal_t]
        max_w_diff = float(np.max(np.abs(w_t.to_numpy() - w_ref.to_numpy())))
        max_eq_diff = float(np.max(np.abs(sim_t["equity"].to_numpy() - eq_ref.to_numpy())))
        passed = (max_w_diff <= 1e-12) and (max_eq_diff <= 1e-12)
        if not passed:
            all_passed = False
        rows.append({"cutoff": c_str, "bars": int(len(cal_t)), "max_w_diff": max_w_diff, "max_eq_diff": max_eq_diff, "passed": passed})
    return {"label": label, "atol": 1e-12, "all_passed": all_passed, "cutoffs": rows}


def run_v3_orthogonal_study(*, save_json: bool = True, out_path: Path = DEFAULT_OUT_JSON) -> dict[str, Any]:
    t0 = time.time()
    raw = load_v3_raw_files()
    uni = prepare_v3_universe(raw)
    cal = uni["cal"]
    asset_dfs = uni["asset_dfs"]
    cash_df = uni["cash_df"]
    rf_s = cash_df["tr_close"]

    signals = precompute_v3_core_signals(uni)

    g1_grid = (0.055, 0.062, 0.070, 0.078, 0.085)
    g2_grid = (0.13, 0.15, 0.17, 0.19, 0.22)
    sweep_rows: list[dict[str, Any]] = []
    sweep_cache: dict[float, dict[str, Any]] = {}
    for tv in tuple(dict.fromkeys(list(g1_grid) + list(g2_grid))):
        res = _eval_v3_variant(signals, asset_dfs, cash_df, rf_s, target_vol=tv, exec_mode="open", fee_bps=10.0)
        sweep_cache[tv] = res
        m_pre = res["eras"]["pre25_1999_2024"]
        m_10 = compute_comprehensive_risk_metrics(res["eq"].loc["2010-04-01":"2024-12-31"], rf_s)
        sweep_rows.append(
            {
                "target_vol": tv,
                "pre25_1999_2024": m_pre,
                "pre25_2010_2024": m_10,
                "holdout_2025_2026": res["eras"]["2025_2026_BlindHoldout"],
                "full_1999_2026": res["eras"]["full_1999_2026"],
                "rebal_per_year": res["rebal_per_year"],
            }
        )

    def _pick_g1() -> float:
        cands = []
        for tv in g1_grid:
            m_all = sweep_cache[tv]["eras"]["pre25_1999_2024"]
            m_mod = compute_comprehensive_risk_metrics(sweep_cache[tv]["eq"].loc["2010-04-01":"2024-12-31"], rf_s)
            worst_mdd = max(m_all["mdd_pct"], m_mod["mdd_pct"])
            tier = 2 if worst_mdd <= 8.5 else (1 if worst_mdd <= 9.5 else 0)
            score = m_all["calmar"] + 0.05 * m_all["cagr_pct"] if tier > 0 else -worst_mdd
            cands.append((tier, score, tv))
        return max(cands)[2]

    def _pick_g2() -> float:
        cands = []
        for tv in g2_grid:
            m_all = sweep_cache[tv]["eras"]["pre25_1999_2024"]
            cands.append((m_all["calmar"] + 0.04 * m_all["cagr_pct"], tv))
        return max(cands)[1]

    g1_tv = _pick_g1()
    g2_tv = _pick_g2()

    g1_open = sweep_cache[g1_tv]
    g2_open = sweep_cache[g2_tv]
    g1_close = _eval_v3_variant(signals, asset_dfs, cash_df, rf_s, target_vol=g1_tv, exec_mode="close", fee_bps=5.0)
    g2_close = _eval_v3_variant(signals, asset_dfs, cash_df, rf_s, target_vol=g2_tv, exec_mode="close", fee_bps=5.0)

    orig_f = E.LONG_FUNDING_PER_DAY
    try:
        okx_res = run_okx_benchmark(asset_dfs["QQQ"], asset_dfs["GLD"])
    finally:
        E.LONG_FUNDING_PER_DAY = orig_f
    okx_eq = okx_res["equity"].reindex(cal).ffill().dropna()

    baselines = {
        "SPY_1x_BH": subperiod_7era_table(asset_dfs["SPY"]["tr_close"], rf_s),
        "QQQ_1x_BH": subperiod_7era_table(asset_dfs["QQQ"]["tr_close"], rf_s),
        "SOXL_3x_Spliced_BH": subperiod_7era_table(asset_dfs["SOXL"]["tr_close"].loc["2001-07-13":], rf_s),
        "OKX_Live_Basket_Sim": subperiod_7era_table(okx_eq, rf_s),
    }

    cf_specs = [
        ("Full_Menu", ()),
        ("Ex_SOXX_SMH", ("SOXX", "SMH")),
        ("Ex_Tech_All", ("SMH", "SOXX", "XLK", "QQQ")),
    ]
    counterfactuals: dict[str, Any] = {"gear1": {}, "gear2": {}}
    for cname, drops in cf_specs:
        r1 = g1_open if not drops else _eval_v3_variant(signals, asset_dfs, cash_df, rf_s, target_vol=g1_tv, drop_syms=drops, exec_mode="open", fee_bps=10.0)
        r2 = g2_open if not drops else _eval_v3_variant(signals, asset_dfs, cash_df, rf_s, target_vol=g2_tv, drop_syms=drops, exec_mode="open", fee_bps=10.0)
        counterfactuals["gear1"][cname] = _pack_public_metrics(r1)
        counterfactuals["gear2"][cname] = _pack_public_metrics(r2)

    cscv_rets: dict[str, pd.Series] = {}
    eq_wf_g1: list[np.ndarray] = []
    eq_wf_g2: list[np.ndarray] = []
    wf_labels: list[dict[str, float]] = []
    for tz in (0.75, 1.0, 1.25):
        for gm in (1.5, 2.5, 3.5):
            for cs in (0.15, 0.25, 0.35):
                r_c1 = _eval_v3_variant(signals, asset_dfs, cash_df, rf_s, target_vol=g1_tv, tau_z=tz, gamma=gm, corr_shrink=cs, exec_mode="open", fee_bps=10.0)
                r_c2 = _eval_v3_variant(signals, asset_dfs, cash_df, rf_s, target_vol=g2_tv, tau_z=tz, gamma=gm, corr_shrink=cs, exec_mode="open", fee_bps=10.0)
                cscv_rets[f"g1_tz{tz}_g{gm}_cs{cs}"] = r_c1["rets"]
                cscv_rets[f"g2_tz{tz}_g{gm}_cs{cs}"] = r_c2["rets"]
                eq_wf_g1.append(r_c1["eq_arr"])
                eq_wf_g2.append(r_c2["eq_arr"])
                wf_labels.append({"tau_z": tz, "gamma": gm, "corr_shrink": cs})

    cscv_df = pd.DataFrame(cscv_rets).dropna()
    pbo_all = cscv_pbo_audit(cscv_df, n_blocks=16)
    pbo_g1 = cscv_pbo_audit(cscv_df[[c for c in cscv_df.columns if c.startswith("g1_")]], n_blocks=16)
    pbo_g2 = cscv_pbo_audit(cscv_df[[c for c in cscv_df.columns if c.startswith("g2_")]], n_blocks=16)

    def _run_wf(eq_list: list[np.ndarray]) -> dict[str, Any]:
        wf_segs: list[pd.Series] = []
        picks: list[dict[str, Any]] = []
        for yr in range(2005, 2027):
            tr1 = int(cal.searchsorted(pd.Timestamp(f"{yr - 1}-12-31"), side="right"))
            te0 = int(cal.searchsorted(pd.Timestamp(f"{yr}-01-01"), side="left"))
            te1 = int(cal.searchsorted(pd.Timestamp(f"{yr}-12-31"), side="right"))
            tr_yrs = max((cal[tr1 - 1] - cal[0]).days / 365.25, 1.0)
            best_i, best_sc = 0, -1e9
            for idx_w, arr in enumerate(eq_list):
                seg = arr[:tr1]
                cagr_tr = (seg[-1] ** (1.0 / tr_yrs) - 1.0) * 100.0
                mdd_tr = float(np.max(1.0 - seg / np.maximum.accumulate(seg))) * 100.0
                sc = cagr_tr / max(mdd_tr, 1.0)
                if sc > best_sc:
                    best_sc, best_i = sc, idx_w
            if te1 > te0:
                ab = eq_list[best_i]
                wf_segs.append(pd.Series(ab[te0:te1] / ab[te0 - 1 : te1 - 1] - 1.0, index=cal[te0:te1]))
                picks.append({"year": yr, "idx": best_i, "params": wf_labels[best_i]})
        wfeq = (1.0 + pd.concat(wf_segs).sort_index()).cumprod()
        return {
            "wf_2005_2026": compute_comprehensive_risk_metrics(wfeq, rf_s.reindex(wfeq.index)),
            "wf_2025_2026_holdout": compute_comprehensive_risk_metrics(wfeq.loc["2025-01-01":], rf_s.reindex(wfeq.loc["2025-01-01":].index)),
            "yearly_picks_sample": picks[-5:],
        }

    wf_oos = {"gear1": _run_wf(eq_wf_g1), "gear2": _run_wf(eq_wf_g2)}
    boot_g1 = stationary_block_bootstrap(g1_open["rets"], n_sims=1000, mean_block=21, seed=42)
    boot_g2 = stationary_block_bootstrap(g2_open["rets"], n_sims=1000, mean_block=21, seed=43)

    rng = np.random.default_rng(2026)

    def _mc_plateau(base_tv: float, n_draws: int) -> dict[str, Any]:
        cagrs, mdds, calmars, sharpes = [], [], [], []
        for _ in range(n_draws):
            f_tz, f_gm, f_cs, f_db, f_tv = rng.uniform(0.75, 1.25, size=5)
            r_mc = _eval_v3_variant(
                signals,
                asset_dfs,
                cash_df,
                rf_s,
                target_vol=float(np.clip(base_tv * f_tv, 0.03, 0.35)),
                tau_z=float(np.clip(1.0 * f_tz, 0.4, 2.0)),
                gamma=float(np.clip(2.5 * f_gm, 0.5, 4.5)),
                corr_shrink=float(np.clip(0.25 * f_cs, 0.05, 0.60)),
                l1_deadband=float(np.clip(0.05 * f_db, 0.01, 0.15)),
                exec_mode="open",
                fee_bps=10.0,
            )
            mf = r_mc["eras"]["full_1999_2026"]
            cagrs.append(mf["cagr_pct"])
            mdds.append(mf["mdd_pct"])
            calmars.append(mf["calmar"])
            sharpes.append(mf["sharpe"])
        return {
            "n_draws": n_draws,
            "cagr_p05_p50_p95": [round(float(np.quantile(cagrs, q)), 2) for q in (0.05, 0.50, 0.95)],
            "mdd_p05_p50_p95": [round(float(np.quantile(mdds, q)), 2) for q in (0.05, 0.50, 0.95)],
            "calmar_p05_p50_p95": [round(float(np.quantile(calmars, q)), 2) for q in (0.05, 0.50, 0.95)],
            "sharpe_p05_p50_p95": [round(float(np.quantile(sharpes, q)), 2) for q in (0.05, 0.50, 0.95)],
        }

    mc_plateau = {"gear1_100draws": _mc_plateau(g1_tv, 100), "gear2_100draws": _mc_plateau(g2_tv, 100)}
    trunc_g1 = _run_prefix_truncation_audit("v3_fortress_mdd_div10", g1_tv, g1_open["w_car"], g1_open["eq"])
    trunc_g2 = _run_prefix_truncation_audit("v3_balanced_1x", g2_tv, g2_open["w_car"], g2_open["eq"])
    assert trunc_g1["all_passed"] and trunc_g2["all_passed"], "Prefix truncation causality check failed!"

    summary = _clean_json(
        {
            "runtime_seconds": round(time.time() - t0, 2),
            "universe_start": str(cal[0].date()),
            "universe_end": str(cal[-1].date()),
            "bars": int(len(cal)),
            "parameter_count": 5,
            "universal_constants": {"tau_z": 1.0, "gamma": 2.5, "corr_shrink": 0.25, "l1_deadband": 0.05},
            "selected_pre25_target_vol": {"v3_fortress_mdd_div10": g1_tv, "v3_balanced_1x": g2_tv},
            "single_dial_pareto_sweep_open10bp": sweep_rows,
            "baselines": baselines,
            "gears": {
                "v3_fortress_mdd_div10_open10bp": _pack_public_metrics(g1_open),
                "v3_fortress_mdd_div10_close5bp": _pack_public_metrics(g1_close),
                "v3_balanced_1x_open10bp": _pack_public_metrics(g2_open),
                "v3_balanced_1x_close5bp": _pack_public_metrics(g2_close),
            },
            "counterfactuals_leave_winners_out_open10bp": counterfactuals,
            "anti_overfit_audits": {
                "cscv_pbo_all54": pbo_all,
                "cscv_pbo_gear1_27": pbo_g1,
                "cscv_pbo_gear2_27": pbo_g2,
                "bootstrap_1000_gear1": boot_g1,
                "bootstrap_1000_gear2": boot_g2,
                "walk_forward_oos_2005_2026": wf_oos,
                "mc_plateau_pm25_200draws": mc_plateau,
            },
            "causality_prefix_truncation_check": {
                "all_passed": trunc_g1["all_passed"] and trunc_g2["all_passed"],
                "atol": 1e-12,
                "gear1": trunc_g1,
                "gear2": trunc_g2,
            },
        }
    )
    if save_json:
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _fmt_e(m: dict[str, Any]) -> str:
    c = m.get("cagr_pct", 0.0)
    d = m.get("mdd_pct", 0.0)
    u = m.get("max_underwater_cal_days", 0)
    cal = m.get("calmar", 0.0)
    sh = m.get("sharpe", 0.0)
    return f"CAGR={c:5.2f}% MDD={d:5.2f}% UW={u:4d}d Cal={cal:4.2f} Sh={sh:4.2f}"


def print_report(summary: dict[str, Any]) -> None:
    st = summary["universe_start"]
    en = summary["universe_end"]
    rt = summary["runtime_seconds"]
    tv1 = summary["selected_pre25_target_vol"]["v3_fortress_mdd_div10"]
    tv2 = summary["selected_pre25_target_vol"]["v3_balanced_1x"]
    print(f"FP-v3 Zero-Cliff Core v2 | Range={st}..{en} | G1_tv={tv1} G2_tv={tv2} | Runtime={rt}s")

    print("\n=== GEAR 1 & GEAR 2 (T+1 Open 10bp vs Close 5bp) ===")
    for k in ("v3_fortress_mdd_div10_open10bp", "v3_fortress_mdd_div10_close5bp", "v3_balanced_1x_open10bp", "v3_balanced_1x_close5bp"):
        g = summary["gears"][k]
        er = g["eras"]
        s99 = _fmt_e(er["full_1999_2026"])
        s10 = _fmt_e(er["modern_2010_2026"])
        shold = _fmt_e(er["2025_2026_BlindHoldout"])
        dsr2 = g["dsr_n200"].get("prob_true_skill")
        dsr5 = g["dsr_n5000"].get("prob_true_skill")
        reb = g["rebal_per_year"]
        print(f"  {k:32s} | 99-26: {s99} | 10-26: {s10} | Hold25: {shold} | Reb={reb}/yr DSR200={dsr2} DSR5k={dsr5}")

    print("\n=== LEAVE-WINNERS-OUT COUNTERFACTUALS (T+1 Open 10bp, 1999-2026) ===")
    for gk in ("gear1", "gear2"):
        for cn, res in summary["counterfactuals_leave_winners_out_open10bp"][gk].items():
            s99 = _fmt_e(res["eras"]["full_1999_2026"])
            s10 = _fmt_e(res["eras"]["modern_2010_2026"])
            print(f"  {gk:6s} {cn:14s} | 99-26: {s99} | 10-26: {s10}")

    ao = summary["anti_overfit_audits"]
    pbo_val = ao["cscv_pbo_all54"].get("pbo_pct", ao["cscv_pbo_all54"].get("pbo"))
    mc2 = ao["mc_plateau_pm25_200draws"]["gear2_100draws"]
    cc = summary["causality_prefix_truncation_check"]["all_passed"]
    print(f"\n=== ANTI-OVERFIT: PBO(54)={pbo_val}% | G2_MC={mc2} | PrefixTruncPASS={cc} ===")


def main() -> int:
    p = argparse.ArgumentParser(description="FP-v3 Zero-Cliff 27.9y Orthogonal Core Engine v2.")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = p.parse_args()
    summary = run_v3_orthogonal_study(save_json=not args.no_save, out_path=Path(args.out_json))
    print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
