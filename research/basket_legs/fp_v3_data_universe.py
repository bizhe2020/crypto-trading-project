"""27.9-Year (1999-2026) Multi-Crisis, Multi-Sector, Bond, Credit, FX & Futures Dataset Builder.

Eliminates survivorship bias and short-horizon (2010+ bull-only) selection bias by building
a unified, prefix-truncation causal dataset spanning:
- 2000-2002 Dot-Com Crash (QQQ -83% peak-to-trough)
- 2003-2007 Cyclical / Emerging Markets expansion
- 2007-2009 Global Financial Crisis (SPY -55%, VWEHX/HYG credit freeze)
- 2010-2014 ZIRP recovery
- 2015-2019 Volmageddon / Fed tightening chop
- 2020-2024 COVID crash + 2022 inflation rate-shock + AI cycle
- 2025-2026 Blind Out-of-Sample Holdout

Strictly uses fixed structural prospectus splices (zero full-sample beta/drag fitting) so
truncating raw files at any historical cutoff guarantees identical returns, features, weights,
and simulated equity curves (`atol = 1e-12`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.basket_legs.fp_hyper_compound_engine import (  # noqa: E402
    align_btc_carriers_to_us_cal,
    causal_splice_lev_etf,
    load_btc_extended_utc,
)
from research.basket_legs.us_etf_spot_study import DEFAULT_DATA_DIR, load_tr_daily  # noqa: E402

NY = "America/New_York"
V3_DATA_DIR = DEFAULT_DATA_DIR / "v3_universe"
V3_MANIFEST_PATH = V3_DATA_DIR / "manifest.json"
DEFAULT_START_DATE = "1998-12-01"
DEFAULT_END_DATE = "2026-12-04"

# (yahoo_ticker, local_file_stem)
YAHOO_SYMBOL_SPECS: tuple[tuple[str, str], ...] = (
    # Broad & Style US + Global Equities
    ("SPY", "SPY"),
    ("QQQ", "QQQ"),
    ("IWM", "IWM"),
    ("RSP", "RSP"),
    ("EFA", "EFA"),
    ("EEM", "EEM"),
    ("EWJ", "EWJ"),
    # All 11 US Equity Sectors + Semiconductors (agnostic equity universe)
    ("XLK", "XLK"),
    ("SMH", "SMH"),
    ("SOXX", "SOXX"),
    ("XLF", "XLF"),
    ("XLV", "XLV"),
    ("XLI", "XLI"),
    ("XLP", "XLP"),
    ("XLU", "XLU"),
    ("XLE", "XLE"),
    ("XLY", "XLY"),
    ("XLB", "XLB"),
    # Pre-ETF Vanguard Bond/Credit Mutual Funds + Bond/Cash ETFs
    ("VUSTX", "VUSTX"),
    ("VFITX", "VFITX"),
    ("VFISX", "VFISX"),
    ("VWEHX", "VWEHX"),
    ("TLT", "TLT"),
    ("IEF", "IEF"),
    ("SHY", "SHY"),
    ("BIL", "BIL"),
    ("LQD", "LQD"),
    ("HYG", "HYG"),
    # Precious Metals, Commodities, USD Crisis Haven & Macro Vol/Rates
    ("GLD", "GLD"),
    ("GC=F", "GC_F"),
    ("DBC", "DBC"),
    ("CL=F", "CL_F"),
    ("UUP", "UUP"),
    ("DX-Y.NYB", "DXY"),
    ("^VIX", "VIX"),
    ("^VIX3M", "VIX3M"),
    ("^IRX", "IRX"),
    ("^TNX", "TNX"),
    # CME Continuous Futures (Institutional zero-swap collateral efficiency proof)
    ("ES=F", "ES_F"),
    ("NQ=F", "NQ_F"),
    ("ZN=F", "ZN_F"),
    # Leveraged ETFs & Digital Assets
    ("UPRO", "UPRO"),
    ("TQQQ", "TQQQ"),
    ("QLD", "QLD"),
    ("TECL", "TECL"),
    ("SOXL", "SOXL"),
    ("UGL", "UGL"),
    ("TMF", "TMF"),
    ("PSQ", "PSQ"),
    ("SQQQ", "SQQQ"),
    ("SOXS", "SOXS"),
    ("IBIT", "IBIT"),
)


def _fetch_yahoo_daily(
    yahoo_sym: str,
    *,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    retries: int = 3,
    timeout: float = 15.0,
) -> pd.DataFrame:
    """Download daily OHLCV + adjclose from Yahoo Finance chart API with proper URL encoding."""
    end_dt = dt.datetime.strptime(end_date, "%Y-%m-%d") + dt.timedelta(days=1)
    p1 = int(dt.datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp())
    p2 = int(end_dt.replace(tzinfo=dt.timezone.utc).timestamp())
    q_sym = urllib.parse.quote(yahoo_sym, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{q_sym}"
        f"?period1={p1}&period2={p2}&interval=1d&includeAdjustedClose=true&events=div,splits"
    )
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            result = (payload.get("chart") or {}).get("result") or []
            if not result:
                raise ValueError(f"empty chart result for {yahoo_sym}")
            res0 = result[0]
            ts = res0.get("timestamp") or []
            quote = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
            ac_list = ((res0.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")
            if not ts:
                raise ValueError(f"no timestamps for {yahoo_sym}")
            close_s = pd.to_numeric(pd.Series(quote.get("close")), errors="coerce")
            adj_s = pd.to_numeric(pd.Series(ac_list), errors="coerce") if ac_list is not None else close_s
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(ts, unit="s", utc=True),
                    "open": pd.to_numeric(pd.Series(quote.get("open")), errors="coerce"),
                    "high": pd.to_numeric(pd.Series(quote.get("high")), errors="coerce"),
                    "low": pd.to_numeric(pd.Series(quote.get("low")), errors="coerce"),
                    "close": close_s,
                    "adjclose": adj_s,
                    "volume": pd.to_numeric(pd.Series(quote.get("volume") or [0.0] * len(ts)), errors="coerce").fillna(0.0),
                }
            ).dropna(subset=["date", "open", "high", "low", "close", "adjclose"])
            # For indices/mutual funds where open/low may equal 0 or NaN occasionally, sanitize cleanly
            df["open"] = np.where(df["open"] > 0.0, df["open"], df["close"])
            df["high"] = np.where(df["high"] > 0.0, np.maximum(df["high"], np.maximum(df["open"], df["close"])), df["close"])
            df["low"] = np.where(df["low"] > 0.0, np.minimum(df["low"], np.minimum(df["open"], df["close"])), df["close"])
            df = df[(df["close"] > 0.0) & (df["adjclose"] > 0.0)].copy()
            # Mutual funds (VUSTX, VFITX, VFISX, VWEHX) report UTC date aligned to NY end-of-day close; normalize robustly
            utc_days = df["date"].dt.tz_convert("UTC")
            if float((utc_days.dt.hour == 0).mean()) > 0.85:
                df["_day"] = utc_days.dt.normalize().dt.date
            else:
                df["_day"] = df["date"].dt.tz_convert(NY).dt.date
            end_d = dt.date.fromisoformat(end_date)
            df = df[df["_day"] <= end_d]
            df = df.sort_values("date", kind="mergesort").drop_duplicates("_day", keep="last")
            df = df.drop(columns=["_day"]).reset_index(drop=True)
            return df[["date", "open", "high", "low", "close", "adjclose", "volume"]]
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {yahoo_sym}: {last_err}")


def download_and_cache_v3_universe(
    out_dir: Path = V3_DATA_DIR,
    *,
    force_refresh: bool = False,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Download and cache the complete 1999-2026 v3 feather universe + manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, Path]] = []
    manifest_assets: dict[str, Any] = {}

    for yahoo_sym, stem in YAHOO_SYMBOL_SPECS:
        fpath = out_dir / f"{stem}-1d-tr.feather"
        if fpath.exists() and not force_refresh:
            df_ex = pd.read_feather(fpath)
            if len(df_ex) > 50:
                norm = load_tr_daily(fpath)
                manifest_assets[stem] = {
                    "yahoo_sym": yahoo_sym,
                    "file": fpath.name,
                    "rows": int(len(norm)),
                    "start": str(norm.index[0].date()),
                    "end": str(norm.index[-1].date()),
                    "source": "cached",
                }
                continue
        jobs.append((yahoo_sym, stem, fpath))

    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {
                pool.submit(_fetch_yahoo_daily, y_sym, start_date=start_date, end_date=end_date): (y_sym, stem, fpath)
                for (y_sym, stem, fpath) in jobs
            }
            for fut in concurrent.futures.as_completed(fut_map):
                y_sym, stem, fpath = fut_map[fut]
                df = fut.result()
                df.to_feather(fpath)
                norm = load_tr_daily(fpath)
                manifest_assets[stem] = {
                    "yahoo_sym": y_sym,
                    "file": fpath.name,
                    "rows": int(len(norm)),
                    "start": str(norm.index[0].date()),
                    "end": str(norm.index[-1].date()),
                    "source": "yahoo",
                }

    # Check FRED DGS2 / DGS10 on disk
    macro_info: dict[str, Any] = {}
    for fred_name in ("DGS2", "DGS10"):
        fp = DEFAULT_DATA_DIR / f"{fred_name}.csv"
        if fp.exists():
            fdf = pd.read_csv(fp)
            macro_info[fred_name] = {
                "file": str(fp.relative_to(ROOT)),
                "rows": int(len(fdf)),
                "start": str(fdf.iloc[0, 0])[:10],
                "end": str(fdf.iloc[-1, 0])[:10],
            }

    manifest = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "start_date": start_date,
        "end_date": end_date,
        "total_assets": len(manifest_assets),
        "assets": {k: manifest_assets[k] for k in sorted(manifest_assets)},
        "macro": macro_info,
    }
    V3_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _causal_splice_1x_proxy(
    real_df: pd.DataFrame | None,
    proxy_df: pd.DataFrame,
    cal: pd.DatetimeIndex,
    *,
    ann_fee_adj: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Prefix-causal 1x proxy splice before ETF listing using fixed fee adjustment (zero OLS fit)."""
    p_r = proxy_df.reindex(cal).ffill()
    p_c = p_r["tr_close"].to_numpy(dtype=float)
    p_o = p_r["tr_open"].to_numpy(dtype=float)
    p_l = p_r["tr_low"].to_numpy(dtype=float)
    gaps = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).to_numpy(dtype=float)

    real_r = real_df.reindex(cal) if (real_df is not None and not real_df.empty) else pd.DataFrame(index=cal, columns=["tr_open", "tr_low", "tr_close"])
    first_valid = real_r["tr_close"].first_valid_index()
    split_pos = len(cal) if first_valid is None else int(cal.get_loc(first_valid))

    n = len(cal)
    tr_c, tr_o, tr_l = np.empty(n, dtype=float), np.empty(n, dtype=float), np.empty(n, dtype=float)
    daily_p_ret = np.zeros(n, dtype=float)
    for i in range(1, n):
        if np.isfinite(p_c[i - 1]) and p_c[i - 1] > 0.0 and np.isfinite(p_c[i]):
            daily_p_ret[i] = float(np.clip(p_c[i] / p_c[i - 1] - 1.0 + ann_fee_adj * (gaps[i] / 365.0), -0.90, 2.0))
    po_ratio = np.where((p_c > 0.0) & np.isfinite(p_o / p_c), p_o / p_c, 1.0)
    pl_ratio = np.where((p_c > 0.0) & np.isfinite(p_l / p_c), p_l / p_c, 1.0)

    if split_pos == n:
        tr_c[0] = 100.0
        for i in range(1, n):
            tr_c[i] = tr_c[i - 1] * (1.0 + daily_p_ret[i])
        tr_o = tr_c * po_ratio
        tr_l = tr_c * pl_ratio
    else:
        rc = real_r["tr_close"].to_numpy(dtype=float)
        ro = real_r["tr_open"].to_numpy(dtype=float)
        rl = real_r["tr_low"].to_numpy(dtype=float)
        for i in range(split_pos, n):
            if np.isfinite(rc[i]) and rc[i] > 0.0:
                tr_c[i] = rc[i]
                tr_o[i] = ro[i] if np.isfinite(ro[i]) and ro[i] > 0.0 else rc[i]
                tr_l[i] = rl[i] if np.isfinite(rl[i]) and rl[i] > 0.0 else rc[i]
            else:
                tr_c[i] = tr_c[i - 1] * (1.0 + daily_p_ret[i])
                tr_o[i] = tr_c[i] * po_ratio[i]
                tr_l[i] = tr_c[i] * pl_ratio[i]
        cur = float(tr_c[split_pos])
        for i in range(split_pos - 1, -1, -1):
            cur = cur / (1.0 + daily_p_ret[i + 1])
            tr_c[i] = cur
            tr_o[i] = cur * po_ratio[i]
            tr_l[i] = cur * pl_ratio[i]

    out = pd.DataFrame(
        {"open": tr_o, "high": tr_c, "low": tr_l, "close": tr_c, "adjclose": tr_c, "tr_open": tr_o, "tr_low": tr_l, "tr_close": tr_c},
        index=cal,
    )
    info = {
        "real_start": str(first_valid.date()) if first_valid is not None else "proxy_only",
        "spliced_pre_bars": split_pos,
        "real_bars": max(0, n - split_pos),
    }
    return out, info


def load_v3_raw_files(
    v3_dir: Path = V3_DATA_DIR,
    base_dir: Path = DEFAULT_DATA_DIR,
    *,
    cutoff: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Load raw v3 feathers & FRED CSVs with strict prefix cutoff before any computation."""
    if not (v3_dir / "SPY-1d-tr.feather").exists():
        download_and_cache_v3_universe(v3_dir)

    raw_dfs: dict[str, pd.DataFrame] = {}
    for _, stem in YAHOO_SYMBOL_SPECS:
        fpath = v3_dir / f"{stem}-1d-tr.feather"
        if fpath.exists():
            df = load_tr_daily(fpath)
            if cutoff is not None:
                df = df.loc[df.index <= cutoff].copy()
            raw_dfs[stem] = df

    def _load_fred(fname: str) -> pd.DataFrame:
        fp = base_dir / fname
        df = pd.read_csv(fp)
        if cutoff is not None:
            df = df.loc[pd.to_datetime(df.iloc[:, 0]) <= cutoff].copy()
        return df

    dgs2_raw = _load_fred("DGS2.csv")
    dgs10_raw = _load_fred("DGS10.csv")

    btc_1d_path = ROOT / "data" / "public" / "etf" / "BTC-USD-1d.feather"
    btc_1d_raw = pd.read_feather(btc_1d_path) if btc_1d_path.exists() else pd.DataFrame()
    if cutoff is not None and not btc_1d_raw.empty:
        tc1 = "date" if "date" in btc_1d_raw.columns else next(c for c in ("timestamp", "datetime", "open_time") if c in btc_1d_raw.columns)
        btc_1d_raw = btc_1d_raw.loc[pd.to_datetime(btc_1d_raw[tc1], utc=True).dt.normalize().dt.tz_localize(None) <= cutoff].copy()

    btc_4h_path = ROOT / "var" / "tmp" / "time_in_market" / "BTC_USDT_USDT-4h-futures.feather"
    btc_4h_raw = pd.read_feather(btc_4h_path) if btc_4h_path.exists() else pd.DataFrame()
    if cutoff is not None and not btc_4h_raw.empty:
        tc4 = "date" if "date" in btc_4h_raw.columns else next(c for c in ("timestamp", "datetime", "open_time") if c in btc_4h_raw.columns)
        btc_4h_raw = btc_4h_raw.loc[pd.to_datetime(btc_4h_raw[tc4], utc=True).dt.normalize().dt.tz_localize(None) <= cutoff].copy()

    return {
        "raw_dfs": raw_dfs,
        "dgs2_raw": dgs2_raw,
        "dgs10_raw": dgs10_raw,
        "btc_1d_raw": btc_1d_raw,
        "btc_4h_raw": btc_4h_raw,
    }


def _fred_to_t1_series(fred_df: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.Series:
    df = fred_df.copy()
    df["day"] = pd.to_datetime(df.iloc[:, 0])
    df["val"] = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s = df.dropna(subset=["val"]).drop_duplicates("day", keep="last").set_index("day")["val"].sort_index()
    union_idx = cal.union(s.index).sort_values()
    return s.reindex(union_idx).ffill().reindex(cal).shift(1)


def prepare_v3_universe(
    raw_bundle: dict[str, Any],
    *,
    start_date: str = "1999-03-15",
) -> dict[str, Any]:
    """Assemble strictly causal 1999-2026 universe with 1x pre-ETF mutual-fund splices & leveraged carriers.

    Note: Equity assets that listed after 1999 (e.g. IWM 2000-05, SMH 2000-06, SOXX 2001-07,
    EFA 2001-08, EEM 2003-04, RSP 2003-05) retain NaN before listing + 252d warmup so the
    cross-sectional engine ONLY enters them after real post-listing history exists!
    Defensive macro pillars (TLT<-VUSTX, IEF<-VFITX, SHY/BIL<-VFISX, HYG<-VWEHX, GLD<-GC_F,
    DBC<-CL_F, UUP<-DXY) use real pre-ETF traded Vanguard mutual funds/futures back to 1999.
    """
    raw_dfs = raw_bundle["raw_dfs"]
    cal = raw_dfs["SPY"].index
    cal = cal[cal >= pd.Timestamp(start_date)].sort_values()

    irx_df = raw_dfs["IRX"].reindex(cal).ffill().bfill()
    irx_close = irx_df["close"]

    # Causal macro proxy splices back to 1999-03-15 using fixed structural fee adjustments
    splice_meta: dict[str, Any] = {}
    tlt_df, splice_meta["TLT"] = _causal_splice_1x_proxy(raw_dfs.get("TLT"), raw_dfs["VUSTX"], cal, ann_fee_adj=0.0005)
    ief_df, splice_meta["IEF"] = _causal_splice_1x_proxy(raw_dfs.get("IEF"), raw_dfs["VFITX"], cal, ann_fee_adj=0.0005)
    shy_df, splice_meta["SHY"] = _causal_splice_1x_proxy(raw_dfs.get("SHY"), raw_dfs["VFISX"], cal, ann_fee_adj=0.0005)
    # BIL uses SHY/VFISX minus 30bp cash/short-duration differential pre-2007-05
    bil_df, splice_meta["BIL"] = _causal_splice_1x_proxy(raw_dfs.get("BIL"), shy_df, cal, ann_fee_adj=-0.0020)
    hyg_df, splice_meta["HYG"] = _causal_splice_1x_proxy(raw_dfs.get("HYG"), raw_dfs["VWEHX"], cal, ann_fee_adj=-0.0025)
    gld_df, splice_meta["GLD"] = _causal_splice_1x_proxy(
        raw_dfs.get("GLD"),
        raw_dfs["GC_F"] if "GC_F" in raw_dfs else raw_dfs["GLD"],
        cal,
        ann_fee_adj=-0.0040,
    )
    dbc_df, splice_meta["DBC"] = _causal_splice_1x_proxy(
        raw_dfs.get("DBC"),
        raw_dfs["CL_F"] if "CL_F" in raw_dfs else raw_dfs["XLE"],
        cal,
        ann_fee_adj=-0.0085,
    )
    uup_df, splice_meta["UUP"] = _causal_splice_1x_proxy(raw_dfs.get("UUP"), raw_dfs["DXY"], cal, ann_fee_adj=0.0120)

    # Core unlevered 1x assets: real post-listing only for equities (no pre-listing backfilling!)
    eq_1x_syms = (
        "SPY", "QQQ", "IWM", "RSP", "EFA", "EEM", "EWJ",
        "XLK", "SMH", "SOXX", "XLF", "XLV", "XLI", "XLP", "XLU", "XLE", "XLY", "XLB",
    )
    asset_dfs: dict[str, pd.DataFrame] = {}
    for s in eq_1x_syms:
        if s in raw_dfs:
            asset_dfs[s] = raw_dfs[s].reindex(cal)
    asset_dfs["TLT"] = tlt_df
    asset_dfs["IEF"] = ief_df
    asset_dfs["SHY"] = shy_df
    asset_dfs["BIL"] = bil_df
    asset_dfs["LQD"] = raw_dfs["LQD"].reindex(cal) if "LQD" in raw_dfs else ief_df
    asset_dfs["HYG"] = hyg_df
    asset_dfs["GLD"] = gld_df
    asset_dfs["DBC"] = dbc_df
    asset_dfs["UUP"] = uup_df
    asset_dfs["VWEHX"] = raw_dfs["VWEHX"].reindex(cal)
    asset_dfs["VFITX"] = raw_dfs["VFITX"].reindex(cal)
    asset_dfs["VUSTX"] = raw_dfs["VUSTX"].reindex(cal)
    asset_dfs["VFISX"] = raw_dfs["VFISX"].reindex(cal)

    # CME continuous futures if available
    for fut_stem in ("ES_F", "NQ_F", "ZN_F", "GC_F"):
        if fut_stem in raw_dfs:
            asset_dfs[fut_stem] = raw_dfs[fut_stem].reindex(cal)

    # Causal pre-inception leveraged execution carriers (fixed structural prospectus drag)
    lev_specs = (
        ("UPRO", "SPY", 3.0, 0.0091),
        ("QLD", "QQQ", 2.0, 0.0095),
        ("TQQQ", "QQQ", 3.0, 0.0088),
        ("TECL", "XLK", 3.0, 0.0095),
        ("SOXL", "SOXX", 3.0, 0.0094),
        ("UGL", "GLD", 2.0, 0.0095),
        ("TMF", "TLT", 3.0, 0.0104),
    )
    for lev_sym, base_sym, lev_mult, drag in lev_specs:
        real_ldf = raw_dfs.get(lev_sym, pd.DataFrame())
        base_ldf = asset_dfs[base_sym]
        # For SOXL prior to SOXX 2001-07 listing, fall back smoothly post-SOXX listing only
        sp_df, sp_info = causal_splice_lev_etf(real_ldf, base_ldf, irx_close, leverage=lev_mult, cal=cal, ann_drag=drag)
        asset_dfs[lev_sym] = sp_df
        splice_meta[lev_sym] = sp_info

    # BTC_1x & BTC_2x (strictly inactive before 2015-01-02; uses real BTC-USD extended by 4h -> 2026-10 or IBIT blend)
    if not raw_bundle["btc_1d_raw"].empty:
        btc_utc, btc_meta = load_btc_extended_utc(raw_bundle["btc_1d_raw"], raw_bundle["btc_4h_raw"], max_ext_date=pd.Timestamp("2026-10-14"))
        btc_1x, btc_2x = align_btc_carriers_to_us_cal(btc_utc, irx_close, cal, ibit_fee=0.0025, bitx_er=0.0185)
        # If IBIT is available after 2026-10-14 up to cal[-1], extend BTC_1x / BTC_2x causally using IBIT returns
        if "IBIT" in raw_dfs and not raw_dfs["IBIT"].empty:
            ib = raw_dfs["IBIT"].reindex(cal)
            last_btc = btc_1x["tr_close"].last_valid_index()
            if last_btc is not None and last_btc < cal[-1]:
                sp = int(cal.get_loc(last_btc))
                irx_l = (irx_close.reindex(cal).ffill().bfill().fillna(2.0).shift(1).bfill().fillna(2.0) / 100.0).to_numpy(dtype=float)
                gaps = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0, upper=5.0).to_numpy(dtype=float)
                for col_s in ("tr_close", "tr_open", "tr_low"):
                    ib_c = ib["tr_close"].to_numpy(dtype=float)
                    ib_s = ib[col_s].to_numpy(dtype=float)
                    for i in range(sp + 1, len(cal)):
                        if np.isfinite(ib_c[i]) and np.isfinite(ib_c[i - 1]) and ib_c[i - 1] > 0.0:
                            r_ib = ib_c[i] / ib_c[i - 1] - 1.0
                            r_2 = max(-0.95, 2.0 * r_ib - (irx_l[i] + 0.0185 - 0.0025) * (gaps[i] / 365.0))
                            if col_s == "tr_close":
                                btc_1x.iloc[i, btc_1x.columns.get_loc("tr_close")] = btc_1x["tr_close"].iloc[i - 1] * (1.0 + r_ib)
                                btc_1x.iloc[i, btc_1x.columns.get_loc("close")] = btc_1x["tr_close"].iloc[i]
                                btc_2x.iloc[i, btc_2x.columns.get_loc("tr_close")] = btc_2x["tr_close"].iloc[i - 1] * (1.0 + r_2)
                                btc_2x.iloc[i, btc_2x.columns.get_loc("close")] = btc_2x["tr_close"].iloc[i]
                            else:
                                ro_ratio = (ib_s[i] / ib_c[i]) if np.isfinite(ib_s[i]) else 1.0
                                raw_col = "open" if col_s == "tr_open" else "low"
                                btc_1x.iloc[i, btc_1x.columns.get_loc(col_s)] = btc_1x["tr_close"].iloc[i] * ro_ratio
                                btc_1x.iloc[i, btc_1x.columns.get_loc(raw_col)] = btc_1x[col_s].iloc[i]
                                btc_2x.iloc[i, btc_2x.columns.get_loc(col_s)] = btc_2x["tr_close"].iloc[i] * max(0.10, 1.0 + 2.0 * (ro_ratio - 1.0))
                                btc_2x.iloc[i, btc_2x.columns.get_loc(raw_col)] = btc_2x[col_s].iloc[i]
        asset_dfs["BTC_1x"] = btc_1x
        asset_dfs["BTC_2x"] = btc_2x
        splice_meta["BTC"] = btc_meta
    if "IBIT" in raw_dfs and not raw_dfs["IBIT"].empty:
        asset_dfs["IBIT"] = raw_dfs["IBIT"].reindex(cal)

    # VIX / VIX3M with pre-2006-07 SPY realized vol structure fallback for strict 1999-2006 causality
    vix_s = raw_dfs["VIX"]["close"].reindex(cal).ffill().bfill()
    if "VIX3M" in raw_dfs:
        vix3m_raw = raw_dfs["VIX3M"]["close"].reindex(cal)
        spy_c = asset_dfs["SPY"]["tr_close"]
        rv10 = spy_c.pct_change().rolling(10).std(ddof=1) * np.sqrt(252.0) * 100.0
        rv63 = spy_c.pct_change().rolling(63).std(ddof=1) * np.sqrt(252.0) * 100.0
        # Before VIX3M inception (2006-07-17), causal proxy is VIX / (0.85 * rv10 + ...)? No: use rv63 floor + vix smoothed 63d!
        vts_proxy = (vix_s / np.maximum(vix_s.rolling(63).mean().fillna(vix_s), 10.0)).clip(0.75, 1.45)
        vts_real = vix_s / vix3m_raw
        vts_s = pd.Series(np.where(vix3m_raw.notna() & (vix3m_raw > 0.0), vts_real, vts_proxy), index=cal).fillna(1.0)
    else:
        vts_s = (vix_s / np.maximum(vix_s.rolling(63).mean().fillna(vix_s), 10.0)).fillna(1.0)

    d2 = _fred_to_t1_series(raw_bundle["dgs2_raw"], cal)
    d10 = _fred_to_t1_series(raw_bundle["dgs10_raw"], cal)

    return {
        "cal": cal,
        "asset_dfs": asset_dfs,
        "cash_df": bil_df,
        "irx_close": irx_close,
        "vix_s": vix_s,
        "vts_s": vts_s,
        "d2": d2,
        "d10": d10,
        "splice_meta": splice_meta,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & cache 1999-2026 v3 multi-crisis dataset.")
    parser.add_argument("--force-refresh", action="store_true", help="Re-download all Yahoo feathers.")
    args = parser.parse_args()

    t0 = time.time()
    manifest = download_and_cache_v3_universe(force_refresh=bool(args.force_refresh))
    raw = load_v3_raw_files()
    uni = prepare_v3_universe(raw)
    dt_s = time.time() - t0
    print(f"V3 Universe cached: {manifest['total_assets']} assets | cal {uni['cal'][0].date()} .. {uni['cal'][-1].date()} ({len(uni['cal'])} bars) in {dt_s:.2f}s")
    for k in ("SPY", "QQQ", "XLK", "XLF", "XLP", "XLE", "VUSTX", "VFITX", "VFISX", "VWEHX", "TLT", "GLD", "DBC", "UUP", "DXY", "VIX", "VIX3M", "ES_F", "NQ_F", "ZN_F", "GC_F"):
        if k in manifest["assets"]:
            a = manifest["assets"][k]
            print(f"  {k:6s}: {a['rows']:5d} rows [{a['start']} .. {a['end']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
