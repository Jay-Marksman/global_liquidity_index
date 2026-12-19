"""
Global Liquidity Index vs SPY & BTC  —  Streamlit App
=======================================================
Install:
    pip install streamlit pandas numpy yfinance plotly fredapi requests

Run:
    streamlit run gli2.py
"""

import csv
import io
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from fredapi import Fred
from plotly.subplots import make_subplots

st.set_page_config(page_title="Global Liquidity Index vs SPY & BTC", layout="wide")
st.title("Global Liquidity Index vs SPY & BTC")
st.markdown("**GLI** = FED − TGA − RRP + ECB + BOJ + BOC + RBA + BOE + SNB")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")
    FRED_API_KEY = st.text_input(
        "FRED API Key",
        type="password",
        help="Free key at https://fred.stlouisfed.org/docs/api/api_key.html",
    )
    START_DATE = st.date_input("Start Date", value=datetime(2015, 1, 1))
    GLI_MODE = st.radio(
        "GLI Aggregation Mode",
        options=["Common history only (inner join)", "Full available sum (annotated)"],
        index=0,
        help=(
            "Common history only excludes dates before all available series have data "
            "to avoid step jumps. Full available sum includes all available series on "
            "each date without filling missing series with zero."
        ),
    )
    if not FRED_API_KEY:
        st.warning("Enter your FRED API key to continue.")
        st.stop()

RESAMPLE = "W-FRI"
start_str = START_DATE.strftime("%Y-%m-%d")
end_str = datetime.today().strftime("%Y-%m-%d")
agg_mode = "common" if GLI_MODE.startswith("Common") else "full"

COMPONENT_ORDER = ("FED", "TGA", "RRP", "ECB", "BOJ", "BOC", "RBA", "BOE", "SNB")


# ── Index normalisation ────────────────────────────────────────────────────────
def to_datetime_index(s: pd.Series) -> pd.Series:
    """
    Guarantee a tz-naive DatetimeIndex.
    st.cache_data round-trips Series through Arrow/Parquet which can silently
    convert DatetimeIndex → int64 (nanoseconds). Fix it unconditionally here
    rather than only on cache-miss inside fetch_fred.
    """
    idx = s.index
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.to_datetime(idx, unit="ns", errors="coerce")
    elif idx.tz is not None:
        idx = idx.tz_localize(None)
    s = s.copy()
    s.index = idx
    return s


def safe_reindex(source: pd.Series, target: pd.Series) -> pd.Series:
    """Reindex source onto target's index with ffill, fixing dtypes first."""
    source = to_datetime_index(source)
    target = to_datetime_index(target)
    return source.reindex(target.index, method="ffill")


def resample(s: pd.Series) -> pd.Series:
    s = to_datetime_index(s)
    return s.resample(RESAMPLE).last().ffill()


# ── FRED fetch ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_fred(series_id: str, start: str, api_key: str) -> pd.Series:
    try:
        client = Fred(api_key=api_key)
        s = client.get_series(series_id, observation_start=start)
        return resample(s).rename(series_id)
    except Exception as e:
        st.warning(f"FRED `{series_id}` failed: {e}")
        return pd.Series(dtype=float, name=series_id)


def fx(fred_id: str, start: str, api_key: str) -> pd.Series:
    return fetch_fred(fred_id, start, api_key)


# ── Central bank fetchers ──────────────────────────────────────────────────────
@st.cache_data(ttl=86400, show_spinner=False)
def get_fed(start: str, api_key: str) -> pd.Series:
    return fetch_fred("WALCL", start, api_key)  # USD millions


@st.cache_data(ttl=86400, show_spinner=False)
def get_tga(start: str, api_key: str) -> pd.Series:
    return fetch_fred("WTREGEN", start, api_key)  # USD billions


@st.cache_data(ttl=86400, show_spinner=False)
def get_rrp(start: str, api_key: str) -> pd.Series:
    return fetch_fred("RRPONTSYD", start, api_key)  # USD billions


@st.cache_data(ttl=86400, show_spinner=False)
def get_ecb(start: str, api_key: str) -> pd.Series:
    """ECBASSETSW: EUR millions → USD billions."""
    ecb_eur = fetch_fred("ECBASSETSW", start, api_key)
    eur_usd = fx("DEXUSEU", start, api_key)
    return (safe_reindex(ecb_eur, eur_usd) * eur_usd / 1_000).rename("ECB")


@st.cache_data(ttl=86400, show_spinner=False)
def get_boj(start: str, api_key: str) -> pd.Series:
    """JPNASSETS: JPY trillions → USD billions."""
    boj_jpy_b = fetch_fred("JPNASSETS", start, api_key) * 1_000  # JPY trillions → billions
    jpy_per_usd = fx("DEXJPUS", start, api_key)
    return (safe_reindex(boj_jpy_b, jpy_per_usd) / jpy_per_usd).rename("BOJ")


@st.cache_data(ttl=86400, show_spinner=False)
def get_boe(start: str, api_key: str) -> pd.Series:
    """Bank of England weekly total assets."""
    try:
        from_dt = pd.to_datetime(start)
        to_dt = datetime.today()

        # Official CSV endpoint with dynamic date bounds
        url = (
            "https://www.bankofengland.co.uk/boeapps/database/fromshowcolumns.asp?"
            f"Travel=NIxAZxSUx&FromSeries=1&ToSeries=50&DAT=RNG"
            f"&FD={from_dt.day}&FM={from_dt.strftime('%b')}&FY={from_dt.year}"
            f"&TD={to_dt.day}&TM={to_dt.strftime('%b')}&TY={to_dt.year}"
            "&FNY=Y&CSVF=TT&html.x=66&html.y=26"
            "&SeriesCodes=RPWB55A,RPWB56A,RPWB59A,RPWB67A,RPWZ4TJ,RPWZ4TK,RPWZOQ4,"
            "RPWZ4TL,RPWZ4TM,RPWZOI7,RPWZ4TN&UsingCodes=Y&Filter=N&title=Bank%20of%20"
            "England%20Weekly%20Report&VPD=Y"
        )

        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        resp.raise_for_status()

        text = resp.text.strip()
        if text.startswith("<!DOCTYPE") or "<html" in text.lower():
            raise ValueError("Received HTML error page instead of CSV")

        df = pd.read_csv(io.StringIO(text), skiprows=1)
        df.columns = df.columns.str.strip()

        date_col = next(
            (c for c in df.columns if "date" in c.lower() or "period" in c.lower()),
            None,
        )
        asset_col = next(
            (
                c
                for c in df.columns
                if "total asset" in str(c).lower() and "liability" not in str(c).lower()
            ),
            None,
        )

        if not date_col or not asset_col:
            raise ValueError("Could not locate date or total assets column")

        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).set_index(date_col)
        assets = pd.to_numeric(
            df[asset_col].astype(str).str.replace(",", ""), errors="coerce"
        ).dropna()
        assets = resample(assets)

        gbp_usd = fx("DEXUSUK", start, api_key)
        return (safe_reindex(assets, gbp_usd) * gbp_usd / 1000).rename("BOE")

    except Exception as e:
        st.warning(f"BOE fetch failed: {e} → falling back to FRED UKASSETS")
        try:
            boe_gbp = fetch_fred("UKASSETS", start, api_key)
            gbp_usd = fx("DEXUSUK", start, api_key)
            return (safe_reindex(boe_gbp, gbp_usd) * gbp_usd / 1000).rename("BOE")
        except Exception as e2:
            st.warning(f"BOE FRED fallback also failed: {e2} (omitted)")
            return pd.Series(dtype=float, name="BOE")


@st.cache_data(ttl=86400, show_spinner=False)
def get_boc(start: str, api_key: str) -> pd.Series:
    """
    Bank of Canada total assets via Valet API group endpoint.
    Group: b2_weekly. Series V36610 = 'Total assets', CAD millions, weekly.
    Observation structure: [{"d": "YYYY-MM-DD", "V36610": {"v": "123456"}, ...}, ...]
    """
    try:
        url = (
            "https://www.bankofcanada.ca/valet/observations/group/b2_weekly/json"
            f"?start_date={start}"
        )
        data = requests.get(url, timeout=30).json()
        obs = data["observations"]
        dates = pd.to_datetime([o["d"] for o in obs])
        values = pd.to_numeric([o["V36610"]["v"] for o in obs], errors="coerce")
        assets_cad_m = pd.Series(values, index=dates).dropna()
        assets_cad_b = resample(assets_cad_m) / 1_000  # CAD millions → billions
        cad_per_usd = fx("DEXCAUS", start, api_key)
        return (safe_reindex(assets_cad_b, cad_per_usd) / cad_per_usd).rename("BOC")
    except Exception as e:
        st.warning(f"BOC Valet API failed: {e}")
        return pd.Series(dtype=float, name="BOC")


def parse_rba_a1_csv(text: str) -> pd.Series:
    """
    Parse RBA Table A1 CSV using csv.reader and header lookup for series ID
    'ARBAATAW', falling back to a column titled 'Total assets' if schema changes.
    """
    all_rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    series_row_idx = None
    value_col_idx = None

    # Primary lookup: locate series ID row containing ARBAATAW
    for i, row in enumerate(all_rows):
        cleaned = [cell.strip().upper() for cell in row]
        if "ARBAATAW" in cleaned:
            series_row_idx = i
            value_col_idx = cleaned.index("ARBAATAW")
            break

    # Fallback lookup: locate column title row containing "Total assets"
    if value_col_idx is None:
        for i, row in enumerate(all_rows):
            cleaned = [cell.strip().lower() for cell in row]
            match_idx = next(
                (j for j, cell in enumerate(cleaned) if cell == "total assets"),
                None,
            )
            if match_idx is not None:
                series_row_idx = i
                value_col_idx = match_idx
                break

    if value_col_idx is None or series_row_idx is None:
        raise ValueError(
            "RBA CSV schema changed: could not locate 'ARBAATAW' series ID or "
            "'Total assets' header column."
        )

    parsed_rows = []
    for row in all_rows[series_row_idx + 1 :]:
        if len(row) <= value_col_idx:
            continue
        raw_date = row[0].strip()
        raw_val = row[value_col_idx].strip().replace(",", "")
        if not raw_date or not raw_val:
            continue
        parsed_rows.append({"date": raw_date, "value": raw_val})

    if not parsed_rows:
        raise ValueError("RBA CSV contained no parseable data rows after header.")

    df = pd.DataFrame(parsed_rows)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "value"]).set_index("date")["value"]
    return df


@st.cache_data(ttl=86400, show_spinner=False)
def get_rba(start: str, api_key: str) -> pd.Series:
    """RBA total assets (ARBAATAW, AUD millions, weekly) from RBA Table A1 CSV."""
    try:
        url = "https://www.rba.gov.au/statistics/tables/csv/a1-data.csv"
        resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        raw_series = parse_rba_a1_csv(resp.text)
        assets_aud_m = resample(raw_series)
        assets_aud_m = assets_aud_m[assets_aud_m.index >= pd.to_datetime(start)]
        aud_usd = fx("DEXUSAL", start, api_key)
        return (safe_reindex(assets_aud_m, aud_usd) * aud_usd / 1_000).rename("RBA")
    except Exception as e:
        st.warning(f"RBA fetch failed: {e}")
        return pd.Series(dtype=float, name="RBA")


@st.cache_data(ttl=86400, show_spinner=False)
def get_snb(start: str, api_key: str) -> pd.Series:
    """
    SNB total assets via SNB data portal CSV API.
    Cube: snbbipo, D0 dimension, T0 = 'Total' assets side.
    Units: CHF millions, monthly.
    Falls back to FRED SNBFORCURPOS (foreign currency investments, ~95% of total).
    """
    try:
        from_date = start[:7]  # YYYY-MM
        url = (
            "https://data.snb.ch/api/cube/snbbipo/data/csv/en"
            f"?dimSel=D0(T0)&fromDate={from_date}"
        )
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        text = resp.text.lstrip("\ufeff")
        lines = text.splitlines()
        data_start = next(i for i, ln in enumerate(lines) if ln.startswith('"Date"'))
        df = pd.read_csv(
            io.StringIO("\n".join(lines[data_start:])),
            sep=";",
            quotechar='"',
        )
        df.columns = df.columns.str.strip().str.strip('"')
        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m", errors="coerce")
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
        df = df.dropna(subset=["Date", "Value"]).set_index("Date")["Value"]
        snb_chf_b = resample(df) / 1_000  # CHF millions → billions
        chf_per_usd = fx("DEXSZUS", start, api_key)
        return (safe_reindex(snb_chf_b, chf_per_usd) / chf_per_usd).rename("SNB")
    except Exception as e:
        st.warning(
            f"SNB primary API failed ({e}). Falling back to FRED SNBFORCURPOS proxy."
        )
        try:
            snb_chf_m = fetch_fred("SNBFORCURPOS", start, api_key)  # CHF millions
            chf_per_usd = fx("DEXSZUS", start, api_key)
            return (
                safe_reindex(snb_chf_m, chf_per_usd) / chf_per_usd / 1_000
            ).rename("SNB")
        except Exception as e2:
            st.warning(f"SNB FRED fallback also failed: {e2}")
            return pd.Series(dtype=float, name="SNB")


# ── GLI assembly ───────────────────────────────────────────────────────────────
def build_gli(
    components: dict[str, pd.Series],
    mode: str = "common",
    requested_start: str | None = None,
) -> tuple[pd.Series, dict[str, dict], list[str]]:
    """
    GLI = FED(USD B) - TGA - RRP + ECB + BOJ + BOC + RBA + BOE + SNB

    Returns (gli_series, coverage_dict, warnings_list).
    Never fills missing or late-starting series with 0.
    """
    req_dt = pd.to_datetime(requested_start) if requested_start else None
    coverage: dict[str, dict] = {}
    warnings: list[str] = []
    signed_cols: dict[str, pd.Series] = {}

    for key in COMPONENT_ORDER:
        raw = components.get(key, pd.Series(dtype=float))
        s = to_datetime_index(raw).dropna()
        if key == "FED":
            s = s * 0.001  # USD millions → billions

        first_dt = s.index.min() if not s.empty else None
        last_dt = s.index.max() if not s.empty else None
        n_obs = int(s.notna().sum())

        if s.empty:
            status = "Missing"
            warnings.append(f"`{key}` returned no observations and is excluded from GLI.")
        elif req_dt is not None and first_dt > req_dt + pd.Timedelta(days=14):
            status = f"Late start ({first_dt:%Y-%m-%d})"
            warnings.append(
                f"`{key}` starts on {first_dt:%Y-%m-%d} (after requested start {req_dt:%Y-%m-%d})."
            )
        else:
            status = "OK"

        coverage[key] = {
            "weeks": n_obs,
            "first_date": first_dt.strftime("%Y-%m-%d") if first_dt is not None else "—",
            "last_date": last_dt.strftime("%Y-%m-%d") if last_dt is not None else "—",
            "status": status,
        }

        if not s.empty:
            sign = -1.0 if key in ("TGA", "RRP") else 1.0
            signed_cols[key] = s * sign

    if not signed_cols:
        return pd.Series(dtype=float, name="GLI_USD_B"), coverage, warnings

    df = pd.DataFrame(signed_cols).sort_index()

    if mode == "common":
        common_df = df.dropna(how="any")
        gli = common_df.sum(axis=1)
        if not common_df.empty and not df.empty:
            common_start = common_df.index.min()
            if common_start > df.index.min():
                warnings.append(
                    f"Common-history mode starts on {common_start:%Y-%m-%d} "
                    "(first date with all available series present)."
                )
    else:
        # Sum only non-null series present on each date without silently injecting 0
        gli = df.sum(axis=1, min_count=1)
        if any(info["status"].startswith("Late start") for info in coverage.values()):
            warnings.append(
                "Full available sum mode includes late-starting series only from their "
                "first observation onward; step changes may appear at start dates."
            )

    return gli.rename("GLI_USD_B"), coverage, warnings


# ── Market data ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def get_market(start: str, end: str) -> pd.DataFrame:
    raw = yf.download(["SPY", "BTC-USD"], start=start, end=end, progress=False)
    return raw["Close"].resample(RESAMPLE).last().ffill()


# ── Chart ──────────────────────────────────────────────────────────────────────
def plot_gli(
    gli: pd.Series,
    market: pd.DataFrame,
    mode_label: str = "",
) -> go.Figure | None:
    df = pd.concat([gli, market], axis=1).sort_index().dropna(how="all")
    if df.empty:
        st.error("No data to plot.")
        return None

    palette = {"GLI_USD_B": "#3266ad", "SPY": "#1D9E75", "BTC-USD": "#D85A30"}
    base_labels = {
        "GLI_USD_B": "Global Liquidity Index",
        "SPY": "SPY",
        "BTC-USD": "BTC/USD",
    }

    present_cols = [
        c for c in ["GLI_USD_B", "SPY", "BTC-USD"] if c in df.columns and df[c].notna().any()
    ]
    if not present_cols:
        st.error("No valid series to plot.")
        return None

    # Prefer the first valid common non-zero date across all present series
    common_valid = df[present_cols].replace(0, np.nan).dropna(how="any")
    trace_labels = dict(base_labels)

    if not common_valid.empty:
        base_date = common_valid.index[0]
        base = common_valid.iloc[0]
        idx = df[present_cols].div(base) * 100
        idx_title = f"Indexed performance ({base_date:%Y-%m-%d} = 100)"
        y_axis_title = f"Indexed ({base_date:%Y-%m-%d} = 100)"
    else:
        # Fallback: re-base each series on its own first valid non-zero date
        idx = pd.DataFrame(index=df.index)
        for col in present_cols:
            valid = df[col].replace(0, np.nan).dropna()
            if valid.empty:
                continue
            first_dt = valid.index[0]
            idx[col] = df[col] / valid.iloc[0] * 100
            trace_labels[col] = f"{base_labels[col]} (base {first_dt:%Y-%m-%d})"
        idx_title = "Indexed performance (series-specific base = 100)"
        y_axis_title = "Indexed (base = 100)"

    raw_title = "GLI (USD trillions)"
    if mode_label:
        raw_title = f"GLI (USD trillions) — {mode_label}"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.04,
        subplot_titles=(idx_title, raw_title),
    )

    for col in present_cols:
        if col not in idx.columns or idx[col].isna().all():
            continue
        fig.add_trace(
            go.Scatter(
                x=idx.index,
                y=idx[col].round(1),
                name=trace_labels[col],
                mode="lines",
                line=dict(color=palette[col], width=2.5 if col == "GLI_USD_B" else 1.5),
            ),
            row=1,
            col=1,
        )

    if "GLI_USD_B" in df.columns and df["GLI_USD_B"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=(df["GLI_USD_B"] / 1_000).round(2),
                name="GLI (raw)",
                mode="lines",
                line=dict(color="#3266ad", width=1.5),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        title="Global Liquidity Index vs SPY & BTC",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=750,
    )
    fig.update_yaxes(title_text=y_axis_title, row=1, col=1)
    fig.update_yaxes(title_text="USD Trillions", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    return fig


# ── Main ───────────────────────────────────────────────────────────────────────
with st.status("Loading data...", expanded=True) as status:
    components: dict[str, pd.Series] = {}
    steps = [
        ("FED (FRED WALCL)", "FED", lambda: get_fed(start_str, FRED_API_KEY)),
        ("TGA (FRED WTREGEN)", "TGA", lambda: get_tga(start_str, FRED_API_KEY)),
        ("RRP (FRED RRPONTSYD)", "RRP", lambda: get_rrp(start_str, FRED_API_KEY)),
        ("ECB (FRED ECBASSETSW / DEXUSEU)", "ECB", lambda: get_ecb(start_str, FRED_API_KEY)),
        ("BOJ (FRED JPNASSETS / DEXJPUS)", "BOJ", lambda: get_boj(start_str, FRED_API_KEY)),
        ("BOE (RPWB55A… / UKASSETS fallback)", "BOE", lambda: get_boe(start_str, FRED_API_KEY)),
        ("BOC (Valet b2_weekly / V36610)", "BOC", lambda: get_boc(start_str, FRED_API_KEY)),
        ("RBA (a1-data.csv / ARBAATAW)", "RBA", lambda: get_rba(start_str, FRED_API_KEY)),
        ("SNB (snbbipo / SNBFORCURPOS fallback)", "SNB", lambda: get_snb(start_str, FRED_API_KEY)),
    ]
    for label, key, fn in steps:
        st.write(f"Fetching {label}...")
        components[key] = fn()

    st.write("Building GLI...")
    gli, coverage, coverage_warnings = build_gli(
        components,
        mode=agg_mode,
        requested_start=start_str,
    )

    st.write("Fetching SPY & BTC-USD...")
    market = get_market(start_str, end_str)

    status.update(label="Done.", state="complete", expanded=False)

for msg in coverage_warnings:
    st.warning(msg)

fig = plot_gli(gli, market, mode_label=GLI_MODE)
if fig:
    st.plotly_chart(fig, use_container_width=True)

# ── Coverage summary & raw data ────────────────────────────────────────────────
with st.expander("Coverage summary"):
    cov_df = pd.DataFrame.from_dict(coverage, orient="index")
    gli_valid = gli.dropna()
    cov_df.loc["GLI"] = {
        "weeks": int(gli_valid.notna().sum()),
        "first_date": gli_valid.index.min().strftime("%Y-%m-%d") if not gli_valid.empty else "—",
        "last_date": gli_valid.index.max().strftime("%Y-%m-%d") if not gli_valid.empty else "—",
        "status": agg_mode,
    }
    st.dataframe(cov_df, use_container_width=True)

if st.checkbox("Show raw data"):
    combined = pd.concat([gli, market], axis=1).dropna(how="all")
    st.dataframe(combined.style.format("{:,.2f}"))

st.caption(
    "Coverage: FED · ECB · BOJ · BOC · RBA · BOE · SNB | "
    "Missing: PBC · RBI · CBR · BCB · BOK · RBNZ · Riksbank · BNM"
)
