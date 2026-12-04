from __future__ import annotations

import math
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "freshcart.sqlite"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(
    page_title="FreshCart Demand Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, theme-adaptive styling for clean retail analytics cards & spacing
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.3rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 12px;
            padding: 14px 16px;
            background: rgba(15, 118, 110, 0.03);
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.84rem;
            font-weight: 600;
            opacity: 0.85;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem;
            font-weight: 700;
        }
        .filter-banner {
            border: 1px solid rgba(15, 118, 110, 0.25);
            background: rgba(15, 118, 110, 0.06);
            border-radius: 10px;
            padding: 8px 14px;
            font-size: 0.88rem;
            margin-bottom: 0.9rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.25);
            padding-bottom: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 8px 14px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

PALETTE = {
    "primary": "#0F766E",
    "secondary": "#16A34A",
    "accent": "#D97706",
    "coral": "#DC2626",
    "slate": "#475569",
    "blue": "#0284C7",
}
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SERVICE_Z_MAP = {
    "90%": 1.282,
    "95%": 1.645,
    "98%": 2.054,
    "99%": 2.326,
}


def format_inr(amount: float) -> str:
    """Format Indian Rupee amounts compactly (Cr / L / K)."""
    if amount >= 1e7:
        return f"₹{amount / 1e7:,.2f} Cr"
    if amount >= 1e5:
        return f"₹{amount / 1e5:,.2f} L"
    if amount >= 1e3:
        return f"₹{amount / 1e3:,.1f} K"
    return f"₹{amount:,.0f}"


def get_db_mtime() -> float:
    return DB.stat().st_mtime if DB.exists() else 0.0


@st.cache_data(show_spinner="Loading FreshCart retail data...")
def load_core_data(_mtime: float) -> dict[str, pd.DataFrame]:
    with sqlite3.connect(DB) as con:
        sales = pd.read_sql("SELECT * FROM sales_daily", con, parse_dates=["date"])
        stores = pd.read_sql("SELECT * FROM stores", con)
        products = pd.read_sql("SELECT * FROM products", con)
        festivals = pd.read_sql("SELECT * FROM festivals", con, parse_dates=["date"])
        weather = pd.read_sql("SELECT * FROM weather_daily", con, parse_dates=["date"])
        promotions = pd.read_sql("SELECT * FROM promotions", con, parse_dates=["date"])

    sales["revenue"] = sales["units_sold"] * sales["selling_price"]
    enriched = sales.merge(
        stores[["store_id", "city", "format", "area_sqft"]],
        on="store_id",
        how="left",
    ).merge(
        products[["sku_id", "sku_name", "category", "mrp", "shelf_life_days", "perishable"]],
        on="sku_id",
        how="left",
    )
    enriched["perishable_label"] = np.where(
        enriched["perishable"] == 1, "Perishable", "Non-perishable"
    )
    for col in ["store_id", "sku_id", "city", "format", "category", "perishable_label"]:
        enriched[col] = enriched[col].astype("category")

    return {
        "sales": enriched,
        "stores": stores,
        "products": products,
        "festivals": festivals,
        "weather": weather,
        "promotions": promotions,
    }


@st.cache_data(show_spinner=False)
def load_pipeline_outputs(_mtime: float) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(DB) as con:
        existing = set(
            pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", con)["name"].tolist()
        )
        if "forecasts" in existing:
            out["forecasts"] = pd.read_sql(
                "SELECT * FROM forecasts", con, parse_dates=["target_date"]
            )
        else:
            out["forecasts"] = pd.DataFrame()

        if "order_recommendations" in existing:
            out["orders"] = pd.read_sql(
                "SELECT * FROM order_recommendations", con, parse_dates=["target_date"]
            )
        else:
            out["orders"] = pd.DataFrame()

        if "model_metrics" in existing:
            out["metrics"] = pd.read_sql("SELECT * FROM model_metrics", con)
        else:
            out["metrics"] = pd.DataFrame()

        if "data_quality_audit" in existing:
            out["audit"] = pd.read_sql("SELECT * FROM data_quality_audit", con)
        else:
            out["audit"] = pd.DataFrame()
    return out


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified" if fig.data and fig.data[0].type == "scatter" else "closest",
    )
    return fig


def run_full_pipeline_ui() -> None:
    import pipeline  # local src/pipeline.py

    with st.spinner("Running data cleaning, model evaluation, and 28-day forecast generation..."):
        pipeline.to_sqlite()
        pipeline.train_model()
        pipeline.generate_forecasts()
    st.cache_data.clear()


# --- Dataset upload helpers ----------------------------------------------------
UPLOAD_CONFIG = {
    "Sales (historical or monthly actuals)": {
        "table": "sales_daily",
        "columns": ["date", "store_id", "sku_id", "units_sold", "selling_price",
                    "on_promo", "discount_pct", "closing_stock"],
        "keys": ["date", "store_id", "sku_id"],
    },
    "Stores": {
        "table": "stores",
        "columns": ["store_id", "city", "format", "area_sqft", "opened_on"],
        "keys": ["store_id"],
    },
    "Products": {
        "table": "products",
        "columns": ["sku_id", "sku_name", "category", "mrp",
                    "shelf_life_days", "perishable"],
        "keys": ["sku_id"],
    },
    "Weather": {
        "table": "weather_daily",
        "columns": ["date", "city", "rainfall_mm", "max_temp_c"],
        "keys": ["date", "city"],
    },
    "Festivals": {
        "table": "festivals",
        "columns": ["date", "festival"],
        "keys": ["date"],
    },
    "Promotions": {
        "table": "promotions",
        "columns": ["date", "store_id", "sku_id", "discount_pct"],
        "keys": ["date", "store_id", "sku_id"],
    },
}


def prepare_uploaded_dataset(dataset_name: str, uploaded_df: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded CSV against the columns used by this application."""
    config = UPLOAD_CONFIG[dataset_name]
    required = config["columns"]
    missing = [column for column in required if column not in uploaded_df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    frame = uploaded_df[required].copy()
    if frame.empty:
        raise ValueError("The uploaded CSV contains no data rows.")

    if "date" in frame.columns:
        parsed_dates = pd.to_datetime(frame["date"], errors="coerce")
        if parsed_dates.isna().any():
            raise ValueError("The date column contains blank or invalid dates.")
        frame["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    if "opened_on" in frame.columns:
        parsed_dates = pd.to_datetime(frame["opened_on"], errors="coerce")
        invalid = frame["opened_on"].notna() & parsed_dates.isna()
        if invalid.any():
            raise ValueError("The opened_on column contains invalid dates.")
        frame["opened_on"] = parsed_dates.dt.strftime("%Y-%m-%d")

    for key in config["keys"]:
        if frame[key].isna().any() or (frame[key].astype(str).str.strip() == "").any():
            raise ValueError(f"The key column '{key}' contains blank values.")

    numeric_columns = {
        "units_sold", "selling_price", "on_promo", "discount_pct",
        "closing_stock", "area_sqft", "mrp", "shelf_life_days",
        "perishable", "rainfall_mm", "max_temp_c",
    }
    for column in numeric_columns.intersection(frame.columns):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if "units_sold" in frame.columns:
        if frame["units_sold"].isna().any():
            raise ValueError("units_sold contains blank or non-numeric values.")
        if (frame["units_sold"] < 0).any():
            raise ValueError(
                "Negative units_sold values were found. Please review/correct them "
                "before importing this batch."
            )
    if "selling_price" in frame.columns:
        if frame["selling_price"].isna().any() or (frame["selling_price"] < 0).any():
            raise ValueError("selling_price must contain valid, non-negative numbers.")
    if "discount_pct" in frame.columns:
        if ((frame["discount_pct"].dropna() < 0) |
                (frame["discount_pct"].dropna() > 1)).any():
            raise ValueError("discount_pct must be between 0 and 1 (for example, 0.15 for 15%).")

    before = len(frame)
    frame = frame.drop_duplicates(config["keys"], keep="last")
    frame.attrs["duplicates_removed"] = before - len(frame)
    return frame


def save_uploaded_dataset(dataset_name: str, frame: pd.DataFrame) -> int:
    """Insert or update uploaded records without replacing the SQLite table."""
    config = UPLOAD_CONFIG[dataset_name]
    table = config["table"]
    columns = config["columns"]
    placeholders = ", ".join(["?"] * len(columns))
    column_sql = ", ".join([f'"{column}"' for column in columns])
    sql = (
        f'INSERT OR REPLACE INTO "{table}" ({column_sql}) '
        f"VALUES ({placeholders})"
    )

    records = []
    for row in frame[columns].itertuples(index=False, name=None):
        records.append(tuple(None if pd.isna(value) else value for value in row))

    with sqlite3.connect(DB) as con:
        con.executemany(sql, records)
    return len(records)


def _record_upload_history(filename: str, target_table: str, row_count: int, source_type: str) -> None:
    """Persist an audit entry in SQLite upload_history."""
    with sqlite3.connect(DB) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS upload_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uploaded_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                source_type TEXT NOT NULL,
                target_table TEXT NOT NULL,
                row_count INTEGER NOT NULL
            )
            """
        )
        con.execute(
            "INSERT INTO upload_history (uploaded_at, filename, source_type, target_table, row_count) "
            "VALUES (datetime('now', 'localtime'), ?, ?, ?, ?)",
            (filename, source_type, target_table, int(row_count)),
        )


def list_sqlite_tables(db_path: Path = DB) -> pd.DataFrame:
    """Return all user tables and their row counts in a SQLite database."""
    with sqlite3.connect(db_path) as con:
        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            con,
        )["name"].tolist()
        rows = []
        for tbl in tables:
            cnt = pd.read_sql_query(f'SELECT COUNT(*) AS row_count FROM "{tbl}"', con).iloc[0]["row_count"]
            rows.append({"SQLite table": tbl, "Records": int(cnt)})
    return pd.DataFrame(rows)


def inspect_sqlite_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Validate uploaded SQLite bytes and summarize tables."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        with sqlite3.connect(tmp_path) as con:
            check = con.execute("PRAGMA quick_check").fetchone()
            if not check or check[0] != "ok":
                raise ValueError(f"SQLite integrity check failed: {check}")
        summary = list_sqlite_tables(tmp_path)
        if summary.empty:
            raise ValueError("Uploaded SQLite file contains no tables.")
        return summary
    finally:
        tmp_path.unlink(missing_ok=True)


def replace_sqlite_database(raw_bytes: bytes, filename: str) -> None:
    """Back up current database and replace it with validated uploaded SQLite bytes."""
    import shutil

    inspect_sqlite_bytes(raw_bytes)
    DB.parent.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        shutil.copy2(DB, DB.with_suffix(".sqlite.bak"))
    DB.write_bytes(raw_bytes)
    _record_upload_history(filename, "FULL_DATABASE", 0, "sqlite")


# --- Header ---
st.title("🛒 FreshCart | Demand & Inventory Intelligence")
st.caption("Multi-store demand analytics, 28-day forecasting & replenishment planner · Tamil Nadu")

if not DB.exists():
    st.warning("SQLite database not found. Initialize the pipeline to load data, train models, and generate forecasts.")
    if st.button("🚀 Initialize Database, Train Models & Generate Forecasts", type="primary"):
        run_full_pipeline_ui()
        st.rerun()
    st.stop()

mtime = get_db_mtime()
core = load_core_data(mtime)
ops = load_pipeline_outputs(mtime)

sales_all = core["sales"]
stores_df = core["stores"]
products_df = core["products"]
festivals_df = core["festivals"]
weather_df = core["weather"]
promotions_df = core["promotions"]

forecasts_df = ops["forecasts"]
orders_df = ops["orders"]
metrics_df = ops["metrics"]
audit_df = ops["audit"]

min_date = sales_all["date"].min().date()
max_date = sales_all["date"].max().date()

# --- Sidebar Filters & Status ---
def reset_filters() -> None:
    st.session_state["f_city"] = "All"
    st.session_state["f_store"] = "All"
    st.session_state["f_category"] = "All"
    st.session_state["f_perish"] = "All"
    st.session_state["f_preset"] = "All History"
    st.session_state["f_dates"] = (min_date, max_date)


def on_preset_change() -> None:
    preset = st.session_state.get("f_preset", "All History")
    if preset == "All History":
        st.session_state["f_dates"] = (min_date, max_date)
    elif preset == "Last 30 Days":
        st.session_state["f_dates"] = (max(min_date, (pd.Timestamp(max_date) - pd.Timedelta(days=29)).date()), max_date)
    elif preset == "Last 90 Days":
        st.session_state["f_dates"] = (max(min_date, (pd.Timestamp(max_date) - pd.Timedelta(days=89)).date()), max_date)
    elif preset == "2025 YTD":
        st.session_state["f_dates"] = (max(min_date, pd.Timestamp("2025-01-01").date()), max_date)


def on_date_change() -> None:
    st.session_state["f_preset"] = "Custom"


st.session_state.setdefault("f_dates", (min_date, max_date))

with st.sidebar:
    st.markdown("## Filters")
    st.button("↺ Reset all filters", on_click=reset_filters, width="stretch")

    city_options = ["All"] + sorted(stores_df["city"].dropna().unique().tolist())
    sel_city = st.selectbox("City", city_options, key="f_city")

    store_pool = stores_df if sel_city == "All" else stores_df[stores_df["city"] == sel_city]
    store_labels = {
        row.store_id: f"{row.store_id} · {row.city} ({row.format})"
        for row in store_pool.itertuples()
    }
    store_options = ["All"] + list(store_labels.keys())
    if st.session_state.get("f_store") not in store_options:
        st.session_state["f_store"] = "All"
    sel_store = st.selectbox(
        "Store",
        store_options,
        format_func=lambda x: "All stores" if x == "All" else store_labels.get(x, x),
        key="f_store",
    )

    cat_options = ["All"] + sorted(products_df["category"].dropna().unique().tolist())
    sel_cat = st.selectbox("Category", cat_options, key="f_category")

    sel_perish = st.radio(
        "Product Type",
        ["All", "Perishable", "Non-perishable"],
        horizontal=True,
        key="f_perish",
    )

    st.selectbox(
        "Quick Date Window",
        ["All History", "Last 30 Days", "Last 90 Days", "2025 YTD", "Custom"],
        key="f_preset",
        on_change=on_preset_change,
    )

    date_range = st.date_input(
        "Date Range",
        min_value=min_date,
        max_value=max_date,
        key="f_dates",
        on_change=on_date_change,
    )

    st.divider()
    st.markdown("### Pipeline Status")
    st.success(f"Historical data: {len(sales_all):,} rows ({min_date} → {max_date})")

    if not metrics_df.empty and "is_champion" in metrics_df.columns:
        champ_rows = metrics_df[metrics_df["is_champion"] == 1]
        if not champ_rows.empty:
            champ_name = champ_rows.iloc[0]["model"]
            latest_wape = champ_rows.iloc[-1]["holdout_wape_pct"]
            st.info(f"Champion: **{champ_name}** (Holdout WAPE: **{latest_wape:.1f}%**)")
    else:
        st.warning("Model benchmarks not generated yet.")

    if not forecasts_df.empty:
        f_min = forecasts_df["target_date"].min().date()
        f_max = forecasts_df["target_date"].max().date()
        st.success(f"Forecasts ready: {f_min} → {f_max}")
    else:
        st.warning("28-day forecasts not generated yet.")

    if st.button("⚡ Re-run Train & Forecast", width="stretch"):
        import pipeline

        with st.spinner("Retraining models and regenerating 28-day forecasts..."):
            pipeline.train_model()
            pipeline.generate_forecasts()
        st.cache_data.clear()
        st.rerun()

# --- Apply Global Filters ---
mask = pd.Series(True, index=sales_all.index)
if sel_city != "All":
    mask &= sales_all["city"] == sel_city
if sel_store != "All":
    mask &= sales_all["store_id"] == sel_store
if sel_cat != "All":
    mask &= sales_all["category"] == sel_cat
if sel_perish != "All":
    mask &= sales_all["perishable_label"] == sel_perish

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    mask &= sales_all["date"].between(d_start, d_end)
else:
    d_start, d_end = pd.Timestamp(min_date), pd.Timestamp(max_date)

df = sales_all[mask]

store_label_txt = "All Stores" if sel_store == "All" else store_labels.get(sel_store, sel_store)
st.markdown(
    f"<div class='filter-banner'>"
    f"<strong>Active Slice:</strong> {sel_city} &nbsp;·&nbsp; {store_label_txt} &nbsp;·&nbsp; "
    f"{sel_cat} &nbsp;·&nbsp; {sel_perish} &nbsp;·&nbsp; "
    f"<strong>{d_start.strftime('%d %b %Y')} → {d_end.strftime('%d %b %Y')}</strong> "
    f"({len(df):,} rows)"
    f"</div>",
    unsafe_allow_html=True,
)

if df.empty:
    st.info("No historical sales match the current filter combination. Use **Reset all filters** in the sidebar.")
    st.stop()

# --- Top KPI Strip ---
total_units = float(df["units_sold"].sum())
total_rev = float(df["revenue"].sum())
n_stores = int(df["store_id"].nunique())
n_skus = int(df["sku_id"].nunique())
n_days = max(int(df["date"].nunique()), 1)

promo_units = float(df.loc[df["on_promo"] == 1, "units_sold"].sum())
promo_share = (promo_units / total_units * 100.0) if total_units > 0 else 0.0

stock_tracked = df["closing_stock"].notna()
stockout_rate = (
    float((df.loc[stock_tracked, "closing_stock"] == 0).mean() * 100.0)
    if stock_tracked.any()
    else 0.0
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Total Units Sold",
    f"{total_units:,.0f}",
    delta=f"{total_units / n_days:,.0f} / day",
    help="Sum of cleaned units_sold across the active filters.",
)
k2.metric(
    "Estimated Revenue",
    format_inr(total_rev),
    delta=f"Avg ₹{total_rev / max(total_units, 1):,.1f} / unit",
    help="Sum of units_sold × selling_price.",
)
k3.metric(
    "Active Coverage",
    f"{n_stores} stores · {n_skus} SKUs",
    delta=f"{n_days:,} observed days",
)
k4.metric(
    "Promo Volume Share",
    f"{promo_share:.1f}%",
    delta=f"{promo_units:,.0f} promo units",
    help="Percentage of units sold while on promotion.",
)
k5.metric(
    "Stockout Observation Rate",
    f"{stockout_rate:.1f}%",
    delta=f"{int(stock_tracked.sum()):,} stock-tracked rows",
    delta_color="off",
    help="Share of stock-tracked rows ending with 0 closing_stock (demand may be censored).",
)

# --- Helper for filtering future tables (forecasts / orders / promos) ---
def filter_future_by_sidebar(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    m = frame.merge(
        stores_df[["store_id", "city", "format"]], on="store_id", how="left"
    ).merge(
        products_df[["sku_id", "sku_name", "category", "mrp", "shelf_life_days", "perishable"]],
        on="sku_id",
        how="left",
    )
    m["perishable_label"] = np.where(m["perishable"] == 1, "Perishable", "Non-perishable")
    if sel_city != "All":
        m = m[m["city"] == sel_city]
    if sel_store != "All":
        m = m[m["store_id"] == sel_store]
    if sel_cat != "All":
        m = m[m["category"] == sel_cat]
    if sel_perish != "All":
        m = m[m["perishable_label"] == sel_perish]
    return m


# --- Main Navigation Tabs ---
tab_overview, tab_uploads, tab_stores, tab_drivers, tab_forecast, tab_inventory, tab_models, tab_explorer = st.tabs(
    [
        "📊 Overview",
        "🗄️ Database & Uploads",
        "🏬 Stores & SKUs",
        "🎉 Drivers",
        "📈 Forecast",
        "📦 Inventory",
        "🤖 Models",
        "🔍 Explorer",
    ]
)

# ==============================================================================
# TAB 1: EXECUTIVE OVERVIEW
# ==============================================================================
with tab_overview:
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.2, 1.2, 1.4])
    granularity = ctrl1.radio("Time Granularity", ["Daily", "Weekly", "Monthly"], horizontal=True)
    metric_choice = ctrl2.radio("Metric", ["Units Sold", "Revenue (₹)"], horizontal=True)
    show_ma = ctrl3.checkbox("Show 7-period moving avg", value=True)
    show_fest_markers = ctrl4.checkbox("Highlight major festivals", value=True)

    y_col = "units_sold" if metric_choice == "Units Sold" else "revenue"
    ts = df[["date", y_col]].copy()
    if granularity == "Weekly":
        ts["period"] = ts["date"].dt.to_period("W-MON").dt.start_time
    elif granularity == "Monthly":
        ts["period"] = ts["date"].dt.to_period("M").dt.start_time
    else:
        ts["period"] = ts["date"]

    agg_ts = ts.groupby("period", as_index=False)[y_col].sum().sort_values("period")
    fig_ts = go.Figure()
    fig_ts.add_trace(
        go.Scatter(
            x=agg_ts["period"],
            y=agg_ts[y_col],
            mode="lines",
            name=metric_choice,
            line=dict(color=PALETTE["primary"], width=2),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.10)",
        )
    )
    if show_ma and len(agg_ts) >= 3:
        agg_ts["ma"] = agg_ts[y_col].rolling(7, min_periods=1).mean()
        fig_ts.add_trace(
            go.Scatter(
                x=agg_ts["period"],
                y=agg_ts["ma"],
                mode="lines",
                name="7-period MA",
                line=dict(color=PALETTE["accent"], width=2.2, dash="dot"),
            )
        )
    if show_fest_markers and granularity == "Daily":
        fest_in_range = festivals_df[festivals_df["date"].between(d_start, d_end)]
        fest_pts = fest_in_range.merge(agg_ts, left_on="date", right_on="period", how="inner")
        if not fest_pts.empty:
            fig_ts.add_trace(
                go.Scatter(
                    x=fest_pts["date"],
                    y=fest_pts[y_col],
                    mode="markers+text",
                    name="Festival",
                    text=fest_pts["festival"],
                    textposition="top center",
                    marker=dict(color=PALETTE["coral"], size=8, symbol="diamond"),
                )
            )
    fig_ts.update_layout(title=f"{granularity} {metric_choice} Trend", xaxis_title="", yaxis_title=metric_choice)
    st.plotly_chart(style_fig(fig_ts, height=390), width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        wk = (
            df.assign(dow=df["date"].dt.dayofweek)
            .groupby("dow", as_index=False)[y_col]
            .mean()
            .sort_values("dow")
        )
        wk["weekday"] = wk["dow"].map(lambda i: WEEKDAY_NAMES[int(i)])
        wk["day_type"] = np.where(wk["dow"] >= 5, "Weekend", "Weekday")
        fig_wk = px.bar(
            wk,
            x="weekday",
            y=y_col,
            color="day_type",
            color_discrete_map={"Weekday": PALETTE["primary"], "Weekend": PALETTE["accent"]},
            title=f"Average {metric_choice} per Store-SKU Row by Day of Week",
        )
        fig_wk.update_layout(xaxis_title="", yaxis_title=f"Avg {metric_choice}")
        st.plotly_chart(style_fig(fig_wk, height=350), width="stretch")

    with c_right:
        cat_mix = (
            df.groupby(["category", "perishable_label"], observed=True, as_index=False)[y_col]
            .sum()
            .sort_values(y_col, ascending=True)
        )
        fig_cat = px.bar(
            cat_mix,
            x=y_col,
            y="category",
            color="perishable_label",
            orientation="h",
            color_discrete_map={"Perishable": PALETTE["secondary"], "Non-perishable": PALETTE["blue"]},
            title=f"Category Breakdown ({metric_choice})",
        )
        fig_cat.update_layout(xaxis_title=metric_choice, yaxis_title="")
        st.plotly_chart(style_fig(fig_cat, height=350), width="stretch")

# ==============================================================================
# TAB 2: STORES & PRODUCTS
# ==============================================================================
with tab_stores:
    col_a, col_b = st.columns([1.15, 1.0])
    with col_a:
        ctrl_top1, ctrl_top2, ctrl_top3 = st.columns(3)
        top_n = ctrl_top1.slider("Number of SKUs", min_value=5, max_value=30, value=15, step=5)
        rank_dir = ctrl_top2.radio("Rank", ["Top Performers", "Lowest Volume"], horizontal=True)
        sku_metric = ctrl_top3.radio("Sort by", ["units_sold", "revenue"], format_func=lambda x: "Units" if x == "units_sold" else "Revenue (₹)", horizontal=True)

        prod_agg = (
            df.groupby(["sku_name", "category"], observed=True, as_index=False)
            .agg(units_sold=("units_sold", "sum"), revenue=("revenue", "sum"))
        )
        if rank_dir == "Top Performers":
            prod_slice = prod_agg.nlargest(top_n, sku_metric).sort_values(sku_metric, ascending=True)
        else:
            prod_slice = prod_agg.nsmallest(top_n, sku_metric).sort_values(sku_metric, ascending=False)

        fig_prod = px.bar(
            prod_slice,
            x=sku_metric,
            y="sku_name",
            color="category",
            orientation="h",
            title=f"{rank_dir}: {top_n} Products",
        )
        fig_prod.update_layout(yaxis_title="", xaxis_title="Units Sold" if sku_metric == "units_sold" else "Revenue (₹)")
        st.plotly_chart(style_fig(fig_prod, height=440), width="stretch")

    with col_b:
        store_agg = (
            df.groupby(["store_id", "city", "format", "area_sqft"], observed=True, as_index=False)
            .agg(
                units_sold=("units_sold", "sum"),
                revenue=("revenue", "sum"),
                zero_stock=("closing_stock", lambda s: float((s == 0).mean() * 100) if s.notna().any() else 0.0),
            )
        )
        store_agg["units_per_sqft"] = (store_agg["units_sold"] / store_agg["area_sqft"].replace(0, np.nan)).round(2)
        fig_store = px.bar(
            store_agg.sort_values("units_sold", ascending=False),
            x="store_id",
            y="units_sold",
            color="format",
            hover_data=["city", "revenue", "units_per_sqft"],
            title="Store Performance by Format & City",
        )
        fig_store.update_layout(xaxis_title="Store", yaxis_title="Units Sold")
        st.plotly_chart(style_fig(fig_store, height=250), width="stretch")

        st.dataframe(
            store_agg.sort_values("revenue", ascending=False).style.format(
                {"units_sold": "{:,.0f}", "revenue": "₹{:,.0f}", "area_sqft": "{:,.0f}", "zero_stock": "{:.1f}%", "units_per_sqft": "{:.2f}"}
            ),
            width="stretch",
            height=190,
            hide_index=True,
        )

    st.divider()
    st.subheader("🔍 Store–SKU Deep Dive")
    dd1, dd2 = st.columns(2)
    avail_stores = sorted(df["store_id"].astype(str).unique().tolist())
    avail_skus = (
        df[["sku_id", "sku_name"]].drop_duplicates().sort_values("sku_id")
    )
    sku_label_map = {r.sku_id: f"{r.sku_id} · {r.sku_name}" for r in avail_skus.itertuples()}
    pick_store = dd1.selectbox(
        "Inspect Store",
        avail_stores,
        format_func=lambda x: store_labels.get(x, x),
        key="dd_store",
    )
    pick_sku = dd2.selectbox(
        "Inspect SKU",
        list(sku_label_map.keys()),
        format_func=lambda x: sku_label_map.get(x, x),
        key="dd_sku",
    )

    sku_ts = df[(df["store_id"] == pick_store) & (df["sku_id"] == pick_sku)].sort_values("date")
    if sku_ts.empty:
        st.info("No rows for this Store–SKU pair in the selected date window.")
    else:
        meta_row = products_df[products_df["sku_id"] == pick_sku].iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Avg Daily Units", f"{sku_ts['units_sold'].mean():.1f}")
        m2.metric("MRP / Avg Selling Price", f"₹{meta_row['mrp']:.0f} / ₹{sku_ts['selling_price'].mean():.1f}")
        m3.metric("Shelf Life", f"{int(meta_row['shelf_life_days'])} days ({'Perishable' if meta_row['perishable'] else 'Ambient'})")
        m4.metric("Stockout Days", f"{int((sku_ts['closing_stock'] == 0).sum())}")

        fig_sku = go.Figure()
        fig_sku.add_trace(
            go.Scatter(
                x=sku_ts["date"],
                y=sku_ts["units_sold"],
                mode="lines",
                name="Units Sold",
                line=dict(color=PALETTE["primary"], width=1.8),
            )
        )
        promo_pts = sku_ts[sku_ts["on_promo"] == 1]
        if not promo_pts.empty:
            fig_sku.add_trace(
                go.Scatter(
                    x=promo_pts["date"],
                    y=promo_pts["units_sold"],
                    mode="markers",
                    name="On Promotion",
                    marker=dict(color=PALETTE["secondary"], size=7),
                )
            )
        so_pts = sku_ts[sku_ts["closing_stock"] == 0]
        if not so_pts.empty:
            fig_sku.add_trace(
                go.Scatter(
                    x=so_pts["date"],
                    y=so_pts["units_sold"],
                    mode="markers",
                    name="Closing Stock = 0",
                    marker=dict(color=PALETTE["coral"], size=8, symbol="x"),
                )
            )
        fig_sku.update_layout(title=f"Daily Demand History: {pick_store} · {sku_label_map[pick_sku]}", yaxis_title="Units Sold")
        st.plotly_chart(style_fig(fig_sku, height=340), width="stretch")

# ==============================================================================
# TAB 3: FESTIVALS, PROMOS & WEATHER
# ==============================================================================
with tab_drivers:
    st.info(
        "Descriptive pattern view only: festival, promotion, and weather slices are unadjusted averages "
        "and should not be interpreted as isolated causal lift."
    )

    dr1, dr2 = st.columns(2)
    with dr1:
        f_df = df[["date", "units_sold"]].merge(festivals_df, on="date", how="left")
        f_df["period"] = f_df["festival"].fillna("Non-festival baseline")
        f_agg = (
            f_df.groupby("period", as_index=False)["units_sold"]
            .agg(avg_units="mean", rows="count")
            .sort_values("avg_units", ascending=True)
        )
        f_agg["highlight"] = np.where(
            f_agg["period"] == "Non-festival baseline", "Baseline", "Festival"
        )
        fig_fest = px.bar(
            f_agg,
            x="avg_units",
            y="period",
            color="highlight",
            orientation="h",
            color_discrete_map={"Baseline": PALETTE["slate"], "Festival": PALETTE["accent"]},
            title="Average Units per Store-SKU Row by Festival",
        )
        fig_fest.update_layout(xaxis_title="Avg Units Sold", yaxis_title="")
        st.plotly_chart(style_fig(fig_fest, height=380), width="stretch")

    with dr2:
        p_df = df[["discount_pct", "units_sold", "on_promo"]].copy()
        p_df["discount_tier"] = pd.cut(
            p_df["discount_pct"] * 100,
            bins=[-0.1, 0.01, 15.0, 25.0, 100.0],
            labels=["No Promo (0%)", "Light (1–15%)", "Medium (16–25%)", "Deep (>25%)"],
        )
        p_agg = (
            p_df.groupby("discount_tier", observed=True, as_index=False)["units_sold"]
            .agg(avg_units="mean", rows="count")
        )
        fig_promo = px.bar(
            p_agg,
            x="discount_tier",
            y="avg_units",
            text_auto=".1f",
            color="discount_tier",
            color_discrete_sequence=[PALETTE["slate"], "#38BDF8", PALETTE["primary"], PALETTE["secondary"]],
            title="Average Demand by Discount Tier",
        )
        fig_promo.update_layout(xaxis_title="Discount Tier", yaxis_title="Avg Units Sold", showlegend=False)
        st.plotly_chart(style_fig(fig_promo, height=380), width="stretch")

    # Weather analysis
    w_joined = df[["date", "city", "units_sold"]].merge(
        weather_df, on=["date", "city"], how="inner"
    )
    if not w_joined.empty:
        wc1, wc2 = st.columns(2)
        with wc1:
            w_joined["rain_band"] = pd.cut(
                w_joined["rainfall_mm"],
                bins=[-0.1, 0.1, 10.0, 30.0, 1000.0],
                labels=["Dry (0 mm)", "Light (0.1–10 mm)", "Moderate (10–30 mm)", "Heavy (>30 mm)"],
            )
            rain_agg = w_joined.groupby("rain_band", observed=True, as_index=False)["units_sold"].mean()
            fig_rain = px.bar(
                rain_agg,
                x="rain_band",
                y="units_sold",
                text_auto=".1f",
                color_discrete_sequence=[PALETTE["blue"]],
                title="Demand Sensitivity to Daily Rainfall",
            )
            fig_rain.update_layout(xaxis_title="Rainfall Band", yaxis_title="Avg Units Sold")
            st.plotly_chart(style_fig(fig_rain, height=320), width="stretch")

        with wc2:
            w_joined["temp_band"] = pd.cut(
                w_joined["max_temp_c"],
                bins=[-50, 28.0, 33.0, 60.0],
                labels=["Cool (<28°C)", "Warm (28–33°C)", "Hot (>33°C)"],
            )
            temp_agg = w_joined.groupby("temp_band", observed=True, as_index=False)["units_sold"].mean()
            fig_temp = px.bar(
                temp_agg,
                x="temp_band",
                y="units_sold",
                text_auto=".1f",
                color_discrete_sequence=[PALETTE["accent"]],
                title="Demand Sensitivity to Max Temperature",
            )
            fig_temp.update_layout(xaxis_title="Temperature Band", yaxis_title="Avg Units Sold")
            st.plotly_chart(style_fig(fig_temp, height=320), width="stretch")

# ==============================================================================
# TAB 4: 28-DAY FORECAST
# ==============================================================================
with tab_forecast:
    if forecasts_df.empty:
        st.warning("No forecasts found in SQLite yet.")
        if st.button("Generate 28-Day Forecasts Now", type="primary"):
            import pipeline

            with st.spinner("Generating 28-day forecasts..."):
                pipeline.generate_forecasts()
            st.cache_data.clear()
            st.rerun()
    else:
        f_filt = filter_future_by_sidebar(forecasts_df)
        if f_filt.empty:
            st.info("No forecast rows match the current sidebar filters.")
        else:
            models_in_fc = sorted(f_filt["model"].unique().tolist())
            champ_fc_name = [m for m in models_in_fc if "Naive" not in m]
            primary_fc_model = champ_fc_name[0] if champ_fc_name else models_in_fc[0]

            champ_fc = f_filt[f_filt["model"] == primary_fc_model].copy()
            # Estimate forecast revenue using MRP adjusted for planned promo discounts
            fc_promos = promotions_df.rename(columns={"date": "target_date"})
            champ_fc = champ_fc.merge(
                fc_promos[["target_date", "store_id", "sku_id", "discount_pct"]],
                on=["target_date", "store_id", "sku_id"],
                how="left",
            )
            champ_fc["discount_pct"] = champ_fc["discount_pct"].fillna(0.0)
            champ_fc["est_revenue"] = champ_fc["forecast_units"] * champ_fc["mrp"] * (1.0 - champ_fc["discount_pct"])

            f_start, f_end = champ_fc["target_date"].min(), champ_fc["target_date"].max()
            upcoming_fests = festivals_df[festivals_df["date"].between(f_start, f_end)]

            fk1, fk2, fk3, fk4 = st.columns(4)
            fk1.metric("28-Day Forecast Units", f"{champ_fc['forecast_units'].sum():,.0f}", delta=primary_fc_model)
            fk2.metric("Projected Revenue", format_inr(float(champ_fc["est_revenue"].sum())))
            fk3.metric("Planned Promo Pairs", f"{int((champ_fc['discount_pct'] > 0).sum()):,} store-SKU-days")
            fk4.metric(
                "Upcoming Festivals",
                f"{len(upcoming_fests)}",
                delta=", ".join(upcoming_fests["festival"].tolist()) if not upcoming_fests.empty else "None in horizon",
            )

            # Historical tail (45 days) + Forecast horizon chart
            hist_cutoff = pd.Timestamp(max_date) - pd.Timedelta(days=44)
            hist_tail = (
                df[df["date"] >= hist_cutoff]
                .groupby("date", as_index=False)["units_sold"]
                .sum()
                .sort_values("date")
            )
            fc_daily = (
                f_filt.groupby(["target_date", "model"], as_index=False)["forecast_units"]
                .sum()
                .sort_values("target_date")
            )

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=hist_tail["date"],
                    y=hist_tail["units_sold"],
                    mode="lines",
                    name="Actual History (Last 45d)",
                    line=dict(color=PALETTE["slate"], width=2),
                )
            )
            for m_name in models_in_fc:
                sub = fc_daily[fc_daily["model"] == m_name]
                is_naive = "Naive" in m_name
                fig_fc.add_trace(
                    go.Scatter(
                        x=sub["target_date"],
                        y=sub["forecast_units"],
                        mode="lines+markers" if not is_naive else "lines",
                        name=m_name,
                        line=dict(
                            color=PALETTE["accent"] if is_naive else PALETTE["primary"],
                            width=2 if is_naive else 2.6,
                            dash="dash" if is_naive else "solid",
                        ),
                        marker=dict(size=5),
                    )
                )
            for fest_row in upcoming_fests.itertuples():
                fig_fc.add_vline(
                    x=fest_row.date.timestamp() * 1000,
                    line_dash="dot",
                    line_color=PALETTE["coral"],
                    annotation_text=fest_row.festival,
                    annotation_position="top right",
                )
            fig_fc.update_layout(
                title=f"Historical Demand & 28-Day Forecast ({f_start.strftime('%d %b')} – {f_end.strftime('%d %b %Y')})",
                yaxis_title="Total Units",
            )
            st.plotly_chart(style_fig(fig_fc, height=400), width="stretch")

            fc_col1, fc_col2 = st.columns([1.2, 1.0])
            with fc_col1:
                sku_fc_summary = (
                    champ_fc.groupby(["sku_id", "sku_name", "category"], as_index=False)
                    .agg(
                        forecast_28d=("forecast_units", "sum"),
                        avg_daily=("forecast_units", "mean"),
                        est_revenue=("est_revenue", "sum"),
                        promo_days=("discount_pct", lambda s: int((s > 0).sum())),
                    )
                    .sort_values("forecast_28d", ascending=False)
                )
                st.markdown("#### SKU Forecast Summary (28 Days)")
                st.dataframe(
                    sku_fc_summary.style.format(
                        {"forecast_28d": "{:,.0f}", "avg_daily": "{:.1f}", "est_revenue": "₹{:,.0f}"}
                    ),
                    width="stretch",
                    height=320,
                    hide_index=True,
                )

            with fc_col2:
                cat_fc = (
                    champ_fc.groupby("category", as_index=False)["forecast_units"]
                    .sum()
                    .sort_values("forecast_units", ascending=True)
                )
                fig_cat_fc = px.bar(
                    cat_fc,
                    x="forecast_units",
                    y="category",
                    orientation="h",
                    color_discrete_sequence=[PALETTE["primary"]],
                    title="28-Day Forecast Volume by Category",
                )
                fig_cat_fc.update_layout(xaxis_title="Forecast Units", yaxis_title="")
                st.plotly_chart(style_fig(fig_cat_fc, height=320), width="stretch")

            st.download_button(
                "⬇ Download Filtered 28-Day Forecast (CSV)",
                champ_fc[
                    ["target_date", "store_id", "city", "sku_id", "sku_name", "category", "model", "forecast_units", "discount_pct", "est_revenue"]
                ]
                .sort_values(["target_date", "store_id", "sku_id"])
                .to_csv(index=False)
                .encode(),
                file_name="freshcart_forecast_28d.csv",
                mime="text/csv",
            )

# ==============================================================================
# TAB 5: INVENTORY & ORDER PLANNER
# ==============================================================================
with tab_inventory:
    if orders_df.empty:
        st.warning("No order recommendations generated yet. Run **Re-run Train & Forecast** in the sidebar.")
    else:
        st.markdown("Configure replenishment policy assumptions below to simulate safety stock and recommended purchase orders:")
        sim1, sim2, sim3, sim4 = st.columns(4)
        service_lvl = sim1.select_slider("Target Service Level", options=["90%", "95%", "98%", "99%"], value="95%")
        lead_non_perish = sim2.slider("Non-perishable Lead Time (days)", 1, 5, 2)
        lead_perish = sim3.slider("Perishable Lead Time (days)", 1, 3, 1)
        plan_window = sim4.selectbox(
            "Order Horizon",
            ["Next 1 Day (Immediate)", "Next 7 Days (Weekly PO)", "Full 28 Days"],
            index=1,
        )

        ord_filt = filter_future_by_sidebar(orders_df)
        if ord_filt.empty:
            st.info("No order recommendations match the active sidebar filters.")
        else:
            horizon_map = {
                "Next 1 Day (Immediate)": 1,
                "Next 7 Days (Weekly PO)": 7,
                "Full 28 Days": 28,
            }
            n_win = horizon_map[plan_window]
            min_ord_dt = ord_filt["target_date"].min()
            cutoff_ord_dt = min_ord_dt + pd.Timedelta(days=n_win - 1)

            # Pull latest known closing_stock for each store-SKU
            latest_stock = (
                df.dropna(subset=["closing_stock"])
                .sort_values("date")
                .groupby(["store_id", "sku_id"], observed=True)["closing_stock"]
                .last()
                .reset_index()
                .rename(columns={"closing_stock": "latest_closing_stock"})
            )
            hist_std = (
                df.groupby(["store_id", "sku_id"], observed=True)["units_sold"]
                .agg(hist_mean="mean", hist_std="std")
                .reset_index()
            )

            win_df = ord_filt[ord_filt["target_date"] <= cutoff_ord_dt].copy()
            plan = (
                win_df.groupby(
                    ["store_id", "city", "format", "sku_id", "sku_name", "category", "perishable", "shelf_life_days"],
                    as_index=False,
                )
                .agg(
                    horizon_forecast=("forecast_units", "sum"),
                    daily_forecast=("forecast_units", "mean"),
                )
                .merge(latest_stock, on=["store_id", "sku_id"], how="left")
                .merge(hist_std, on=["store_id", "sku_id"], how="left")
            )

            z = SERVICE_Z_MAP[service_lvl]
            plan["latest_closing_stock"] = plan["latest_closing_stock"].fillna(
                (plan["daily_forecast"] * 1.5).round(0)
            )
            lead_arr = np.where(plan["perishable"] == 1, lead_perish, lead_non_perish)
            sigma = np.maximum(
                plan["hist_std"].fillna(1.0),
                np.maximum(1.0, 0.25 * plan["daily_forecast"]),
            )
            ss = z * sigma * np.sqrt(lead_arr)
            # Guardrail: cap safety stock for very short shelf-life items
            ss = np.where(plan["perishable"] == 1, np.minimum(ss, plan["daily_forecast"] * 1.25), ss)
            plan["safety_stock"] = np.round(ss, 1)

            raw_req = np.maximum(0.0, np.ceil(plan["horizon_forecast"] + plan["safety_stock"] - plan["latest_closing_stock"]))
            max_shelf_cap = np.maximum(plan["daily_forecast"], 1.0) * np.where(
                plan["perishable"] == 1, np.minimum(plan["shelf_life_days"], 4), 365
            )
            if n_win == 1:
                plan["recommended_order"] = np.where(
                    plan["perishable"] == 1,
                    np.minimum(raw_req, np.maximum(0.0, np.ceil(max_shelf_cap - plan["latest_closing_stock"]))),
                    raw_req,
                )
            else:
                plan["recommended_order"] = raw_req

            plan["days_of_cover"] = np.round(
                plan["latest_closing_stock"] / np.maximum(plan["daily_forecast"], 0.1), 1
            )
            plan["status"] = np.select(
                [
                    plan["latest_closing_stock"] < plan["daily_forecast"] * lead_arr,
                    plan["recommended_order"] > 0,
                ],
                ["🔴 Urgent Reorder", "🟡 Reorder Recommended"],
                default="🟢 Healthy Stock",
            )

            ok1, ok2, ok3, ok4 = st.columns(4)
            ok1.metric("Total Recommended Order", f"{plan['recommended_order'].sum():,.0f} units")
            ok2.metric("Urgent Reorder Items", f"{int((plan['status'] == '🔴 Urgent Reorder').sum()):,}")
            ok3.metric("Total Safety Stock Buffer", f"{plan['safety_stock'].sum():,.0f} units")
            ok4.metric("Perishable Share of Order", f"{(plan.loc[plan['perishable'] == 1, 'recommended_order'].sum() / max(plan['recommended_order'].sum(), 1) * 100):.1f}%")

            status_filter = st.multiselect(
                "Filter by Stock Status",
                ["🔴 Urgent Reorder", "🟡 Reorder Recommended", "🟢 Healthy Stock"],
                default=["🔴 Urgent Reorder", "🟡 Reorder Recommended", "🟢 Healthy Stock"],
            )
            plan_view = plan[plan["status"].isin(status_filter)].sort_values(
                ["recommended_order", "horizon_forecast"], ascending=False
            )

            display_cols = [
                "status",
                "store_id",
                "city",
                "sku_id",
                "sku_name",
                "category",
                "latest_closing_stock",
                "days_of_cover",
                "horizon_forecast",
                "safety_stock",
                "recommended_order",
            ]
            st.dataframe(
                plan_view[display_cols].style.format(
                    {
                        "latest_closing_stock": "{:,.0f}",
                        "days_of_cover": "{:.1f} d",
                        "horizon_forecast": "{:,.0f}",
                        "safety_stock": "{:,.1f}",
                        "recommended_order": "{:,.0f}",
                    }
                ),
                width="stretch",
                height=420,
                hide_index=True,
            )

            st.download_button(
                f"⬇ Download Purchase Order Plan ({plan_window}) CSV",
                plan_view[display_cols].to_csv(index=False).encode(),
                file_name=f"freshcart_order_plan_{n_win}d.csv",
                mime="text/csv",
            )

# ==============================================================================
# TAB 6: MODELS & DATA QUALITY
# ==============================================================================
with tab_models:
    st.caption(
        "TCN, N-BEATS, and LSTM are trained and benchmarked as 28-observation sequence models "
        "on the same rolling-origin holdout windows alongside LightGBM and HistGradientBoosting."
    )
    m_col, q_col = st.columns([1.15, 1.0])
    with m_col:
        st.subheader("Rolling-Origin Model Benchmarks")
        if metrics_df.empty:
            st.info("No model metrics found. Click **Re-run Train & Forecast** in the sidebar.")
        else:
            bench_summary = (
                metrics_df.groupby(["model", "is_champion"], as_index=False)
                .agg(
                    avg_wape_pct=("holdout_wape_pct", "mean"),
                    avg_mae=("holdout_mae", "mean"),
                    avg_rmse=("holdout_rmse", "mean"),
                    avg_bias_pct=("bias_pct", "mean"),
                )
                .sort_values("avg_wape_pct")
            )
            bench_summary["role"] = np.where(bench_summary["is_champion"] == 1, "Champion", "Candidate / Baseline")

            fig_bench = px.bar(
                bench_summary,
                x="model",
                y="avg_wape_pct",
                color="role",
                text_auto=".2f",
                color_discrete_map={"Champion": PALETTE["primary"], "Candidate / Baseline": PALETTE["slate"]},
                title="Mean Rolling-Origin Holdout WAPE (%) — Lower is Better",
            )
            fig_bench.update_layout(xaxis_title="", yaxis_title="WAPE (%)")
            st.plotly_chart(style_fig(fig_bench, height=340), width="stretch")

            st.dataframe(
                metrics_df[
                    ["model", "fold", "holdout_start", "holdout_end", "holdout_wape_pct", "holdout_mae", "holdout_rmse", "bias_pct", "is_champion"]
                ].style.format(
                    {
                        "holdout_wape_pct": "{:.2f}%",
                        "holdout_mae": "{:.2f}",
                        "holdout_rmse": "{:.2f}",
                        "bias_pct": "{:+.2f}%",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    with q_col:
        st.subheader("Data Quality & Cleaning Audit")
        if audit_df.empty:
            st.info("Run `python src/pipeline.py load` to generate the data quality audit.")
        else:
            st.dataframe(
                audit_df.style.format({"value": "{:,.0f}"}),
                width="stretch",
                height=340,
                hide_index=True,
            )

        with st.expander("Methodological Notes & Limitations", expanded=True):
            st.markdown(
                """
                - **Stockout censoring**: Rows with `closing_stock = 0` represent observed sales capped by inventory depletion, not unconstrained demand.
                - **Sparse reporting**: Absent `(date, store, sku)` combinations are not automatically zero-filled without store reporting confirmation.
                - **Synthetic anomaly cleaning**: 100x decimal-shift spikes in `units_sold` and `selling_price` are corrected during ingestion and tracked in the audit table.
                - **Inventory policy assumptions**: Safety stock uses normal demand uncertainty scaled by lead time and capped by shelf-life for perishables.
                """
            )

# ==============================================================================
# TAB 7: DATA EXPLORER
# ==============================================================================
with tab_explorer:
    ex1, ex2, ex3 = st.columns([1.2, 1.5, 1.0])
    view_mode = ex1.radio("View Mode", ["Store-SKU Summary", "Daily Transactions (Latest 2,000)"], horizontal=True)
    sku_search = ex2.text_input("Search SKU name or ID", placeholder="e.g., Rice, Milk, P011...")
    sort_col = ex3.selectbox("Sort by", ["units_sold", "revenue", "date"] if "Daily" in view_mode else ["units_sold", "revenue"])

    exp_df = df
    if sku_search.strip():
        q = sku_search.strip().lower()
        exp_df = exp_df[
            exp_df["sku_name"].astype(str).str.lower().str.contains(q)
            | exp_df["sku_id"].astype(str).str.lower().str.contains(q)
        ]

    if view_mode == "Store-SKU Summary":
        summary_df = (
            exp_df.groupby(
                ["store_id", "city", "sku_id", "sku_name", "category", "perishable_label"],
                observed=True,
                as_index=False,
            )
            .agg(
                days_observed=("date", "count"),
                units_sold=("units_sold", "sum"),
                avg_daily_units=("units_sold", "mean"),
                avg_price=("selling_price", "mean"),
                revenue=("revenue", "sum"),
                promo_days=("on_promo", "sum"),
            )
            .sort_values(sort_col, ascending=False)
        )
        st.dataframe(
            summary_df.style.format(
                {
                    "units_sold": "{:,.0f}",
                    "avg_daily_units": "{:.1f}",
                    "avg_price": "₹{:.1f}",
                    "revenue": "₹{:,.0f}",
                }
            ),
            width="stretch",
            height=460,
            hide_index=True,
        )
        st.download_button(
            "⬇ Download Store-SKU Summary (CSV)",
            summary_df.to_csv(index=False).encode(),
            file_name="freshcart_store_sku_summary.csv",
            mime="text/csv",
        )
    else:
        detail_view = exp_df.sort_values(sort_col, ascending=False).head(2000)
        st.caption(f"Showing top 2,000 of {len(exp_df):,} matching daily rows (sorted by {sort_col}).")
        st.dataframe(detail_view, width="stretch", height=460, hide_index=True)
        if len(exp_df) <= 100000:
            st.download_button(
                "⬇ Download Filtered Daily Rows (CSV)",
                exp_df.to_csv(index=False).encode(),
                file_name="freshcart_filtered_sales.csv",
                mime="text/csv",
            )
        else:
            st.info("Filter to ≤100,000 rows in the sidebar to export raw daily transactions, or use Store-SKU Summary export.")


# ==============================================================================
# TAB 8: DATABASE & FILE UPLOADS
# ==============================================================================
with tab_uploads:
    st.subheader("🗄️ Database & File Uploads")
    st.write(
        "Upload CSV/Excel datasets into SQLite tables, or upload/download a full "
        "SQLite database (`.sqlite` / `.db`) directly from the UI."
    )

    db_col1, db_col2 = st.columns([1.2, 1.0])

    with db_col1:
        st.markdown("#### 1. Upload Dataset (CSV / Excel) into SQLite")
        upload_choice = st.selectbox(
            "Target dataset / SQLite table",
            list(UPLOAD_CONFIG.keys()),
            key="freshcart_upload_type",
        )
        uploaded_file = st.file_uploader(
            "Choose a CSV or Excel file",
            type=["csv", "xlsx"],
            key="freshcart_csv_uploader",
            help="Use the column names shown in Required columns.",
        )

        if uploaded_file is not None:
            try:
                if uploaded_file.name.lower().endswith(".xlsx"):
                    preview_raw = pd.read_excel(uploaded_file)
                    src_type = "xlsx"
                else:
                    preview_raw = pd.read_csv(uploaded_file)
                    src_type = "csv"
                preview_clean = prepare_uploaded_dataset(upload_choice, preview_raw)
                st.caption(
                    f"{len(preview_clean):,} valid rows · "
                    f"{preview_clean.attrs.get('duplicates_removed', 0):,} duplicate keys "
                    "removed from this upload"
                )
                st.dataframe(preview_clean.head(10), width="stretch", hide_index=True)

                with st.expander("Required columns"):
                    st.code(", ".join(UPLOAD_CONFIG[upload_choice]["columns"]))

                confirm_import = st.checkbox(
                    "I have checked the preview and want to import/update these records.",
                    key="freshcart_confirm_import",
                )
                if st.button(
                    "Import dataset into SQLite",
                    type="primary",
                    disabled=not confirm_import,
                    key="freshcart_import_button",
                ):
                    saved_count = save_uploaded_dataset(upload_choice, preview_clean)
                    _record_upload_history(
                        uploaded_file.name,
                        UPLOAD_CONFIG[upload_choice]["table"],
                        saved_count,
                        src_type,
                    )
                    st.success(
                        f"Imported/updated {saved_count:,} records "
                        f"in '{UPLOAD_CONFIG[upload_choice]['table']}'."
                    )
                    st.cache_data.clear()
                    st.session_state["freshcart_upload_complete"] = True
                    st.rerun()
            except Exception as exc:
                st.error(f"Upload validation failed: {exc}")

    with db_col2:
        st.markdown("#### 2. Upload or Download Full SQLite Database")
        if DB.exists():
            st.download_button(
                "⬇ Download Current SQLite Database (freshcart.sqlite)",
                data=DB.read_bytes(),
                file_name="freshcart.sqlite",
                mime="application/x-sqlite3",
                use_container_width=True,
            )

        uploaded_db = st.file_uploader(
            "Upload a SQLite database file (.sqlite / .db)",
            type=["sqlite", "db"],
            key="freshcart_sqlite_uploader",
            help="Validates integrity and previews all tables before replacing freshcart.sqlite.",
        )
        if uploaded_db is not None:
            try:
                db_bytes = uploaded_db.getvalue()
                db_summary = inspect_sqlite_bytes(db_bytes)
                st.caption(f"Validated `{uploaded_db.name}` ({len(db_bytes) / (1024 * 1024):.2f} MB)")
                st.dataframe(db_summary, width="stretch", hide_index=True)

                confirm_db_replace = st.checkbox(
                    "Back up current database and replace it with this uploaded SQLite file.",
                    key="freshcart_confirm_db_replace",
                )
                if st.button(
                    "Replace Active SQLite Database",
                    type="primary",
                    disabled=not confirm_db_replace,
                    key="freshcart_replace_db_button",
                ):
                    replace_sqlite_database(db_bytes, uploaded_db.name)
                    st.success(f"Database replaced with `{uploaded_db.name}` (previous DB backed up to `freshcart.sqlite.bak`).")
                    st.cache_data.clear()
                    st.rerun()
            except Exception as exc:
                st.error(f"SQLite validation failed: {exc}")

    st.divider()
    st.markdown("#### Active SQLite Database Tables & Upload History")
    try:
        all_tables_df = list_sqlite_tables(DB)
        t_left, t_right = st.columns([1.0, 1.3])
        with t_left:
            st.dataframe(all_tables_df, width="stretch", hide_index=True)
        with t_right:
            table_names = all_tables_df["SQLite table"].tolist() if not all_tables_df.empty else []
            if table_names:
                sel_tbl = st.selectbox("Preview SQLite table", table_names, key="freshcart_db_table_preview")
                with sqlite3.connect(DB) as con:
                    preview_df = pd.read_sql_query(f'SELECT * FROM "{sel_tbl}" LIMIT 25', con)
                st.dataframe(preview_df, width="stretch", hide_index=True)
    except Exception as exc:
        st.warning(f"Could not read database tables: {exc}")

    st.warning(
        "After importing new sales, weather, promotion, store or product data, "
        "use **⚡ Re-run Train & Forecast** in the left sidebar to refresh model "
        "metrics and generate updated forecasts. Existing forecasts are not silently "
        "rewritten during upload."
    )

