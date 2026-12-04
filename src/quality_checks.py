"""Reusable data quality and time-series integrity checks."""
from __future__ import annotations
import pandas as pd
import numpy as np


def audit_sales_panel(sales: pd.DataFrame, stores: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    df = sales.copy(); df["date"] = pd.to_datetime(df.date, errors="coerce")
    rows = []
    def add(name, value, detail): rows.append({"check":name,"value":int(value),"details":detail})
    add("invalid_dates", df.date.isna().sum(), "Rows with unparseable dates")
    add("duplicate_date_store_sku", df.duplicated(["date","store_id","sku_id"]).sum(), "Duplicate business keys")
    add("negative_units", (pd.to_numeric(df.units_sold, errors="coerce") < 0).sum(), "Investigate returns/corrections; do not median-impute blindly")
    add("missing_closing_stock", df.closing_stock.isna().sum() if "closing_stock" in df else len(df), "Missing stock observations")
    add("zero_closing_stock", (df.closing_stock == 0).sum() if "closing_stock" in df else 0, "Potential censored-demand observations")
    expected = pd.MultiIndex.from_product([stores.store_id.unique(), products.sku_id.unique()], names=["store_id","sku_id"])
    observed = pd.MultiIndex.from_frame(df[["store_id","sku_id"]].drop_duplicates())
    add("unobserved_store_sku_pairs", len(expected.difference(observed)), "Pairs absent from the observed sales file; validate active assortment")
    if not df.date.isna().all():
        gaps = 0
        for _, group in df.dropna(subset=["date"]).groupby(["store_id", "sku_id"]):
            observed_dates = pd.DatetimeIndex(group.date.unique())
            if len(observed_dates):
                gaps += max(0, len(pd.date_range(observed_dates.min(), observed_dates.max(), freq="D")) - len(observed_dates))
        add("missing_calendar_days_within_series", gaps, "Absent date rows; determine whether they are zero sales or missing reporting")
    return pd.DataFrame(rows)


def assert_no_future_features(frame: pd.DataFrame, feature_columns: list[str], target_date_col="date") -> None:
    forbidden = [c for c in feature_columns if c.lower().startswith(("actual_future", "target_", "future_actual"))]
    if forbidden:
        raise ValueError(f"Potential target leakage columns: {forbidden}")
    if target_date_col not in frame:
        raise ValueError(f"Missing target date column: {target_date_col}")


def daily_complete_panel(sales: pd.DataFrame, active_pairs: pd.DataFrame, fill_value=None) -> pd.DataFrame:
    """Build explicit daily grid; missing observations remain NaN unless caller supplies a fill policy."""
    df = sales.copy(); df["date"] = pd.to_datetime(df.date)
    dates = pd.date_range(df.date.min(), df.date.max(), freq="D")
    grid = active_pairs.assign(_k=1).merge(pd.DataFrame({"date":dates,"_k":1}), on="_k").drop(columns="_k")
    out = grid.merge(df, on=["date","store_id","sku_id"], how="left", suffixes=("","_source"))
    if fill_value is not None: out["units_sold"] = out.units_sold.fillna(fill_value)
    out["record_missing"] = out.units_sold.isna().astype(int)
    return out
