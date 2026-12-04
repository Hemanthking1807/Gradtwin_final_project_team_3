"""Transparent baseline-vs-policy business impact estimates (simulation, not realized savings)."""
from __future__ import annotations
import pandas as pd
import numpy as np


def estimate_business_impact(actual: pd.DataFrame, baseline: pd.DataFrame, optimized: pd.DataFrame,
                             products: pd.DataFrame, unit_cost_col: str = "unit_cost") -> pd.DataFrame:
    """Inputs need store_id, sku_id, date, demand/units, waste_units and lost_sales_units as applicable."""
    keys = ["store_id", "sku_id"]
    p = products[["sku_id", unit_cost_col]].copy()
    base = baseline.groupby(keys, as_index=False).agg(baseline_waste=("waste_units","sum"), baseline_lost=("lost_sales_units","sum"))
    opt = optimized.groupby(keys, as_index=False).agg(optimized_waste=("waste_units","sum"), optimized_lost=("lost_sales_units","sum"))
    out = base.merge(opt, on=keys, how="outer").fillna(0).merge(p, on="sku_id", how="left")
    out["waste_units_reduced"] = (out.baseline_waste - out.optimized_waste).clip(lower=0)
    out["lost_sales_units_recovered"] = (out.baseline_lost - out.optimized_lost).clip(lower=0)
    out["waste_cost_saving_inr"] = out.waste_units_reduced * out[unit_cost_col].fillna(0)
    out["recovered_revenue_inr"] = out.lost_sales_units_recovered * out[unit_cost_col].fillna(0)
    out["estimated_total_benefit_inr"] = out.waste_cost_saving_inr + out.recovered_revenue_inr
    out["estimate_type"] = "SIMULATED_ESTIMATE_NOT_REALIZED_SAVINGS"
    return out
