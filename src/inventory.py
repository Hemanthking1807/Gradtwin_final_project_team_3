"""Inventory replenishment helpers with incoming stock and expiry-aware FEFO support."""
from __future__ import annotations
import numpy as np
import pandas as pd


def calculate_order_quantity(forecast: pd.DataFrame, inventory: pd.DataFrame, lead_time_days: int,
                              service_level_z: float = 1.645, forecast_error_std: float | None = None,
                              incoming: pd.DataFrame | None = None, min_order_qty: float = 0,
                              pack_size: float = 1) -> pd.DataFrame:
    """One replenishment decision per store-SKU using lead-time demand and inventory position."""
    if lead_time_days < 1 or pack_size < 1 or min_order_qty < 0:
        raise ValueError("lead_time_days and pack_size must be >=1; MOQ must be >=0")
    required = {"store_id", "sku_id", "forecast_units"}
    if not required.issubset(forecast):
        raise ValueError(f"forecast requires {sorted(required)}")
    f = forecast.copy()
    f["target_date"] = pd.to_datetime(f["target_date"])
    demand = f.sort_values("target_date").groupby(["store_id", "sku_id"]).head(lead_time_days).groupby(["store_id", "sku_id"], as_index=False).agg(lead_time_demand=("forecast_units", "sum"), demand_std=("forecast_units", "std"))
    inv = inventory.copy()
    if "on_hand" not in inv: raise ValueError("inventory requires on_hand")
    if incoming is not None and not incoming.empty:
        inc = incoming.groupby(["store_id", "sku_id"], as_index=False)["incoming_units"].sum()
        inv = inv.merge(inc, on=["store_id", "sku_id"], how="left")
    else: inv["incoming_units"] = 0.0
    inv["incoming_units"] = inv.incoming_units.fillna(0)
    out = demand.merge(inv, on=["store_id", "sku_id"], how="left")
    out["on_hand"] = out.on_hand.fillna(0).clip(lower=0)
    out["incoming_units"] = out.incoming_units.fillna(0).clip(lower=0)
    sigma = float(forecast_error_std) if forecast_error_std is not None else out.demand_std.fillna(0).to_numpy()
    out["safety_stock"] = service_level_z * (sigma * np.sqrt(lead_time_days))
    out["inventory_position"] = out.on_hand + out.incoming_units
    out["raw_order_qty"] = (out.lead_time_demand + out.safety_stock - out.inventory_position).clip(lower=0)
    out["order_qty"] = np.where(out.raw_order_qty > 0, np.maximum(min_order_qty, np.ceil(out.raw_order_qty / pack_size) * pack_size), 0)
    return out


def apply_shelf_life_cap(recommendations: pd.DataFrame, forecast: pd.DataFrame, product_master: pd.DataFrame,
                         existing_batches: pd.DataFrame | None = None, review_days: int = 1) -> pd.DataFrame:
    """Cap perishable orders to expected demand before expiry, net of unexpired batch stock.

    existing_batches columns: store_id, sku_id, quantity, expiry_date. FEFO consumption is
    simulated in expiry-date order; expired batches are excluded.
    """
    rec = recommendations.copy()
    meta = product_master[["sku_id", "perishable", "shelf_life_days"]]
    rec = rec.merge(meta, on="sku_id", how="left")
    f = forecast.copy(); f["target_date"] = pd.to_datetime(f.target_date); f = f.sort_values("target_date")
    demand = f.groupby(["store_id", "sku_id"], as_index=False).head(max(1, review_days)).groupby(["store_id", "sku_id"], as_index=False).forecast_units.sum().rename(columns={"forecast_units":"sellable_demand"})
    rec = rec.merge(demand, on=["store_id", "sku_id"], how="left")
    rec["sellable_demand"] = rec.sellable_demand.fillna(0)
    rec["unexpired_stock"] = 0.0
    if existing_batches is not None and not existing_batches.empty:
        b = existing_batches.copy(); b["expiry_date"] = pd.to_datetime(b.expiry_date)
        today = pd.Timestamp.today().normalize()
        b = b[b.expiry_date >= today]
        totals = b.groupby(["store_id", "sku_id"], as_index=False).quantity.sum().rename(columns={"quantity":"unexpired_stock"})
        rec = rec.drop(columns=["unexpired_stock"]).merge(totals, on=["store_id", "sku_id"], how="left")
        rec["unexpired_stock"] = rec.unexpired_stock.fillna(0)
    perish = rec.perishable.fillna(0).astype(int).eq(1)
    rec.loc[perish, "order_qty"] = np.minimum(rec.loc[perish, "order_qty"],
        np.maximum(0, np.ceil(rec.loc[perish, "sellable_demand"] - rec.loc[perish, "unexpired_stock"])))
    return rec


def fefo_issue(batches: pd.DataFrame, required_units: float, as_of=None) -> tuple[pd.DataFrame, float]:
    """Consume batch stock in First-Expired-First-Out order; return updated batches and shortage."""
    b = batches.copy(); b["expiry_date"] = pd.to_datetime(b.expiry_date)
    as_of = pd.Timestamp(as_of or pd.Timestamp.today()).normalize()
    b.loc[b.expiry_date < as_of, "quantity"] = 0
    remaining = max(0.0, float(required_units))
    for idx in b.sort_values("expiry_date").index:
        take = min(float(b.at[idx, "quantity"]), remaining)
        b.at[idx, "quantity"] -= take; remaining -= take
        if remaining <= 0: break
    return b, remaining
