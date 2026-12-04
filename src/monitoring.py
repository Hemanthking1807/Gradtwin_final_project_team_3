"""Forecast monitoring: drift summaries, forecast error, and run metadata."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows=[]
    for col in columns:
        if col not in reference or col not in current: continue
        a=pd.to_numeric(reference[col],errors="coerce").dropna(); b=pd.to_numeric(current[col],errors="coerce").dropna()
        if a.empty or b.empty: continue
        ref_std=float(a.std())
        rows.append({"feature":col,"reference_mean":float(a.mean()),"current_mean":float(b.mean()),
                     "mean_shift":float(b.mean()-a.mean()),"standardized_mean_shift":float((b.mean()-a.mean())/(ref_std if ref_std>0 else 1)),
                     "reference_missing_pct":float(reference[col].isna().mean()*100),"current_missing_pct":float(current[col].isna().mean()*100)})
    return pd.DataFrame(rows)


def forecast_error_report(predictions: pd.DataFrame) -> pd.DataFrame:
    required={"store_id","sku_id","date","actual_units","forecast_units"}
    if not required.issubset(predictions): raise ValueError(f"Required columns: {sorted(required)}")
    d=predictions.copy(); d["abs_error"]=(d.actual_units-d.forecast_units).abs(); d["signed_error"]=d.forecast_units-d.actual_units
    return d.groupby(["store_id","sku_id"],as_index=False).apply(lambda x: pd.Series({
        "wape_pct":100*x.abs_error.sum()/max(x.actual_units.sum(),1),
        "bias_pct":100*x.signed_error.sum()/max(x.actual_units.sum(),1),
        "mae":x.abs_error.mean(),"n":len(x)}), include_groups=False).reset_index(drop=True)


def save_run_metadata(path: str | Path, metadata: dict) -> None:
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(metadata,indent=2,default=str),encoding="utf-8")
