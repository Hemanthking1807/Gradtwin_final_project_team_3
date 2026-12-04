import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.inventory import calculate_order_quantity, fefo_issue
from src.quality_checks import daily_complete_panel
from src.advanced_forecasting import wape


def test_wape():
    assert round(wape([10, 20], [8, 20]), 2) == 6.67


def test_order_quantity_accounts_for_incoming_and_pack_size():
    forecast = pd.DataFrame({"store_id":["S1","S1"],"sku_id":["P1","P1"],"target_date":["2026-01-01","2026-01-02"],"forecast_units":[10,10]})
    inventory = pd.DataFrame({"store_id":["S1"],"sku_id":["P1"],"on_hand":[4]})
    incoming = pd.DataFrame({"store_id":["S1"],"sku_id":["P1"],"incoming_units":[5]})
    result = calculate_order_quantity(forecast, inventory, 1, service_level_z=0, incoming=incoming, pack_size=6)
    assert result.order_qty.iloc[0] == 6


def test_fefo():
    batches = pd.DataFrame({"batch_id":["later","sooner"],"expiry_date":["2026-02-01","2026-01-01"],"quantity":[5,4]})
    updated, shortage = fefo_issue(batches, 3, as_of="2025-12-01")
    assert shortage == 0
    assert updated.loc[updated.batch_id=="sooner","quantity"].iloc[0] == 1


def test_daily_panel_preserves_unknown_as_missing():
    sales = pd.DataFrame({"date":["2026-01-01"],"store_id":["S1"],"sku_id":["P1"],"units_sold":[3]})
    pairs = pd.DataFrame({"store_id":["S1"],"sku_id":["P1"]})
    panel = daily_complete_panel(sales,pairs)
    assert panel.record_missing.sum() == 0


def test_dl_sequence_models_build():
    import numpy as np
    from src.advanced_forecasting import (
        build_lstm_sequence_model,
        build_nbeats_sequence_model,
        build_tcn_sequence_model,
    )

    sample = np.zeros((2, 28, 1), dtype=np.float32)
    for builder in (build_tcn_sequence_model, build_nbeats_sequence_model, build_lstm_sequence_model):
        model = builder(sequence_length=28)
        out = model.predict(sample, verbose=0)
        assert out.shape == (2, 1)
