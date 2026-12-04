# FreshCart implementation status and handoff

This package preserves the supplied Streamlit application, SQLite database, raw data, existing LightGBM/HGB pipeline, model files, and reports. It adds reusable modules for the charter gaps. These additions are source implementations; they have **not** been trained against the full dataset or certified as production-ready in this packaging run.

## Added modules

- `src/advanced_forecasting.py`: store/SKU embedding global LSTM, continuous daily window generation, WAPE, and a fixed-origin recursive backtest harness. `predict_day` is an adapter callback: connect the selected model's production feature builder to it before claiming end-to-end fixed-origin results.
- `src/inventory.py`: lead-time demand, safety stock, inventory position including inbound purchase orders, MOQ/pack rounding, expiry-aware cap, and FEFO issue helper.
- `src/quality_checks.py`: data-quality audit, daily panel construction that leaves unknown records as NaN by default, and basic leakage-column guard.
- `src/business_impact.py`: baseline-vs-optimized waste and lost-sales financial simulation. Inputs require unit cost and scenario waste/lost-sales estimates; outputs are labelled simulated estimates.
- `src/monitoring.py`: feature distribution drift summaries, forecast error summaries, and run metadata persistence.
- `tests/test_core.py`: small unit tests for core helpers.

## Important limitations to resolve before final submission

1. Existing `src/pipeline.py` remains the original production pipeline. It has not been silently replaced. Its current LSTM benchmark is univariate and its validation protocol must be replaced by the fixed-origin 28-day evaluation before comparing models.
2. The new embedding LSTM is a trainable model module, but model training, hyperparameter tuning, and a persisted trained model are not included. Run it on a fully engineered daily panel with future-known numeric covariates.
3. `fixed_origin_backtest` is a harness. Supply a `predict_day(history, date, step)` adapter that recreates exactly the production feature generation and recursive prediction behavior. Do not append actual validation sales to recursive history.
4. The existing store × product cross join may include inactive combinations. Create an active assortment table or mapping before using it for production replenishment.
5. Stockout-censored sales, returns, and negative corrections require source-system business definitions. Do not automatically impute them as ordinary demand.
6. Shelf-life control requires batch-level quantities and expiry dates. If the source system does not provide batches, the app must label its expiry logic as an estimate.
7. Financial impact is a simulation until actual waste, stockout, unit-cost, and realized outcome data are available.
8. Monthly uploads should validate schema, date coverage, duplicates, and referential integrity before committing transactions. Existing UI upload workflow is retained; review before production use.

## Run on Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/pipeline.py all
streamlit run app.py
```

Run unit tests:

```powershell
python -m pytest -q
```

TensorFlow CPU can be difficult to install on unsupported Python versions. Use a supported 64-bit Python version listed by TensorFlow if installation fails. Tree-model and Streamlit workflows remain separate from the optional embedding-LSTM module.

## Acceptance criteria to report

- Fixed-origin 28-day WAPE improvement over seasonal naive >=25%, on identical origins and store-SKU targets.
- Category-level forecast bias within ±5%, with the exact aggregation and denominator documented.
- Festival-week WAPE reported separately.
- Every active store-SKU pair covered for all 28 dates; missing/unknown pairs explicitly reported.
- Model comparison uses identical origins, target rows, horizon, and known-future information.
- Inventory orders account for lead-time demand, safety stock, on-hand, inbound orders, MOQ, pack size, and shelf-life constraints.
- Business benefits are reported as simulated or realized, never conflated.
- Monthly file ingestion completes with zero manual edits and a logged validation report.
