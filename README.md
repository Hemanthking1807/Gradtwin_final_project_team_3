# FreshCart Demand Intelligence

Multi-store retail demand intelligence, forecasting, and inventory replenishment dashboard for FreshCart (Tamil Nadu), built with SQLite, scikit-learn/LightGBM, Plotly, and Streamlit.

## File structure
1. `data/raw/` — original CSV files (kept unchanged).
2. `sql/schema.sql` — relational table definitions (`sales_daily`, `stores`, `products`, `weather_daily`, `festivals`, `promotions`, `forecasts`, `order_recommendations`, `model_metrics`, `data_quality_audit`).
3. `src/pipeline.py load` — clean/validate core sales (deduplication, negative-unit imputation, 100x synthetic spike & price typo correction), log data-quality audit metrics, and load tables into SQLite.
4. `src/pipeline.py train` — engineer lag/rolling/calendar/weather/festival/metadata features, evaluate Seasonal Naive, Moving Average, HistGradientBoosting, and LightGBM over rolling-origin 28-day folds, and save the champion model.
5. `src/pipeline.py forecast` — generate recursive 28-day forecasts (with planned promotions & festivals) and shelf-life-aware inventory order recommendations into SQLite and `reports/`.
6. `src/pipeline.py all` — run `load`, `train`, and `forecast` end-to-end.
7. `app.py` — interactive 7-tab Streamlit dashboard (Overview, Stores & Products, Festivals/Promos/Weather, 28-Day Forecast, Inventory & Order Planner, Models & Data Quality, Data Explorer).
8. `reports/` — generated evaluation metrics, data quality audit, 28-day forecast CSV, and order recommendations CSV.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/pipeline.py all
streamlit run app.py
```

## Methodological notes & assumptions
- **Stockout censoring**: Rows with `closing_stock = 0` represent sales capped by inventory depletion rather than unconstrained true demand.
- **Sparse time coverage**: Absent `(date, store_id, sku_id)` rows are not automatically zero-filled without store reporting confirmation.
- **Descriptive driver views**: Festival, discount, and weather comparisons in the dashboard are unadjusted descriptive averages, not causal lift estimates.
- **Inventory policy**: Safety stock uses normal demand variability scaled by lead time and capped for short shelf-life perishables; policy parameters can be simulated interactively in the Inventory & Order Planner tab.


## Data Management / CSV uploads
- Open the **📤 Data Management** tab in Streamlit.
- Select Sales, Stores, Products, Weather, Festivals, or Promotions.
- Upload a CSV, review the preview and required columns, then confirm import.
- Records are saved into the existing SQLite tables using `INSERT OR REPLACE`.
- Sales records are matched by `(date, store_id, sku_id)`; monthly batches update matching keys rather than creating duplicates.
- After importing data, click **⚡ Re-run Train & Forecast** in the sidebar to refresh model outputs.
