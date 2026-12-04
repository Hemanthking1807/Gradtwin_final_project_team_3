# FreshCart Master Requirements Checklist

Use this as the project acceptance checklist. Mark an item complete only after its test/evidence exists.

## A. Data engineering
- [ ] Validate required columns, types, date parsing, key uniqueness, and referential integrity for every upload.
- [ ] Preserve raw source files and record source filename, ingestion timestamp, and row counts.
- [ ] Classify negative sales as returns/corrections/invalid records; do not blindly replace with median demand.
- [ ] Separate confirmed zero sales from missing reporting days.
- [ ] Report missing dates by store and SKU, plus active assortment coverage.
- [ ] Detect stockouts and treat observed sales during stockout as potentially censored demand.
- [ ] Validate weather/festival/promotion merge coverage and future feature availability.
- [ ] Add automated leakage checks and consistent train/inference feature generation.
- [ ] Add cold-start fallback for new stores and SKUs.
- [ ] Make monthly ingestion transactional, repeatable, and schema-validated.

## B. EDA and feature engineering
- [ ] Store-, SKU-, category-, and city-level sales summaries.
- [ ] Trend, weekly seasonality, annual seasonality, and holiday analysis.
- [ ] Promotion and weather analysis with descriptive/causal claims clearly distinguished.
- [ ] Calendar-correct lag-1/7/14/28 and shifted rolling means/stds.
- [ ] Festival lead/lag windows and promotion features available at forecast origin.
- [ ] Feature documentation and reproducible feature version.

## C. Forecasting
- [ ] Seasonal-naive baseline and LightGBM baseline.
- [ ] Global LSTM with store embedding and SKU embedding.
- [ ] LSTM uses historical demand plus relevant numeric future-known covariates.
- [ ] Train/validation/test split is chronological.
- [ ] Fixed-origin recursive 28-day validation mirrors production inference.
- [ ] Every model uses identical forecast origins, dates, store-SKU targets, and known-future data.
- [ ] Compare LightGBM, LSTM, and seasonal naive on the same rows.
- [ ] Ensemble weights selected on validation only; evaluate once on untouched test data.
- [ ] Forecast uncertainty intervals or calibrated error estimates.
- [ ] Generate 28 dates for every active store-SKU combination; report uncovered combinations.
- [ ] New store/SKU cold-start performance separately reported.

## D. Evaluation and charter targets
- [ ] WAPE improvement over seasonal naive >=25% on fixed-origin 28-day backtest.
- [ ] Category-level forecast bias within ±5% (document weighted aggregation).
- [ ] Festival-week WAPE reported separately.
- [ ] Store-level, SKU-level, category-level, and horizon-day metrics.
- [ ] Independent final test period not used for tuning.
- [ ] Save metrics, fold definitions, model version, feature version, and run timestamp.

## E. Inventory optimization
- [ ] Lead-time demand sums daily forecasts across the supplier/store lead time.
- [ ] Safety stock uses lead-time forecast error and documented service-level target.
- [ ] Inventory position includes usable on-hand and confirmed incoming purchase orders.
- [ ] Exclude expired inventory; track batch quantity and expiry date.
- [ ] FEFO (First Expired, First Out) issue simulation.
- [ ] Shelf-life cap uses expected demand before expiry and existing unexpired stock.
- [ ] MOQ, case/pack size, supplier constraints, and order calendar.
- [ ] Do not recommend orders for inactive or delisted store-SKU pairs.
- [ ] Report expiry risk, excess stock, and estimated stockout risk.

## F. Business impact
- [ ] Baseline and optimized inventory simulations use identical demand and cost assumptions.
- [ ] Estimate waste units and waste cost reduction.
- [ ] Estimate stockout lost sales and recovered revenue.
- [ ] Estimate holding-cost and procurement impact where cost data exists.
- [ ] Report store-, category-, and SKU-level impact in INR.
- [ ] Clearly label simulated benefits separately from realized savings.

## G. Application and operations
- [ ] Streamlit dashboard loads without manual data edits.
- [ ] CSV upload validates and logs all accepted/rejected rows.
- [ ] Forecast run is reproducible and versioned.
- [ ] Monitor input drift, missingness, and forecast error after actuals arrive.
- [ ] Add unit tests, integration tests, and end-to-end pipeline test.
- [ ] Provide a one-command monthly refresh and a documented rollback procedure.
