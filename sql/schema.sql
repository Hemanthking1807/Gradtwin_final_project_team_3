CREATE TABLE IF NOT EXISTS sales_daily (
 date TEXT NOT NULL, store_id TEXT NOT NULL, sku_id TEXT NOT NULL,
 units_sold REAL, selling_price REAL, on_promo INTEGER, discount_pct REAL, closing_stock REAL,
 PRIMARY KEY(date, store_id, sku_id));
CREATE TABLE IF NOT EXISTS stores (store_id TEXT PRIMARY KEY, city TEXT, format TEXT, area_sqft REAL, opened_on TEXT);
CREATE TABLE IF NOT EXISTS products (sku_id TEXT PRIMARY KEY, sku_name TEXT, category TEXT, mrp REAL, shelf_life_days INTEGER, perishable INTEGER);
CREATE TABLE IF NOT EXISTS weather_daily (date TEXT, city TEXT, rainfall_mm REAL, max_temp_c REAL, PRIMARY KEY(date,city));
CREATE TABLE IF NOT EXISTS festivals (date TEXT PRIMARY KEY, festival TEXT);
CREATE TABLE IF NOT EXISTS promotions (date TEXT, store_id TEXT, sku_id TEXT, discount_pct REAL, PRIMARY KEY(date,store_id,sku_id));
CREATE TABLE IF NOT EXISTS forecasts (run_date TEXT, target_date TEXT, store_id TEXT, sku_id TEXT, model TEXT, forecast_units REAL, PRIMARY KEY(run_date,target_date,store_id,sku_id,model));
CREATE TABLE IF NOT EXISTS order_recommendations (run_date TEXT, target_date TEXT, store_id TEXT, sku_id TEXT, forecast_units REAL, safety_stock REAL, recommended_order REAL, PRIMARY KEY(run_date,target_date,store_id,sku_id));
CREATE TABLE IF NOT EXISTS model_metrics (model TEXT, fold TEXT, holdout_wape_pct REAL, holdout_mae REAL, holdout_rmse REAL, bias_pct REAL, holdout_start TEXT, holdout_end TEXT, is_champion INTEGER);
CREATE TABLE IF NOT EXISTS data_quality_audit (metric TEXT PRIMARY KEY, value REAL, notes TEXT);
