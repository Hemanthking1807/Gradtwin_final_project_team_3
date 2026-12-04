from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sqlite3
import sys
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.advanced_forecasting import (
    build_lstm_sequence_model,
    build_nbeats_sequence_model,
    build_tcn_sequence_model,
)
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "freshcart.sqlite"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

HORIZON_DAYS = 28
HOLDOUT_FOLDS = [
    ("Fold 1 (Aug 2025)", "2025-08-06", "2025-09-02"),
    ("Fold 2 (Sep 2025)", "2025-09-03", "2025-09-30"),
]


def load_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load, validate, and clean raw FreshCart CSV datasets and produce a data quality audit."""
    sales_raw = pd.concat(
        [pd.read_csv(RAW / f"sales_daily_{y}.csv") for y in (2023, 2024, 2025)],
        ignore_index=True,
    )
    raw_rows = len(sales_raw)

    stores = pd.read_csv(RAW / "stores.csv")
    products = pd.read_csv(RAW / "products.csv")
    weather = pd.read_csv(RAW / "weather_daily.csv")
    festivals = pd.read_csv(RAW / "festival_calendar_2023_2025.csv")
    promos = pd.read_csv(RAW / "promo_plan_oct_dec_2025.csv")

    sales = sales_raw.copy()
    sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
    for col in ["units_sold", "selling_price", "discount_pct", "closing_stock"]:
        sales[col] = pd.to_numeric(sales[col], errors="coerce")

    before_key_drop = len(sales)
    sales = sales.dropna(subset=["date", "store_id", "sku_id"])
    invalid_keys_dropped = before_key_drop - len(sales)

    before_dedup = len(sales)
    sales = sales.drop_duplicates(["date", "store_id", "sku_id"], keep="last").copy()
    duplicates_removed = before_dedup - len(sales)

    # Fix negative units conservatively using store-SKU median
    neg_mask = sales["units_sold"] < 0
    neg_count = int(neg_mask.sum())
    sales.loc[neg_mask, "units_sold"] = np.nan

    sku_medians = (
        sales.groupby(["store_id", "sku_id"])["units_sold"]
        .transform("median")
        .fillna(sales["units_sold"].median())
        .clip(lower=1.0)
    )
    sales["units_sold"] = sales["units_sold"].fillna(sku_medians).clip(lower=0.0)

    # Fix obvious 100x synthetic unit spikes (e.g., 12000 instead of 120, 3400 instead of 34)
    spike_mask = (
        (sales["units_sold"] >= 100)
        & (sales["units_sold"] % 100 == 0)
        & (sales["units_sold"] > sku_medians * 20)
    )
    spike_count = int(spike_mask.sum())
    sales.loc[spike_mask, "units_sold"] = sales.loc[spike_mask, "units_sold"] / 100.0

    # Fix 100x selling_price typos against product MRP
    mrp_map = products.set_index("sku_id")["mrp"]
    mapped_mrp = sales["sku_id"].map(mrp_map)
    price_typo_mask = mapped_mrp.notna() & (sales["selling_price"] > mapped_mrp * 10.0)
    price_typo_count = int(price_typo_mask.sum())
    sales.loc[price_typo_mask, "selling_price"] = (
        sales.loc[price_typo_mask, "selling_price"] / 100.0
    )

    sales["on_promo"] = sales["on_promo"].fillna(0).astype(int)
    sales["discount_pct"] = sales["discount_pct"].fillna(0.0).clip(0.0, 0.9)

    missing_stock_count = int(sales["closing_stock"].isna().sum())
    zero_stock_count = int((sales["closing_stock"] == 0).sum())

    for df in (weather, festivals, promos):
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    sales["date"] = sales["date"].dt.strftime("%Y-%m-%d")

    audit_rows = [
        ("raw_sales_rows", raw_rows, "Total rows across 2023-2025 raw sales CSVs"),
        ("invalid_keys_dropped", invalid_keys_dropped, "Rows missing date, store_id, or sku_id"),
        ("duplicate_keys_removed", duplicates_removed, "Duplicate (date, store_id, sku_id) records"),
        ("negative_units_fixed", neg_count, "Negative units_sold imputed with store-SKU median"),
        ("unit_100x_spikes_corrected", spike_count, "100x decimal-shift spikes (>=100, %100==0, >20x median) divided by 100"),
        ("price_100x_typos_corrected", price_typo_count, "Selling price >10x MRP divided by 100"),
        ("missing_closing_stock_rows", missing_stock_count, "Rows with null closing_stock (stock level unrecorded)"),
        ("zero_closing_stock_rows", zero_stock_count, "Observed stockout rows (closing_stock == 0; censored demand)"),
        ("clean_sales_rows", len(sales), "Final cleaned rows loaded into sales_daily"),
    ]
    audit_df = pd.DataFrame(audit_rows, columns=["metric", "value", "notes"])
    return sales, stores, products, weather, festivals, promos, audit_df


def to_sqlite() -> None:
    """Clean raw data and load all core tables plus data quality audit into SQLite."""
    sales, stores, products, weather, festivals, promos, audit_df = load_data()
    DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as con:
        con.executescript((ROOT / "sql" / "schema.sql").read_text())
        for name, df in [
            ("sales_daily", sales),
            ("stores", stores),
            ("products", products),
            ("weather_daily", weather),
            ("festivals", festivals),
            ("promotions", promos),
            ("data_quality_audit", audit_df),
        ]:
            df.to_sql(name, con, if_exists="replace", index=False)

        con.execute("CREATE INDEX IF NOT EXISTS idx_sales_date ON sales_daily(date)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_sales_store_sku ON sales_daily(store_id, sku_id, date)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_weather_city_date ON weather_daily(city, date)")

    audit_df.to_csv(REPORTS / "data_quality_audit.csv", index=False)
    print(f"Database updated: {DB}; clean sales rows={len(sales):,}")


def _build_festival_lookup(festivals: pd.DataFrame) -> tuple[set[pd.Timestamp], set[pd.Timestamp]]:
    fest_dates = pd.to_datetime(festivals["date"]).dropna().unique()
    exact = {pd.Timestamp(d).normalize() for d in fest_dates}
    window: set[pd.Timestamp] = set()
    for d in exact:
        for offset in (-2, -1, 0, 1):
            window.add(d + pd.Timedelta(days=offset))
    return exact, window


def _encode_categories(
    df: pd.DataFrame,
    category_maps: dict[str, dict[str, int]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    cat_cols = ["store_id", "sku_id", "city", "format", "category"]
    maps: dict[str, dict[str, int]] = {} if category_maps is None else dict(category_maps)
    out = df.copy()
    for col in cat_cols:
        if col not in maps:
            uniques = sorted(out[col].astype(str).unique().tolist())
            maps[col] = {val: idx for idx, val in enumerate(uniques)}
        out[f"{col}_idx"] = out[col].astype(str).map(maps[col]).fillna(-1).astype(int)
    return out, maps


def _attach_context_features(
    frame: pd.DataFrame,
    stores: pd.DataFrame,
    products: pd.DataFrame,
    weather: pd.DataFrame,
    festivals: pd.DataFrame,
    weather_climatology: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])

    df = df.merge(stores[["store_id", "city", "format", "area_sqft"]], on="store_id", how="left")
    df = df.merge(
        products[["sku_id", "category", "mrp", "shelf_life_days", "perishable"]],
        on="sku_id",
        how="left",
    )

    w = weather.copy()
    w["date"] = pd.to_datetime(w["date"])
    df = df.merge(w[["date", "city", "rainfall_mm", "max_temp_c"]], on=["date", "city"], how="left")

    df["month"] = df["date"].dt.month
    if weather_climatology is not None:
        df = df.merge(
            weather_climatology,
            on=["city", "month"],
            how="left",
            suffixes=("", "_clim"),
        )
        df["rainfall_mm"] = df["rainfall_mm"].fillna(df["rainfall_mm_clim"])
        df["max_temp_c"] = df["max_temp_c"].fillna(df["max_temp_c_clim"])
        df = df.drop(columns=["rainfall_mm_clim", "max_temp_c_clim"], errors="ignore")

    df["rainfall_mm"] = df["rainfall_mm"].fillna(df["rainfall_mm"].median() if df["rainfall_mm"].notna().any() else 0.0)
    df["max_temp_c"] = df["max_temp_c"].fillna(df["max_temp_c"].median() if df["max_temp_c"].notna().any() else 30.0)

    exact_fest, window_fest = _build_festival_lookup(festivals)
    norm_dates = df["date"].dt.normalize()
    df["is_festival"] = norm_dates.isin(exact_fest).astype(int)
    df["is_festival_window"] = norm_dates.isin(window_fest).astype(int)

    df["dayofweek"] = df["date"].dt.dayofweek
    df["day"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["weekend"] = (df["dayofweek"] >= 5).astype(int)
    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    df["perishable"] = df["perishable"].fillna(0).astype(int)
    df["discount_pct"] = df["discount_pct"].fillna(0.0).clip(0.0, 0.9)
    df["on_promo"] = df["on_promo"].fillna((df["discount_pct"] > 0).astype(int)).astype(int)
    if "selling_price" in df.columns and df["selling_price"].notna().any():
        df["price_ratio"] = (df["selling_price"] / df["mrp"].replace(0, np.nan)).fillna(1.0 - df["discount_pct"])
    else:
        df["price_ratio"] = 1.0 - df["discount_pct"]

    return df


def make_features(
    sales: pd.DataFrame,
    stores: pd.DataFrame,
    products: pd.DataFrame,
    weather: pd.DataFrame,
    festivals: pd.DataFrame,
    category_maps: dict[str, dict[str, int]] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, dict[str, int]], pd.DataFrame]:
    """Create lag, rolling, calendar, weather, festival, and metadata features."""
    x = sales.copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)

    g = x.groupby(["store_id", "sku_id"], sort=False)["units_sold"]
    for lag in (1, 7, 14, 28):
        x[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(1)
    for w in (7, 14, 28):
        x[f"rolling_mean_{w}"] = shifted.groupby([x["store_id"], x["sku_id"]]).transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )
    for w in (7, 28):
        x[f"rolling_std_{w}"] = shifted.groupby([x["store_id"], x["sku_id"]]).transform(
            lambda s: s.rolling(w, min_periods=2).std()
        ).fillna(0.0)

    w_clim = weather.copy()
    w_clim["month"] = pd.to_datetime(w_clim["date"]).dt.month
    weather_climatology = (
        w_clim.groupby(["city", "month"], as_index=False)[["rainfall_mm", "max_temp_c"]].mean()
    )

    x = _attach_context_features(x, stores, products, weather, festivals, weather_climatology)
    x, maps = _encode_categories(x, category_maps=category_maps)

    cat_feature_cols = ["store_id_idx", "sku_id_idx", "city_idx", "format_idx", "category_idx"]
    num_feature_cols = [
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_mean_28",
        "rolling_std_7",
        "rolling_std_28",
        "dayofweek",
        "month",
        "day",
        "week_of_year",
        "weekend",
        "doy_sin",
        "doy_cos",
        "on_promo",
        "discount_pct",
        "price_ratio",
        "rainfall_mm",
        "max_temp_c",
        "is_festival",
        "is_festival_window",
        "area_sqft",
        "mrp",
        "shelf_life_days",
        "perishable",
    ]
    feature_cols = cat_feature_cols + num_feature_cols
    return x, feature_cols, cat_feature_cols, maps, weather_climatology


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = np.maximum(0.0, y_pred)
    denom = max(float(np.sum(y_true)), 1.0)
    wape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    bias = float(np.sum(y_pred - y_true) / denom * 100.0)
    return {"holdout_wape_pct": wape, "holdout_mae": mae, "holdout_rmse": rmse, "bias_pct": bias}



def _make_lstm_windows(
    frame: pd.DataFrame,
    cutoff: pd.Timestamp | None = None,
    sequence_length: int = 28,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build per-store/SKU univariate windows from prior observed sales rows."""
    data = frame[["date", "store_id", "sku_id", "units_sold"]].copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["store_id", "sku_id", "date"])
    if cutoff is not None:
        data = data[data["date"] < cutoff]

    windows: list[np.ndarray] = []
    targets: list[float] = []
    metadata: list[dict] = []
    for (store_id, sku_id), group in data.groupby(["store_id", "sku_id"], sort=False):
        values = group["units_sold"].astype(float).to_numpy()
        dates = group["date"].to_numpy()
        if len(values) <= sequence_length:
            continue
        for idx in range(sequence_length, len(values)):
            windows.append(values[idx-sequence_length:idx])
            targets.append(values[idx])
            metadata.append({"date": dates[idx], "store_id": store_id, "sku_id": sku_id})
    if not windows:
        return (
            np.empty((0, sequence_length, 1), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            pd.DataFrame(columns=["date", "store_id", "sku_id"]),
        )
    X = np.log1p(np.maximum(np.asarray(windows, dtype=np.float32), 0.0))[..., None]
    y = np.log1p(np.maximum(np.asarray(targets, dtype=np.float32), 0.0))
    return X, y, pd.DataFrame(metadata)


DL_SEQUENCE_MODELS = [
    ("Global TCN (28-step)", "tcn_model.keras", build_tcn_sequence_model),
    ("Global N-BEATS (28-step)", "nbeats_model.keras", build_nbeats_sequence_model),
    ("Global LSTM (28-step)", "lstm_model.keras", build_lstm_sequence_model),
]


def _build_dl_eval_windows(
    sales: pd.DataFrame,
    validation: pd.DataFrame,
    sequence_length: int = 28,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one-step-ahead rolling validation windows using pre-indexed series lookups."""
    all_sales = sales[["date", "store_id", "sku_id", "units_sold"]].copy()
    all_sales["date"] = pd.to_datetime(all_sales["date"])
    all_sales = all_sales.sort_values(["store_id", "sku_id", "date"])

    series_map: dict[tuple, tuple[np.ndarray, dict[pd.Timestamp, int]]] = {}
    for key, grp in all_sales.groupby(["store_id", "sku_id"], sort=False):
        vals = grp["units_sold"].astype(float).to_numpy()
        d_map = {d: i for i, d in enumerate(grp["date"].tolist())}
        series_map[key] = (vals, d_map)

    val_keys = validation[["date", "store_id", "sku_id", "units_sold"]].copy()
    val_keys["date"] = pd.to_datetime(val_keys["date"])

    val_windows: list[np.ndarray] = []
    actuals: list[float] = []
    for row in val_keys.itertuples(index=False):
        entry = series_map.get((row.store_id, row.sku_id))
        if entry is None:
            continue
        values, date_to_index = entry
        idx = date_to_index.get(row.date)
        if idx is None or idx < sequence_length:
            continue
        val_windows.append(
            np.log1p(np.maximum(values[idx - sequence_length : idx], 0.0)).astype(np.float32)
        )
        actuals.append(float(row.units_sold))

    if not actuals:
        return np.empty((0, sequence_length, 1), dtype=np.float32), np.empty((0,), dtype=np.float64)
    return np.asarray(val_windows, dtype=np.float32)[..., None], np.asarray(actuals, dtype=np.float64)


def _train_dl_sequence_model(
    build_fn,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sequence_length: int = 28,
    epochs: int = 8,
    batch_size: int = 512,
    seed: int = 42,
):
    """Train a Keras 28-step sequence model with early stopping."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for deep learning models (TCN, N-BEATS, LSTM). "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    tf.keras.utils.set_random_seed(seed)
    model = build_fn(sequence_length=sequence_length)
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        shuffle=True,
        verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
    )
    return model


def _evaluate_dl_models_fold(
    sales: pd.DataFrame,
    train_end: pd.Timestamp,
    validation: pd.DataFrame,
    sequence_length: int = 28,
) -> list[tuple[str, dict[str, float]]]:
    """Train and score TCN, N-BEATS, and LSTM on one rolling-origin fold."""
    train = sales.copy()
    train["date"] = pd.to_datetime(train["date"])
    train = train[train["date"] < train_end]
    X_train, y_train, _ = _make_lstm_windows(train, sequence_length=sequence_length)
    if len(X_train) < 100:
        return []

    X_val, actuals = _build_dl_eval_windows(sales, validation, sequence_length=sequence_length)
    if len(actuals) == 0:
        return []

    results: list[tuple[str, dict[str, float]]] = []
    for display_name, _, build_fn in DL_SEQUENCE_MODELS:
        model = _train_dl_sequence_model(build_fn, X_train, y_train, sequence_length=sequence_length)
        pred_log = model.predict(X_val, batch_size=1024, verbose=0).ravel()
        preds = np.expm1(np.maximum(0.0, pred_log))
        results.append((display_name, _eval_metrics(actuals, preds)))
    return results


def _train_and_save_dl_models(sales: pd.DataFrame, sequence_length: int = 28) -> dict[str, str]:
    """Train TCN, N-BEATS, and LSTM on full history and persist .keras artifacts in models/."""
    X_full, y_full, meta = _make_lstm_windows(sales, sequence_length=sequence_length)
    if len(X_full) < 100:
        raise RuntimeError("Insufficient sequence windows to train deep learning models.")

    saved_paths: dict[str, str] = {}
    for display_name, filename, build_fn in DL_SEQUENCE_MODELS:
        model = _train_dl_sequence_model(
            build_fn, X_full, y_full, sequence_length=sequence_length, epochs=10
        )
        out_path = MODELS / filename
        model.save(out_path)
        saved_paths[display_name] = str(out_path)
        print(f"Saved trained deep learning model: {display_name} -> {out_path}")

    joblib.dump(
        {
            "sequence_length": sequence_length,
            "n_windows": int(len(X_full)),
            "last_train_date": str(pd.to_datetime(meta["date"]).max().date()),
            "models": saved_paths,
        },
        MODELS / "dl_models_meta.joblib",
    )
    return saved_paths

def _read_core_from_sqlite() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not DB.exists():
        to_sqlite()
    with sqlite3.connect(DB) as con:
        sales = pd.read_sql("SELECT * FROM sales_daily", con)
        stores = pd.read_sql("SELECT * FROM stores", con)
        products = pd.read_sql("SELECT * FROM products", con)
        weather = pd.read_sql("SELECT * FROM weather_daily", con)
        festivals = pd.read_sql("SELECT * FROM festivals", con)
        promos = pd.read_sql("SELECT * FROM promotions", con)
    return sales, stores, products, weather, festivals, promos


def train_model() -> None:
    """Evaluate baselines & ML models over rolling-origin folds, then train champion model."""
    sales, stores, products, weather, festivals, _ = _read_core_from_sqlite()
    feat_df, feature_cols, cat_cols, category_maps, weather_climatology = make_features(
        sales, stores, products, weather, festivals
    )
    model_df = feat_df.dropna(subset=["lag_28"]).copy()

    fold_records: list[dict] = []
    for fold_name, start_str, end_str in HOLDOUT_FOLDS:
        start_dt = pd.Timestamp(start_str)
        end_dt = pd.Timestamp(end_str)
        tr = model_df[model_df["date"] < start_dt]
        va = model_df[(model_df["date"] >= start_dt) & (model_df["date"] <= end_dt)]
        if tr.empty or va.empty:
            continue

        y_va = va["units_sold"].to_numpy()
        X_tr = tr[feature_cols].fillna(0.0)
        y_tr = tr["units_sold"].to_numpy()
        X_va = va[feature_cols].fillna(0.0)

        # 1. Seasonal Naive (Lag-7)
        sn_pred = va["lag_7"].fillna(va["rolling_mean_28"]).fillna(0.0).to_numpy()
        fold_records.append(
            {"model": "Seasonal Naive (Lag-7)", "fold": fold_name, **_eval_metrics(y_va, sn_pred), "holdout_start": start_str, "holdout_end": end_str}
        )

        # 2. Moving Average (28d)
        ma_pred = va["rolling_mean_28"].fillna(0.0).to_numpy()
        fold_records.append(
            {"model": "Moving Average (28d)", "fold": fold_name, **_eval_metrics(y_va, ma_pred), "holdout_start": start_str, "holdout_end": end_str}
        )

        # 3. Global HistGradientBoosting
        hgb = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.07,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            categorical_features=cat_cols,
            random_state=42,
        )
        hgb.fit(X_tr, y_tr)
        hgb_pred = np.maximum(0.0, hgb.predict(X_va))
        fold_records.append(
            {"model": "Global HistGradientBoosting", "fold": fold_name, **_eval_metrics(y_va, hgb_pred), "holdout_start": start_str, "holdout_end": end_str}
        )

        # 4. Global LightGBM
        lgbm = lgb.LGBMRegressor(
            n_estimators=260,
            learning_rate=0.06,
            num_leaves=63,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(X_tr, y_tr, categorical_feature=cat_cols)
        lgbm_pred = np.maximum(0.0, lgbm.predict(X_va))
        fold_records.append(
            {"model": "Global LightGBM", "fold": fold_name, **_eval_metrics(y_va, lgbm_pred), "holdout_start": start_str, "holdout_end": end_str}
        )

        # 5. Global univariate Deep Learning models (TCN, N-BEATS, LSTM)
        for dl_name, dl_metrics in _evaluate_dl_models_fold(
            sales, start_dt, va[["date", "store_id", "sku_id", "units_sold"]]
        ):
            fold_records.append(
                {
                    "model": dl_name,
                    "fold": fold_name,
                    **dl_metrics,
                    "holdout_start": start_str,
                    "holdout_end": end_str,
                }
            )

    metrics_df = pd.DataFrame(fold_records)
    # LSTM remains an evaluated challenger; production champion selection stays on the
    # existing feature-rich HGB/LightGBM models until a production-ready recursive
    # multivariate LSTM is separately validated.
    ml_models = ["Global HistGradientBoosting", "Global LightGBM"]
    mean_wape = metrics_df[metrics_df["model"].isin(ml_models)].groupby("model")["holdout_wape_pct"].mean()
    champion_name = str(mean_wape.idxmin())
    metrics_df["is_champion"] = (metrics_df["model"] == champion_name).astype(int)

    # Retrain champion and HGB on full historical data for production forecasting
    X_full = model_df[feature_cols].fillna(0.0)
    y_full = model_df["units_sold"].to_numpy()

    final_hgb = HistGradientBoostingRegressor(
        max_iter=220,
        learning_rate=0.07,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        categorical_features=cat_cols,
        random_state=42,
    )
    final_hgb.fit(X_full, y_full)

    if champion_name == "Global LightGBM":
        champion_model = lgb.LGBMRegressor(
            n_estimators=280,
            learning_rate=0.06,
            num_leaves=63,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        champion_model.fit(X_full, y_full, categorical_feature=cat_cols)
    else:
        champion_model = final_hgb

    artifact = {
        "model": champion_model,
        "champion_name": champion_name,
        "columns": feature_cols,
        "cat_cols": cat_cols,
        "category_maps": category_maps,
        "weather_climatology": weather_climatology,
        "last_train_date": str(feat_df["date"].max().date()),
    }
    joblib.dump(artifact, MODELS / "champion_model.joblib")
    joblib.dump(
        {
            "model": final_hgb,
            "columns": feature_cols,
            "cat_cols": cat_cols,
            "category_maps": category_maps,
            "feature_frame_columns": list(feat_df.columns),
        },
        MODELS / "global_hgb.joblib",
    )

    # Train and persist final Deep Learning models (TCN, N-BEATS, LSTM)
    _train_and_save_dl_models(sales)

    metrics_df.to_csv(REPORTS / "model_metrics.csv", index=False)
    with sqlite3.connect(DB) as con:
        con.executescript((ROOT / "sql" / "schema.sql").read_text())
        metrics_df.to_sql("model_metrics", con, if_exists="replace", index=False)

    latest_fold = metrics_df[metrics_df["fold"] == HOLDOUT_FOLDS[-1][0]]
    print("Model evaluation (latest 28-day holdout):")
    for _, row in latest_fold.iterrows():
        star = " [CHAMPION]" if row["is_champion"] else ""
        print(f"  {row['model']}: WAPE={row['holdout_wape_pct']:.2f}% | MAE={row['holdout_mae']:.2f}{star}")


def generate_forecasts(horizon_days: int = HORIZON_DAYS) -> None:
    """Generate recursive 28-day forecasts and inventory order recommendations into SQLite."""
    champ_path = MODELS / "champion_model.joblib"
    if not champ_path.exists():
        train_model()

    artifact = joblib.load(champ_path)
    model = artifact["model"]
    champion_name = artifact["champion_name"]
    feature_cols = artifact["columns"]
    category_maps = artifact["category_maps"]
    weather_climatology = artifact["weather_climatology"]

    sales, stores, products, weather, festivals, promos = _read_core_from_sqlite()
    sales["date"] = pd.to_datetime(sales["date"])
    last_date = sales["date"].max()
    run_date_str = datetime.now().strftime("%Y-%m-%d")

    # Build dense store x sku grid for all active pairs
    pairs = pd.MultiIndex.from_product(
        [sorted(stores["store_id"].unique()), sorted(products["sku_id"].unique())],
        names=["store_id", "sku_id"],
    ).to_frame(index=False)

    # Extract trailing 35 days of history per store-SKU as rolling buffer
    hist_start = last_date - pd.Timedelta(days=34)
    recent = sales[sales["date"] >= hist_start].sort_values(["store_id", "sku_id", "date"])

    # Create full daily matrix of size (n_pairs, 35) indexed by date for vectorized lags
    hist_dates = pd.date_range(hist_start, last_date, freq="D")
    piv = (
        recent.pivot_table(index=["store_id", "sku_id"], columns="date", values="units_sold", aggfunc="mean")
        .reindex(index=pd.MultiIndex.from_frame(pairs), columns=hist_dates)
    )
    # Forward-fill then fallback to store-SKU overall median for sparse dates
    sku_hist_stats = (
        sales.groupby(["store_id", "sku_id"])["units_sold"]
        .agg(median="median", std="std", mean="mean")
        .reindex(pd.MultiIndex.from_frame(pairs))
    )
    row_fallback = sku_hist_stats["median"].fillna(sales["units_sold"].median()).to_numpy()[:, None]
    buf = piv.ffill(axis=1).bfill(axis=1).to_numpy()
    nan_mask = np.isnan(buf)
    if nan_mask.any():
        buf = np.where(nan_mask, row_fallback, buf)

    # Latest known closing stock per store-SKU
    latest_stock_series = (
        sales.dropna(subset=["closing_stock"])
        .sort_values("date")
        .groupby(["store_id", "sku_id"])["closing_stock"]
        .last()
        .reindex(pd.MultiIndex.from_frame(pairs))
    )
    fallback_stock = (sku_hist_stats["mean"].fillna(5.0) * 1.5).round(0)
    on_hand = latest_stock_series.fillna(fallback_stock).to_numpy().copy()

    promos_dt = promos.copy()
    promos_dt["date"] = pd.to_datetime(promos_dt["date"])

    forecast_rows: list[pd.DataFrame] = []
    naive_rows: list[pd.DataFrame] = []
    rec_rows: list[pd.DataFrame] = []

    prod_meta = pairs.merge(products[["sku_id", "perishable", "shelf_life_days"]], on="sku_id", how="left")
    perishable_arr = prod_meta["perishable"].fillna(0).astype(int).to_numpy()
    shelf_life_arr = prod_meta["shelf_life_days"].fillna(365).astype(int).to_numpy()
    lead_time_arr = np.where(perishable_arr == 1, 1.0, 2.0)

    for step in range(1, horizon_days + 1):
        target_dt = last_date + pd.Timedelta(days=step)
        target_str = target_dt.strftime("%Y-%m-%d")

        day_frame = pairs.copy()
        day_frame["date"] = target_dt

        # Attach planned promotions for target_dt
        day_promos = promos_dt[promos_dt["date"] == target_dt][["store_id", "sku_id", "discount_pct"]]
        day_frame = day_frame.merge(day_promos, on=["store_id", "sku_id"], how="left")
        day_frame["discount_pct"] = day_frame["discount_pct"].fillna(0.0)
        day_frame["on_promo"] = (day_frame["discount_pct"] > 0).astype(int)

        # Vectorized lags & rolling stats from rolling buffer (columns ordered oldest -> newest)
        day_frame["lag_1"] = buf[:, -1]
        day_frame["lag_7"] = buf[:, -7]
        day_frame["lag_14"] = buf[:, -14]
        day_frame["lag_28"] = buf[:, -28]
        day_frame["rolling_mean_7"] = buf[:, -7:].mean(axis=1)
        day_frame["rolling_mean_14"] = buf[:, -14:].mean(axis=1)
        day_frame["rolling_mean_28"] = buf[:, -28:].mean(axis=1)
        day_frame["rolling_std_7"] = buf[:, -7:].std(axis=1, ddof=1)
        day_frame["rolling_std_28"] = buf[:, -28:].std(axis=1, ddof=1)

        day_frame = _attach_context_features(
            day_frame, stores, products, weather, festivals, weather_climatology
        )
        day_frame, _ = _encode_categories(day_frame, category_maps=category_maps)

        X_day = day_frame[feature_cols].fillna(0.0)
        pred = np.maximum(0.0, model.predict(X_day))
        pred_round = np.round(pred, 2)
        naive_pred = np.round(np.maximum(0.0, buf[:, -7]), 2)

        # Append prediction to buffer for recursive next-day lags
        buf = np.column_stack([buf[:, 1:], pred])

        forecast_rows.append(
            pd.DataFrame(
                {
                    "run_date": run_date_str,
                    "target_date": target_str,
                    "store_id": pairs["store_id"],
                    "sku_id": pairs["sku_id"],
                    "model": champion_name,
                    "forecast_units": pred_round,
                }
            )
        )
        naive_rows.append(
            pd.DataFrame(
                {
                    "run_date": run_date_str,
                    "target_date": target_str,
                    "store_id": pairs["store_id"],
                    "sku_id": pairs["sku_id"],
                    "model": "Seasonal Naive (Lag-7)",
                    "forecast_units": naive_pred,
                }
            )
        )

        # Inventory policy: 95% service level (z=1.645), shelf-life cap on perishables
        sigma = np.maximum(day_frame["rolling_std_28"].to_numpy(), np.maximum(1.0, 0.25 * pred))
        safety_stock = 1.645 * sigma * np.sqrt(lead_time_arr)
        safety_stock = np.where(perishable_arr == 1, np.minimum(safety_stock, pred * 1.25), safety_stock)
        safety_stock = np.round(safety_stock, 2)

        target_stock = pred * lead_time_arr + safety_stock
        raw_order = np.maximum(0.0, np.ceil(target_stock - on_hand))
        max_perishable_stock = np.maximum(pred, 1.0) * np.minimum(shelf_life_arr, 4)
        rec_order = np.where(
            perishable_arr == 1,
            np.minimum(raw_order, np.maximum(0.0, np.ceil(max_perishable_stock - on_hand))),
            raw_order,
        )
        on_hand = np.maximum(0.0, on_hand + rec_order - pred)

        rec_rows.append(
            pd.DataFrame(
                {
                    "run_date": run_date_str,
                    "target_date": target_str,
                    "store_id": pairs["store_id"],
                    "sku_id": pairs["sku_id"],
                    "forecast_units": pred_round,
                    "safety_stock": safety_stock,
                    "recommended_order": rec_order,
                }
            )
        )

    forecasts_df = pd.concat(forecast_rows + naive_rows, ignore_index=True)
    recs_df = pd.concat(rec_rows, ignore_index=True)

    with sqlite3.connect(DB) as con:
        con.executescript((ROOT / "sql" / "schema.sql").read_text())
        forecasts_df.to_sql("forecasts", con, if_exists="replace", index=False)
        recs_df.to_sql("order_recommendations", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS idx_forecasts_date ON forecasts(target_date, store_id, sku_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_recs_date ON order_recommendations(target_date, store_id, sku_id)")

    forecasts_df[forecasts_df["model"] == champion_name].to_csv(REPORTS / "forecast_28d.csv", index=False)
    recs_df.to_csv(REPORTS / "order_recommendations_28d.csv", index=False)
    print(
        f"Generated {horizon_days}-day forecasts ({len(forecasts_df):,} rows across champion + baseline) "
        f"and {len(recs_df):,} order recommendations using {champion_name}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FreshCart Demand Intelligence Pipeline")
    parser.add_argument("step", choices=["load", "train", "forecast", "all"])
    args = parser.parse_args()

    if args.step == "load":
        to_sqlite()
    elif args.step == "train":
        train_model()
    elif args.step == "forecast":
        generate_forecasts()
    elif args.step == "all":
        to_sqlite()
        train_model()
        generate_forecasts()


if __name__ == "__main__":
    main()
