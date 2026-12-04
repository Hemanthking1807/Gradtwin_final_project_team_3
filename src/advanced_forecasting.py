"""Embedding-based global LSTM and leakage-safe fixed-origin evaluation helpers.

TensorFlow is imported lazily so the rest of FreshCart remains usable without it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import pandas as pd


@dataclass
class LSTMArtifact:
    model: object
    store_to_idx: dict[str, int]
    sku_to_idx: dict[str, int]
    numeric_columns: list[str]
    sequence_length: int
    target_scale: float


def make_embedding_maps(frame: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    stores = {v: i + 1 for i, v in enumerate(sorted(frame.store_id.astype(str).unique()))}
    skus = {v: i + 1 for i, v in enumerate(sorted(frame.sku_id.astype(str).unique()))}
    return stores, skus  # index 0 is reserved for unknown entities


def build_lstm_model(n_stores: int, n_skus: int, n_numeric: int, sequence_length: int = 28):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install tensorflow-cpu from requirements.txt to train the embedding LSTM") from exc

    sales_in = tf.keras.Input((sequence_length, 1), name="sales_history")
    store_in = tf.keras.Input((1,), dtype="int32", name="store_id")
    sku_in = tf.keras.Input((1,), dtype="int32", name="sku_id")
    numeric_in = tf.keras.Input((n_numeric,), name="known_future_features")
    store_emb = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_stores + 1, min(16, max(4, int(np.ceil(np.sqrt(n_stores + 1))))))(store_in))
    sku_emb = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_skus + 1, min(24, max(4, int(np.ceil(np.sqrt(n_skus + 1))))))(sku_in))
    seq = tf.keras.layers.LSTM(64, dropout=0.15)(sales_in)
    x = tf.keras.layers.Concatenate()([seq, store_emb, sku_emb, numeric_in])
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    out = tf.keras.layers.Dense(1, activation="softplus", name="demand_units")(x)
    model = tf.keras.Model([sales_in, store_in, sku_in, numeric_in], out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae", metrics=["mse"])
    return model


def build_lstm_sequence_model(sequence_length: int = 28):
    """Build a serializable 28-step univariate LSTM forecasting model."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install tensorflow-cpu from requirements.txt to train the LSTM model") from exc

    inputs = tf.keras.Input(shape=(sequence_length, 1), name="sales_history")
    x = tf.keras.layers.LSTM(64, return_sequences=True, dropout=0.1)(inputs)
    x = tf.keras.layers.LSTM(32)(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, name="demand_log1p")(x)
    model = tf.keras.Model(inputs, outputs, name="freshcart_lstm")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


def build_tcn_sequence_model(sequence_length: int = 28, filters: int = 32, kernel_size: int = 3):
    """Build a serializable Temporal Convolutional Network (TCN) with causal dilated residual blocks."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install tensorflow-cpu from requirements.txt to train the TCN model") from exc

    inputs = tf.keras.Input(shape=(sequence_length, 1), name="sales_history")
    x = inputs
    for dilation_rate in (1, 2, 4):
        residual = x if x.shape[-1] == filters else tf.keras.layers.Conv1D(filters, 1, padding="same")(x)
        h = tf.keras.layers.Conv1D(
            filters, kernel_size, padding="causal", dilation_rate=dilation_rate, activation="relu"
        )(x)
        h = tf.keras.layers.Dropout(0.1)(h)
        h = tf.keras.layers.Conv1D(
            filters, kernel_size, padding="causal", dilation_rate=dilation_rate, activation="relu"
        )(h)
        x = tf.keras.layers.Add()([residual, h])
        x = tf.keras.layers.LayerNormalization()(x)

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, name="demand_log1p")(x)
    model = tf.keras.Model(inputs, outputs, name="freshcart_tcn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


def build_nbeats_sequence_model(
    sequence_length: int = 28, num_blocks: int = 3, hidden_units: int = 64
):
    """Build a serializable N-BEATS residual backcast/forecast model."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install tensorflow-cpu from requirements.txt to train the N-BEATS model") from exc

    inputs = tf.keras.Input(shape=(sequence_length, 1), name="sales_history")
    residual = tf.keras.layers.Flatten()(inputs)
    forecast_blocks = []

    for block_idx in range(num_blocks):
        h = tf.keras.layers.Dense(hidden_units, activation="relu", name=f"nbeats_b{block_idx}_fc1")(residual)
        h = tf.keras.layers.Dense(hidden_units, activation="relu", name=f"nbeats_b{block_idx}_fc2")(h)
        backcast = tf.keras.layers.Dense(sequence_length, name=f"nbeats_b{block_idx}_backcast")(h)
        forecast = tf.keras.layers.Dense(1, name=f"nbeats_b{block_idx}_forecast")(h)
        residual = tf.keras.layers.Subtract(name=f"nbeats_b{block_idx}_sub")([residual, backcast])
        forecast_blocks.append(forecast)

    outputs = forecast_blocks[0] if len(forecast_blocks) == 1 else tf.keras.layers.Add(name="demand_log1p")(forecast_blocks)
    model = tf.keras.Model(inputs, outputs, name="freshcart_nbeats")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


def make_supervised_windows(frame: pd.DataFrame, numeric_columns: Sequence[str], sequence_length: int = 28):
    """Create next-day samples; expects a complete daily panel per store-SKU."""
    required = {"date", "store_id", "sku_id", "units_sold", *numeric_columns}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns for LSTM windows: {sorted(missing)}")
    df = frame.copy()
    df["date"] = pd.to_datetime(df.date)
    df = df.sort_values(["store_id", "sku_id", "date"])
    xs, stores, skus, nums, ys, meta = [], [], [], [], [], []
    store_map, sku_map = make_embedding_maps(df)
    for (store, sku), group in df.groupby(["store_id", "sku_id"], sort=False):
        group = group.sort_values("date")
        # Do not bridge gaps: only retain uninterrupted daily sequences.
        dates = group.date.to_numpy()
        values = np.log1p(np.maximum(group.units_sold.to_numpy(dtype=float), 0))
        numeric = group[list(numeric_columns)].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=np.float32)
        for i in range(sequence_length, len(group)):
            if (pd.Timestamp(dates[i]) - pd.Timestamp(dates[i-1])).days != 1:
                continue
            window_dates = pd.to_datetime(dates[i-sequence_length:i])
            if len(window_dates) > 1 and not np.all(np.diff(window_dates.values).astype("timedelta64[D]").astype(int) == 1):
                continue
            xs.append(values[i-sequence_length:i, None])
            stores.append(store_map[str(store)])
            skus.append(sku_map[str(sku)])
            nums.append(numeric[i])
            ys.append(values[i])
            meta.append({"date": dates[i], "store_id": store, "sku_id": sku})
    if not xs:
        raise ValueError("No uninterrupted daily LSTM windows could be created")
    X = {"sales_history": np.asarray(xs, np.float32), "store_id": np.asarray(stores, np.int32),
         "sku_id": np.asarray(skus, np.int32), "known_future_features": np.asarray(nums, np.float32)}
    return X, np.asarray(ys, np.float32), pd.DataFrame(meta), store_map, sku_map


def train_embedding_lstm(frame: pd.DataFrame, numeric_columns: Sequence[str], sequence_length: int = 28,
                         epochs: int = 30, batch_size: int = 512, seed: int = 42) -> LSTMArtifact:
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    X, y, _, store_map, sku_map = make_supervised_windows(frame, numeric_columns, sequence_length)
    model = build_lstm_model(len(store_map), len(sku_map), len(numeric_columns), sequence_length)
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
    model.fit(X, y, epochs=epochs, batch_size=batch_size, validation_split=0.1, shuffle=True,
              callbacks=callbacks, verbose=1)
    return LSTMArtifact(model, store_map, sku_map, list(numeric_columns), sequence_length, 1.0)


def wape(y_true, y_pred) -> float:
    actual = np.asarray(y_true, dtype=float)
    pred = np.maximum(0, np.asarray(y_pred, dtype=float))
    return float(np.abs(actual - pred).sum() / max(actual.sum(), 1.0) * 100)


def fixed_origin_backtest(panel: pd.DataFrame, predict_day, origins: Sequence[str], horizon: int = 28) -> pd.DataFrame:
    """Call predict_day(history, future_date, step) without exposing validation actuals.

    predict_day must return a DataFrame with store_id, sku_id, forecast_units.
    Missing actual dates remain missing; this function never silently converts them to zero.
    """
    data = panel.copy()
    data["date"] = pd.to_datetime(data.date)
    rows = []
    for origin in origins:
        origin = pd.Timestamp(origin)
        history = data[data.date <= origin].copy()
        future = data[(data.date > origin) & (data.date <= origin + pd.Timedelta(days=horizon))].copy()
        for step in range(1, horizon + 1):
            day = origin + pd.Timedelta(days=step)
            pred = predict_day(history.copy(), day, step).copy()
            pred["date"] = day
            actual = future[future.date == day][["store_id", "sku_id", "units_sold"]]
            merged = pred.merge(actual, on=["store_id", "sku_id"], how="inner")
            merged["origin"] = origin
            merged["horizon_day"] = step
            rows.append(merged)
            # Recursive history contains predictions only; actual validation sales are never appended.
            append = pred[["date", "store_id", "sku_id", "forecast_units"]].rename(columns={"forecast_units": "units_sold"})
            append["closing_stock"] = np.nan
            history = pd.concat([history, append[history.columns]], ignore_index=True)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
