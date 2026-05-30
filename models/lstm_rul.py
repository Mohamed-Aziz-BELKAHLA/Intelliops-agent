"""
models/lstm_rul.py
------------------
LSTM deep learning model for Remaining Useful Life (RUL) prediction on
NASA CMAPSS FD001 data.

Architecture
------------
  Input (30 cycles × 14 sensors)
    → LSTM(64, return_sequences=True)
    → Dropout(0.2)
    → LSTM(32)
    → Dense(1)

Usage
-----
  # Train from the command line:
  python models/lstm_rul.py [--epochs N] [--batch-size N] [--patience N]

  # Import from other modules:
  from models.lstm_rul import build_model, prepare_sequences, predict_sequence
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# 14 sensors that carry diagnostic information for FD001 (single-condition).
# Sensors 5, 6, and 16 are near-constant in FD001 and are excluded here.
LSTM_SENSORS: list[str] = [
    "sensor_2",  "sensor_3",  "sensor_4",  "sensor_7",  "sensor_8",
    "sensor_9",  "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]

SEQ_LEN    = 30                    # input window: 30 cycles
N_FEATURES = len(LSTM_SENSORS)    # 14
RUL_CAP    = 125                   # piecewise-linear RUL target cap (CMAPSS standard)

MODEL_PATH  = _ROOT / "models" / "lstm_model.keras"
SCALER_PATH = _ROOT / "models" / "lstm_scaler.joblib"

# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_model(seq_len: int = SEQ_LEN, n_features: int = N_FEATURES):
    """Return a compiled Keras LSTM model.

    Architecture:
      LSTM(64, return_sequences=True) → Dropout(0.2) → LSTM(32) → Dense(1)
    """
    from tensorflow import keras  # lazy import — TF is slow to load

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(seq_len, n_features)),
            keras.layers.LSTM(64, return_sequences=True),
            keras.layers.Dropout(0.2),
            keras.layers.LSTM(32),
            keras.layers.Dense(1),
        ],
        name="lstm_rul",
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_sequences(
    df: pd.DataFrame,
    seq_len: int = SEQ_LEN,
    sensor_cols: list[str] | None = None,
    rul_col: str = "rul",
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding-window sequences from a multi-engine DataFrame.

    For each engine, every row t ≥ seq_len yields one sample:
      X[i] = scaled sensor values at cycles [t-seq_len : t]  → shape (seq_len, n_features)
      y[i] = RUL at cycle t                                   → scalar

    Engines with fewer than seq_len cycles are skipped.

    Parameters
    ----------
    df:          DataFrame with columns engine_id, cycle, sensor_*, rul.
    seq_len:     Sliding-window length (default 30).
    sensor_cols: Sensor column names to include. Defaults to LSTM_SENSORS.
    rul_col:     Name of the RUL target column.

    Returns
    -------
    X : float32 array of shape (n_samples, seq_len, n_features)
    y : float32 array of shape (n_samples,)
    """
    if sensor_cols is None:
        sensor_cols = LSTM_SENSORS

    X_parts, y_parts = [], []

    for _, group in df.groupby("engine_id"):
        group = group.sort_values("cycle").reset_index(drop=True)
        feats   = group[sensor_cols].to_numpy(dtype=np.float32)
        targets = group[rul_col].to_numpy(dtype=np.float32)

        for t in range(seq_len, len(group)):
            X_parts.append(feats[t - seq_len : t])
            y_parts.append(targets[t])

    if not X_parts:
        raise ValueError(
            f"No sequences produced. Make sure engines have ≥ {seq_len} cycles."
        )

    return np.array(X_parts, dtype=np.float32), np.array(y_parts, dtype=np.float32)


def fit_scaler(df: pd.DataFrame, sensor_cols: list[str] | None = None) -> MinMaxScaler:
    """Fit and return a MinMaxScaler on the given sensor columns."""
    if sensor_cols is None:
        sensor_cols = LSTM_SENSORS
    scaler = MinMaxScaler()
    scaler.fit(df[sensor_cols])
    return scaler


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def train(
    epochs: int = 50,
    batch_size: int = 64,
    validation_split: float = 0.15,
    patience: int = 5,
    model_path: Path = MODEL_PATH,
    scaler_path: Path = SCALER_PATH,
    dataset: str = "FD001",
    verbose: int = 1,
) -> dict:
    """Load data from PostgreSQL, train the LSTM model, and persist artefacts.

    Steps
    -----
    1. Query FD001 engine data from PostgreSQL.
    2. Fit a MinMaxScaler on the 14 LSTM sensor columns.
    3. Cap RUL at RUL_CAP (piecewise-linear target).
    4. Build (X, y) sliding-window sequences.
    5. Train with EarlyStopping + ReduceLROnPlateau.
    6. Save model (.keras) and scaler (.joblib).

    Returns
    -------
    dict with keys epochs_trained, val_rmse, val_mae.
    """
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")

    from db.connection import get_engine as get_db_engine
    from sqlalchemy import text
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    log.info("Loading %s sensor data from PostgreSQL …", dataset)
    db = get_db_engine()
    sensor_sql = ", ".join(f"sr.{s}" for s in LSTM_SENSORS)

    with db.connect() as conn:
        df = pd.read_sql(
            text(
                f"SELECT sr.engine_id, sr.cycle, {sensor_sql}, sr.rul "
                f"FROM sensor_readings sr "
                f"JOIN engines e USING (engine_id) "
                f"WHERE e.dataset = :ds "
                f"ORDER BY sr.engine_id, sr.cycle"
            ),
            conn,
            params={"ds": dataset},
        )

    if df.empty:
        raise RuntimeError(
            f"No {dataset} data found. Load the dataset into PostgreSQL first."
        )
    log.info(
        "Loaded %d rows from %d engines (dataset=%s).",
        len(df), df["engine_id"].nunique(), dataset,
    )

    # ------------------------------------------------------------------
    # 2. Scale features
    # ------------------------------------------------------------------
    scaler = fit_scaler(df)
    df[LSTM_SENSORS] = scaler.transform(df[LSTM_SENSORS])
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)
    log.info("Scaler saved → %s", scaler_path)

    # ------------------------------------------------------------------
    # 3. Cap RUL (piecewise-linear target reduces noise at high RUL)
    # ------------------------------------------------------------------
    df["rul"] = df["rul"].clip(upper=RUL_CAP).astype(np.float32)

    # ------------------------------------------------------------------
    # 4. Build sequences
    # ------------------------------------------------------------------
    X, y = prepare_sequences(df, seq_len=SEQ_LEN)
    log.info("Sequences  X: %s   y: %s", X.shape, y.shape)

    # ------------------------------------------------------------------
    # 5. Train
    # ------------------------------------------------------------------
    model = build_model()
    if verbose:
        model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    log.info("Model saved → %s", model_path)

    best_val_loss = float(min(history.history["val_loss"]))
    best_val_mae  = float(min(history.history["val_mae"]))
    n_epochs      = len(history.history["loss"])

    return {
        "epochs_trained": n_epochs,
        "val_rmse":       float(np.sqrt(best_val_loss)),
        "val_mae":        best_val_mae,
        "model_path":     str(model_path),
        "scaler_path":    str(scaler_path),
    }


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

_cache: dict = {}


def load_lstm_artefacts() -> tuple:
    """Load and cache the LSTM model and its scaler.

    Raises FileNotFoundError if the model has not been trained yet.
    """
    if "model" not in _cache:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"LSTM model not found at {MODEL_PATH}. "
                "Run `python models/lstm_rul.py` to train it first."
            )
        if not SCALER_PATH.exists():
            raise FileNotFoundError(
                f"LSTM scaler not found at {SCALER_PATH}. "
                "Re-run `python models/lstm_rul.py` to regenerate it."
            )
        import tensorflow as tf
        _cache["model"]  = tf.keras.models.load_model(str(MODEL_PATH))
        _cache["scaler"] = joblib.load(SCALER_PATH)
        log.info("LSTM model and scaler loaded from %s", MODEL_PATH.parent)

    return _cache["model"], _cache["scaler"]


def predict_sequence(sensor_df: pd.DataFrame) -> float:
    """Predict RUL from a DataFrame of recent sensor readings.

    Accepts any number of rows ≥ 1.  If fewer than SEQ_LEN rows are
    available, the sequence is left-padded with zeros (simulating no prior
    observations).  The returned value is the raw model output in cycles.

    Parameters
    ----------
    sensor_df : DataFrame containing at least the LSTM_SENSORS columns.

    Returns
    -------
    Predicted RUL as a float (cycles).
    """
    model, scaler = load_lstm_artefacts()

    features = sensor_df[LSTM_SENSORS].to_numpy(dtype=np.float32)
    features = scaler.transform(features)

    if len(features) >= SEQ_LEN:
        seq = features[-SEQ_LEN:]
    else:
        pad = np.zeros((SEQ_LEN - len(features), N_FEATURES), dtype=np.float32)
        seq = np.vstack([pad, features])

    pred = model.predict(seq.reshape(1, SEQ_LEN, N_FEATURES), verbose=0)
    return max(0.0, float(pred[0, 0]))   # RUL cannot be negative


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    parser = argparse.ArgumentParser(description="Train IntelliOps LSTM RUL model")
    parser.add_argument("--epochs",     type=int, default=50,   help="max training epochs")
    parser.add_argument("--batch-size", type=int, default=64,   help="mini-batch size")
    parser.add_argument("--patience",   type=int, default=5,    help="early-stopping patience")
    parser.add_argument("--dataset",    type=str, default="FD001", help="CMAPSS dataset")
    args = parser.parse_args()

    metrics = train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        dataset=args.dataset,
    )

    print("\n=== Training Complete ===")
    for k, v in metrics.items():
        print(f"  {k:<18}: {v}")
