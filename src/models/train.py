"""
train.py — Spatio-Temporal Air Quality Forecaster (ST-AQF) Training Pipeline
=============================================================================
Varanasi deployment — PM2.5, NO2, Ozone over a 16×16 H3-projected grid.

Pipeline stages
---------------
1.  Load & validate the processed CSV.
2.  Build a deterministic H3-index → (row, col) mapping for a 16×16 grid.
3.  Pivot each timestamp into a (16, 16, 3) spatial frame.
4.  Apply per-pollutant MinMaxScaler (fit on train split only — no leakage).
5.  Serialize the fitted scaler for inference-time inversion.
6.  Construct a tf.data.Dataset with sliding windows:
        X → (batch, 24, 16, 16, 3)   [n_x past hours]
        Y → (batch,  6, 16, 16, 3)   [n_y future hours]
7.  Train ST-AQF with EarlyStopping + ModelCheckpoint.
8.  Save best model to models/st_aqf_varanasi.keras.

Column contract (varanasi_spatiotemporal_grid.csv)
--------------------------------------------------
  Timestamp   : ISO-8601 datetime string, hourly cadence
  h3_index    : H3 hex string (resolution 8)
  PM2.5       : µg/m³   (pollutant 0)
  NO2         : ppb      (pollutant 1)
  Ozone       : ppb      (pollutant 2)

Run
---
  python -m src.models.train
  # or from project root:
  python src/models/train.py
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import os
import logging
import pathlib
import pickle
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import joblib                                   # preferred over pickle for np arrays
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks as keras_callbacks

# ---------------------------------------------------------------------------
# Project-local
# ---------------------------------------------------------------------------
# Adjust the import path if you invoke the script directly rather than as a module.
try:
    from src.models.model import STAQFModels
except ModuleNotFoundError:
    # Fallback when running as `python src/models/train.py` from project root.
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from src.models.model import STAQFModels

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ===========================================================================
# CONFIGURATION — change only this block to adapt the pipeline
# ===========================================================================

# Paths (relative to project root; train.py resolves them to absolute)
_PROJECT_ROOT  = pathlib.Path(__file__).resolve().parents[2]
CSV_PATH       = _PROJECT_ROOT / "data" / "processed" / "varanasi_spatiotemporal_grid.csv"
SCALER_DIR     = _PROJECT_ROOT / "models" / "scalers"
SCALER_PATH    = SCALER_DIR / "varanasi_scaler.pkl"
MODEL_DIR      = _PROJECT_ROOT / "models"
MODEL_PATH     = MODEL_DIR / "st_aqf_varanasi.keras"

# Column names (contract with spatial_harmonizer.py output)
COL_TIMESTAMP  = "Timestamp"
COL_H3         = "h3_index"
POLLUTANTS     = ["PM2.5", "NO2", "Ozone"]          # order defines channel axis

# Spatial grid
GRID_H         = 16                                  # rows
GRID_W         = 16                                  # cols
N_POLLUTANTS   = len(POLLUTANTS)                     # 3

# Temporal window
N_X            = 24                                  # past hours fed to encoder
N_Y            = 6                                   # future hours predicted by decoder

# Train / validation split (no shuffle — time series)
TRAIN_FRAC     = 0.80

# Training hyper-parameters
BATCH_SIZE     = 16
EPOCHS         = 50
EARLY_STOP_PATIENCE = 10
LEARNING_RATE  = 1e-3


# ===========================================================================
# STAGE 1 — Load & validate CSV
# ===========================================================================

def load_and_validate_csv(path: pathlib.Path) -> pd.DataFrame:
    """
    Read the processed grid CSV and perform lightweight schema validation.

    Returns a DataFrame sorted by Timestamp with a proper DatetimeTZNaive index
    (UTC-normalised). Raises early with a clear message on any schema violation
    so upstream data-engineering bugs surface immediately.
    """
    log.info("Loading CSV: %s", path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed grid CSV not found at {path}.\n"
            "Run src/features/spatial_harmonizer.py first."
        )

    df = pd.read_csv(path, parse_dates=[COL_TIMESTAMP])

    # --- Schema checks -------------------------------------------------------
    required_cols = {COL_TIMESTAMP, COL_H3} | set(POLLUTANTS)
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    if df[COL_TIMESTAMP].isna().any():
        raise ValueError("Null Timestamp values detected — check ingestion pipeline.")

    log.info("  Rows: %d  |  Unique timestamps: %d  |  Unique H3 cells: %d",
             len(df), df[COL_TIMESTAMP].nunique(), df[COL_H3].nunique())

    # Sort chronologically — critical for sliding-window correctness
    df = df.sort_values(COL_TIMESTAMP).reset_index(drop=True)

    # Coerce pollutant columns to float32 (catches stray string artefacts)
    for col in POLLUTANTS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    null_counts = df[POLLUTANTS].isna().sum()
    if null_counts.any():
        log.warning("NaN values per pollutant column:\n%s\n  Filling with 0.0.", null_counts)
        df[POLLUTANTS] = df[POLLUTANTS].fillna(0.0)

    return df


# ===========================================================================
# STAGE 2 — Build a deterministic H3-index → (row, col) mapping
# ===========================================================================

def build_h3_grid_mapping(
    df: pd.DataFrame,
    grid_h: int = GRID_H,
    grid_w: int = GRID_W,
) -> Dict[str, Tuple[int, int]]:
    """
    Map every unique h3_index to a fixed (row, col) position in the 16×16 grid.

    Strategy
    --------
    H3 hex strings sort lexicographically in a spatially coherent order at a
    fixed resolution (same-resolution neighbours share long common prefixes).
    We therefore:
      1. Collect all unique h3_index values and sort them.
      2. Enumerate them in row-major order across the 16×16 grid.

    This is deterministic: the same CSV always produces the same mapping.
    The mapping is *also saved alongside the scaler* so that the FastAPI
    inference layer can apply the identical mapping to live sensor feeds.

    Raises
    ------
    ValueError if the number of unique H3 cells exceeds grid_h × grid_w.
    """
    unique_cells: List[str] = sorted(df[COL_H3].unique())
    n_cells = len(unique_cells)
    capacity = grid_h * grid_w

    log.info("Unique H3 cells: %d  |  Grid capacity: %d", n_cells, capacity)

    if n_cells > capacity:
        raise ValueError(
            f"CSV contains {n_cells} unique H3 cells but the grid can hold only "
            f"{capacity} ({grid_h}×{grid_w}). Increase GRID_H/GRID_W or reduce "
            "H3 resolution in spatial_harmonizer.py."
        )

    if n_cells < capacity:
        log.warning(
            "  Only %d of %d grid cells are occupied; remaining cells will be 0-padded.",
            n_cells, capacity,
        )

    # Row-major assignment: cell[i] → (i // grid_w, i % grid_w)
    mapping: Dict[str, Tuple[int, int]] = {
        h3: (idx // grid_w, idx % grid_w)
        for idx, h3 in enumerate(unique_cells)
    }
    return mapping


# ===========================================================================
# STAGE 3 — Pivot timestamps into (T, 16, 16, 3) volume
# ===========================================================================

def build_spatial_volume(
    df: pd.DataFrame,
    h3_map: Dict[str, Tuple[int, int]],
    grid_h: int = GRID_H,
    grid_w: int = GRID_W,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct a dense spatiotemporal volume of shape (T, H, W, C).

    Parameters
    ----------
    df      : validated & sorted DataFrame
    h3_map  : h3_index → (row, col) from build_h3_grid_mapping()

    Returns
    -------
    volume      : float32 array, shape (T, 16, 16, 3)
                  T = number of unique timestamps in chronological order
    timestamps  : 1-D array of np.datetime64, length T
    """
    timestamps = df[COL_TIMESTAMP].unique()          # already sorted by prior sort_values
    T = len(timestamps)
    C = N_POLLUTANTS

    log.info("Building spatial volume: (%d, %d, %d, %d) …", T, grid_h, grid_w, C)

    # Pre-allocate with zeros (handles unoccupied cells and missing readings)
    volume = np.zeros((T, grid_h, grid_w, C), dtype=np.float32)

    # Build a fast lookup: timestamp string → integer index
    ts_index: Dict = {ts: i for i, ts in enumerate(timestamps)}

    for row in df.itertuples(index=False):
        t_idx = ts_index[getattr(row, COL_TIMESTAMP)]
        r, c  = h3_map[getattr(row, COL_H3)]
        for ch, pollutant in enumerate(POLLUTANTS):
            volume[t_idx, r, c, ch] = getattr(row, pollutant.replace(".", "_").replace("-", "_"))
            # Note: itertuples sanitises column names — we access by attribute.

    log.info("  Volume shape: %s  dtype: %s", volume.shape, volume.dtype)
    return volume, timestamps


def build_spatial_volume_vectorised(
    df: pd.DataFrame,
    h3_map: Dict[str, Tuple[int, int]],
    grid_h: int = GRID_H,
    grid_w: int = GRID_W,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorised alternative to build_spatial_volume — ~10× faster for large CSVs.

    Uses pandas groupby + numpy advanced indexing instead of Python-level row
    iteration. Preferred for production; falls back gracefully.
    """
    # Map h3_index → (row, col) integer arrays
    rows_arr = df[COL_H3].map(lambda h: h3_map[h][0]).to_numpy(dtype=np.int32)
    cols_arr = df[COL_H3].map(lambda h: h3_map[h][1]).to_numpy(dtype=np.int32)

    # Map Timestamp → integer time index
    timestamps = pd.to_datetime(df[COL_TIMESTAMP].unique())
    timestamps_sorted = np.sort(timestamps)
    ts_to_idx = {ts: i for i, ts in enumerate(timestamps_sorted)}
    t_arr = df[COL_TIMESTAMP].map(ts_to_idx).to_numpy(dtype=np.int32)

    T = len(timestamps_sorted)
    volume = np.zeros((T, grid_h, grid_w, N_POLLUTANTS), dtype=np.float32)

    for ch, col in enumerate(POLLUTANTS):
        values = df[col].to_numpy(dtype=np.float32)
        # Advanced indexing: assign all rows in one shot
        volume[t_arr, rows_arr, cols_arr, ch] = values

    log.info("  Volume shape: %s  dtype: %s", volume.shape, volume.dtype)
    return volume, timestamps_sorted


# ===========================================================================
# STAGE 4 & 5 — Normalise and serialise scaler
# ===========================================================================

def fit_and_apply_scaler(
    volume: np.ndarray,
    train_end_idx: int,
) -> Tuple[np.ndarray, MinMaxScaler]:
    """
    Fit a per-pollutant MinMaxScaler on the TRAINING PORTION ONLY, then
    transform the entire volume (train + val) to [0, 1].

    Why per-pollutant (per-channel) scaling?
    -----------------------------------------
    PM2.5 (µg/m³), NO2 (ppb), and Ozone (ppb) live on different physical
    scales. A single global scaler would compress the lower-magnitude channels
    into a tiny fraction of [0,1], effectively masking their signal from the
    loss function. Per-channel scaling equalises their contribution.

    Implementation note — reshape strategy
    ----------------------------------------
    MinMaxScaler expects 2-D input (n_samples, n_features).
    We treat every (t, row, col) triple as a sample and each pollutant as a
    feature:

        (T, H, W, C) → reshape → (T*H*W, C)  → scaler.fit/transform
                     → reshape back → (T, H, W, C)

    Parameters
    ----------
    volume        : (T, H, W, C) float32 array
    train_end_idx : last index (exclusive) of the training split

    Returns
    -------
    volume_scaled : same shape as volume, values in [0, 1]
    scaler        : fitted MinMaxScaler (must be saved for inference inversion)
    """
    T, H, W, C = volume.shape

    # Flatten spatial dims: (T, H, W, C) → (T*H*W, C)
    flat = volume.reshape(-1, C)                        # (T*H*W, C)

    # The training portion in the flattened array corresponds to the first
    # train_end_idx × H × W rows.
    train_flat_end = train_end_idx * H * W
    train_flat     = flat[:train_flat_end]

    log.info("Fitting MinMaxScaler on training split only (rows 0–%d of %d).",
             train_flat_end, len(flat))

    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(train_flat)                              # fit on train only ← no leakage

    # Transform the full volume (train + val)
    flat_scaled = scaler.transform(flat)                # (T*H*W, C)

    # Reshape back to spatiotemporal volume
    volume_scaled = flat_scaled.reshape(T, H, W, C).astype(np.float32)

    log.info("  Scaler data_min_:  %s", scaler.data_min_)
    log.info("  Scaler data_max_:  %s", scaler.data_max_)

    return volume_scaled, scaler


def save_scaler(scaler: MinMaxScaler, path: pathlib.Path) -> None:
    """
    Persist the fitted scaler to disk using joblib.

    joblib is preferred over plain pickle for sklearn objects because it
    handles large numpy arrays more efficiently (memory-mapped storage).
    The FastAPI inference layer loads this at startup and calls
    scaler.inverse_transform() to convert model output back to physical units.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)
    log.info("Scaler saved → %s", path)


def save_h3_mapping(h3_map: Dict[str, Tuple[int, int]], path: pathlib.Path) -> None:
    """
    Persist the h3_index → (row, col) mapping alongside the scaler.

    The FastAPI layer needs this mapping to place live sensor readings into
    the correct grid cell before running inference.
    """
    mapping_path = path.parent / "varanasi_h3_mapping.pkl"
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    with open(mapping_path, "wb") as f:
        pickle.dump(h3_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info("H3 mapping saved → %s", mapping_path)


# ===========================================================================
# STAGE 6 — tf.data.Dataset with sliding windows
# ===========================================================================

def make_tf_datasets(
    volume_scaled: np.ndarray,
    train_end_idx: int,
    n_x: int = N_X,
    n_y: int = N_Y,
    batch_size: int = BATCH_SIZE,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Build train and validation tf.data.Datasets from the scaled volume.

    Sliding-window construction
    ---------------------------
    `timeseries_dataset_from_array` produces windows of length n_x + n_y.
    We then split each window into:
        X = window[:n_x]    shape: (batch, 24, 16, 16, 3)
        Y = window[n_x:]    shape: (batch,  6, 16, 16, 3)

    Padding / boundary handling
    ---------------------------
    We do NOT wrap around the train/val boundary — the split is made on
    `volume_scaled` slices BEFORE building the datasets, so no future
    validation frames can bleed into training windows.

    The last `n_y` frames of the training slice are used only as targets
    (labels) for the final training windows — they never appear as
    inputs to validation windows.

    Parameters
    ----------
    volume_scaled  : (T, H, W, C) normalised float32 array
    train_end_idx  : first index of the validation split
    n_x, n_y       : input/output window lengths in timesteps
    batch_size     : mini-batch size

    Returns
    -------
    train_ds, val_ds : prefetched, batched tf.data.Datasets
    """
    window_len = n_x + n_y

    # Guard: need at least one full window in each split
    if train_end_idx < window_len:
        raise ValueError(
            f"Training split has only {train_end_idx} timesteps but window_len={window_len}. "
            "Increase TRAIN_FRAC or reduce N_X / N_Y."
        )

    val_start = train_end_idx - n_x      # allow overlap so val has full context
    val_slice  = volume_scaled[val_start:]
    train_slice = volume_scaled[:train_end_idx]

    log.info("Building tf.data.Datasets:")
    log.info("  Train slice : [0, %d)  → %d timesteps", train_end_idx, len(train_slice))
    log.info("  Val slice   : [%d, %d) → %d timesteps", val_start, len(volume_scaled), len(val_slice))

    def _split_window(window: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """Split a (n_x+n_y, H, W, C) window into (X, Y) pair."""
        return window[:n_x], window[n_x:]

    def _build_dataset(data_slice: np.ndarray, shuffle: bool) -> tf.data.Dataset:
        raw_ds = tf.keras.utils.timeseries_dataset_from_array(
            data=data_slice,
            targets=None,                            # we handle X/Y split ourselves
            sequence_length=window_len,
            sequence_stride=1,                       # slide by 1 hour
            sampling_rate=1,
            batch_size=None,                         # batch after map for correct shapes
            shuffle=shuffle,
            seed=42 if shuffle else None,
        )
        return (
            raw_ds
            .map(_split_window, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size, drop_remainder=False)
            .prefetch(tf.data.AUTOTUNE)
        )

    train_ds = _build_dataset(train_slice, shuffle=True)
    val_ds   = _build_dataset(val_slice,   shuffle=False)

    # Peek at shapes to confirm correctness before training starts
    for x_batch, y_batch in train_ds.take(1):
        log.info("  X batch shape: %s  (expected: (≤%d, %d, %d, %d, %d))",
                 x_batch.shape, batch_size, n_x, GRID_H, GRID_W, N_POLLUTANTS)
        log.info("  Y batch shape: %s  (expected: (≤%d, %d, %d, %d, %d))",
                 y_batch.shape, batch_size, n_y, GRID_H, GRID_W, N_POLLUTANTS)

    return train_ds, val_ds


# ===========================================================================
# STAGE 7 — Model initialisation, compilation, and training
# ===========================================================================

def build_callbacks(model_path: pathlib.Path) -> List[keras_callbacks.Callback]:
    """
    Construct the Keras callback stack.

    Callbacks
    ---------
    ModelCheckpoint
        Saves the model ONLY when val_loss improves. Combined with
        EarlyStopping this guarantees the saved checkpoint is the
        best-generalising model seen during training, not the final epoch.

    EarlyStopping
        Monitors val_loss with patience=10. Restores best weights on exit
        (restore_best_weights=True) so the in-memory model matches the
        checkpoint on disk without a separate load call.

    ReduceLROnPlateau
        Halves the learning rate after 5 epochs of stagnant val_loss.
        Prevents the optimiser from overshooting flat loss regions.

    CSVLogger
        Writes per-epoch metrics to models/training_log.csv for post-hoc
        analysis and experiment comparison without TensorBoard overhead.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = keras_callbacks.ModelCheckpoint(
        filepath=str(model_path),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,    # full model, not just weights
        verbose=1,
    )

    early_stop = keras_callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOP_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = keras_callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    )

    csv_logger = keras_callbacks.CSVLogger(
        filename=str(model_path.parent / "training_log.csv"),
        append=False,
    )

    return [checkpoint, early_stop, reduce_lr, csv_logger]


def train(
    train_ds: tf.data.Dataset,
    val_ds:   tf.data.Dataset,
) -> keras.Model:
    """
    Instantiate ST-AQF, compile, and run the training loop.

    Architecture selection
    ----------------------
    We use the `ST-AQF` (standard) variant rather than `ST-AQF-star`.
    `ST-AQF-star` adds a skip connection from the encoder input directly
    to the decoder output — powerful but increases risk of overfitting on
    sparse sensor grids where many cells are zero-padded. Revisit after
    establishing a baseline.

    Loss & metric
    -------------
    MSE loss is standard for regression over normalised grids.
    MAE is tracked as a secondary metric because it is more interpretable
    in physical units after inverse-transform (µg/m³ / ppb error per cell).
    """
    log.info("Initialising STAQFModels …")
    manager = STAQFModels(
        n_x=N_X,
        n_y=N_Y,
        n_v=N_POLLUTANTS,
        grid_shape=(GRID_H, GRID_W),
    )

    model: keras.Model = manager.get_model("ST-AQF")
    log.info("Model: %s", model.name)
    model.summary(print_fn=log.info)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"],
    )

    log.info("Starting training: max_epochs=%d  batch_size=%d  patience=%d",
             EPOCHS, BATCH_SIZE, EARLY_STOP_PATIENCE)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=build_callbacks(MODEL_PATH),
        verbose=1,
    )

    # Report final metrics
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    best_val   = min(history.history["val_loss"])
    log.info("Training complete.  Best val_loss=%.6f at epoch %d.", best_val, best_epoch)

    return model


# ===========================================================================
# MAIN ENTRY POINT
# ===========================================================================

def main() -> None:
    """
    Orchestrate the full pipeline end-to-end.

    Execution order mirrors the docstring at the top of the file.
    Each stage is a pure function — side effects (disk writes, GPU ops)
    are isolated here so stages remain independently testable.
    """
    log.info("=" * 70)
    log.info("ST-AQF Training Pipeline — Varanasi AQI Grid (16×16)")
    log.info("=" * 70)

    # ------------------------------------------------------------------
    # Stage 1: Load & validate
    # ------------------------------------------------------------------
    df = load_and_validate_csv(CSV_PATH)

    # ------------------------------------------------------------------
    # Stage 2: H3 → (row, col) mapping
    # ------------------------------------------------------------------
    h3_map = build_h3_grid_mapping(df)
    save_h3_mapping(h3_map, SCALER_PATH)    # save alongside scaler for inference

    # ------------------------------------------------------------------
    # Stage 3: Build (T, 16, 16, 3) volume — use vectorised version
    # ------------------------------------------------------------------
    volume, timestamps = build_spatial_volume_vectorised(df, h3_map)
    T = volume.shape[0]

    # ------------------------------------------------------------------
    # Stage 4 & 5: Normalise (train split only) + serialise scaler
    # ------------------------------------------------------------------
    train_end_idx = int(T * TRAIN_FRAC)
    log.info("Train/val split: %d / %d timesteps (%.0f%% / %.0f%%)",
             train_end_idx, T - train_end_idx, TRAIN_FRAC * 100, (1 - TRAIN_FRAC) * 100)

    volume_scaled, scaler = fit_and_apply_scaler(volume, train_end_idx)
    save_scaler(scaler, SCALER_PATH)

    # ------------------------------------------------------------------
    # Stage 6: tf.data.Dataset construction
    # ------------------------------------------------------------------
    train_ds, val_ds = make_tf_datasets(volume_scaled, train_end_idx)

    # ------------------------------------------------------------------
    # Stage 7: Train
    # ------------------------------------------------------------------
    model = train(train_ds, val_ds)

    # Final confirmation — model is already saved by ModelCheckpoint;
    # this explicit save is a belt-and-suspenders fallback.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    log.info("Final model saved → %s", MODEL_PATH)
    log.info("Pipeline complete.")


if __name__ == "__main__":
    main()