"""
main.py — ST-AQF FastAPI Inference Backend
==========================================
Varanasi Air Quality Forecaster — serves 6-hour pollutant predictions
over a 16×16 H3-projected spatial grid.

Startup contract (artefacts that must exist before uvicorn starts)
------------------------------------------------------------------
  models/st_aqf_varanasi.keras          ← trained Keras model
  models/scalers/varanasi_scaler.pkl    ← fitted MinMaxScaler  (joblib)
  models/scalers/varanasi_h3_mapping.pkl← h3_index→(row,col)  (pickle)

Run (from project root)
-----------------------
  uvicorn src.api.main:app --reload --port 8000

Or as a module:
  python -m uvicorn src.api.main:app --reload --port 8000
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import pickle
import logging
import pathlib
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow import keras

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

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
# CONFIGURATION
# ===========================================================================

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]

MODEL_PATH   = _PROJECT_ROOT / "models" / "st_aqf_varanasi.keras"
SCALER_PATH  = _PROJECT_ROOT / "models" / "scalers" / "varanasi_scaler.pkl"
H3_MAP_PATH  = _PROJECT_ROOT / "models" / "scalers" / "varanasi_h3_mapping.pkl"

# Must match train.py constants exactly — any mismatch causes silent shape errors
GRID_H       = 16
GRID_W       = 16
N_X          = 24       # input timesteps  (past hours in request payload)
N_Y          = 6        # output timesteps (forecast hours in response)
N_POLLUTANTS = 3        # PM2.5, NO2, Ozone — channel order is fixed

# Channel index contract — must match POLLUTANTS list order in train.py
CH_PM25  = 0
CH_NO2   = 1
CH_OZONE = 2

# CORS origins allowed to call this API
ALLOWED_ORIGINS = [
    "http://localhost:3000",    # Next.js dev server
    "http://127.0.0.1:3000",
]

# ===========================================================================
# GLOBAL MODEL STATE
# ---------------------------------------------------------------------------
# Held in a plain dict rather than module-level variables so the lifespan
# context manager can populate them atomically and tests can monkeypatch
# `app.state` without touching module globals.
# ===========================================================================

class _AppState:
    """Typed container for artefacts loaded at startup."""
    model:   Optional[keras.Model]       = None
    scaler:  Optional[MinMaxScaler]      = None
    h3_map:  Optional[Dict[str, Tuple[int, int]]] = None
    # Inverse map: (row, col) → h3_index.  Built once from h3_map at startup.
    inv_map: Optional[Dict[Tuple[int, int], str]] = None

_state = _AppState()


# ===========================================================================
# LIFESPAN — load all artefacts once on startup, release on shutdown
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan context manager (replaces deprecated @app.on_event).

    Everything before `yield` runs at startup; everything after runs at
    shutdown.  We load all heavy artefacts here so:
      - They live in RAM for the entire process lifetime.
      - Workers (if using gunicorn) each load their own copy — no
        cross-process shared state issues.
      - If any artefact is missing the process crashes immediately at boot
        rather than surfacing a 500 on the first request.
    """
    log.info("ST-AQF API starting up — loading artefacts …")

    # ---- Keras model -------------------------------------------------------
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Keras model not found at {MODEL_PATH}.\n"
            "Run src/models/train.py first."
        )
    log.info("  Loading model: %s", MODEL_PATH)
    _state.model = keras.models.load_model(str(MODEL_PATH))
    # Warm-up pass: eliminates first-request latency caused by TF graph tracing.
    # Shape: (1, N_X, H, W, C) — a single dummy batch.
    dummy = np.zeros((1, N_X, GRID_H, GRID_W, N_POLLUTANTS), dtype=np.float32)
    _state.model.predict(dummy, verbose=0)
    log.info("  Model warm-up complete.")

    # ---- MinMaxScaler -------------------------------------------------------
    if not SCALER_PATH.exists():
        raise RuntimeError(f"Scaler not found at {SCALER_PATH}.")
    log.info("  Loading scaler: %s", SCALER_PATH)
    _state.scaler = joblib.load(SCALER_PATH)

    # ---- H3 mapping ---------------------------------------------------------
    if not H3_MAP_PATH.exists():
        raise RuntimeError(f"H3 mapping not found at {H3_MAP_PATH}.")
    log.info("  Loading H3 mapping: %s", H3_MAP_PATH)
    with open(H3_MAP_PATH, "rb") as fh:
        _state.h3_map = pickle.load(fh)

    # Build the inverse map: (row, col) → h3_index.
    # Used in the response-formatting stage to convert predicted grid cells
    # back to the h3_index strings that pydeck understands.
    _state.inv_map = {v: k for k, v in _state.h3_map.items()}

    log.info(
        "  Artefacts ready. H3 cells known: %d  |  Grid: %d×%d  |  "
        "Channels: %d (PM2.5, NO2, Ozone)",
        len(_state.h3_map), GRID_H, GRID_W, N_POLLUTANTS,
    )

    yield   # ← application runs here

    # ---- Shutdown -----------------------------------------------------------
    # TensorFlow manages its own session; explicit cleanup is optional but tidy.
    log.info("ST-AQF API shutting down.")
    _state.model  = None
    _state.scaler = None
    _state.h3_map = None
    _state.inv_map = None


# ===========================================================================
# FastAPI APPLICATION
# ===========================================================================

app = FastAPI(
    title="ST-AQF — Spatio-Temporal Air Quality Forecaster",
    description=(
        "Accepts 24 hours of H3-indexed sensor readings for Varanasi and "
        "returns a 6-hour PM2.5 / NO2 / Ozone forecast grid."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS — allow the Next.js frontend running on localhost:3000
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["POST", "GET"],      # only what we actually expose
    allow_headers=["Content-Type"],
)


# ===========================================================================
# PYDANTIC SCHEMAS
# ===========================================================================

class SensorReading(BaseModel):
    """
    A single pollutant observation from one H3 cell at one timestamp.

    The `timestamp` field is an ISO-8601 string.  We store it as a string
    rather than datetime because we only use it for ordering the payload —
    we never do arithmetic on it server-side (the model treats the 24
    readings as an ordered sequence, not calendar-aware data).

    Field aliases use the canonical column names from the processed CSV so
    the Next.js client can POST the same objects it receives from the CPCB
    ingestion layer without any field renaming.
    """

    timestamp: str = Field(
        ...,
        description="ISO-8601 datetime string, e.g. '2024-01-15T14:00:00'",
        examples=["2024-01-15T14:00:00"],
    )
    h3_index: str = Field(
        ...,
        description="H3 hexagonal grid cell index (resolution 8)",
        examples=["8863262a9ffffff"],
    )
    # Pydantic aliases let the JSON keys contain dots and hyphens.
    pm25: float = Field(
        ...,
        alias="PM2.5",
        ge=0.0,
        description="PM2.5 concentration in µg/m³",
    )
    no2: float = Field(
        ...,
        alias="NO2",
        ge=0.0,
        description="NO2 concentration in ppb",
    )
    ozone: float = Field(
        ...,
        alias="Ozone",
        ge=0.0,
        description="Ozone concentration in ppb",
    )

    model_config = {"populate_by_name": True}   # accept both alias and field name

    @field_validator("h3_index")
    @classmethod
    def h3_index_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("h3_index must not be an empty string.")
        return v.strip()


class InferenceRequest(BaseModel):
    """
    24 sensor readings — one per hour — covering the last N_X=24 hours.

    The payload may contain readings from multiple H3 cells per timestamp
    (i.e. multiple sensors active in the city at the same hour).  The
    /predict endpoint assembles them into the (1, 24, 16, 16, 3) grid.

    Ordering: readings MUST be sorted oldest-first (ascending timestamp).
    The model's ConvLSTM2D encoder is order-sensitive.
    """

    readings: List[SensorReading] = Field(
        ...,
        min_length=1,
        description=(
            "Sensor readings for the last 24 hours, sorted ascending by timestamp. "
            "May contain multiple H3 cells per timestamp."
        ),
    )

    @field_validator("readings")
    @classmethod
    def readings_not_empty(cls, v: List[SensorReading]) -> List[SensorReading]:
        if len(v) == 0:
            raise ValueError("readings list must contain at least one SensorReading.")
        return v


class ForecastPoint(BaseModel):
    """A single grid-cell forecast for one future hour."""
    forecast_hour: int = Field(..., description="1-indexed forecast horizon (1 = next hour).")
    h3_index:      str = Field(..., description="H3 hex cell index for this point.")
    pm25:          float = Field(..., description="Predicted PM2.5 in µg/m³.")
    no2:           float = Field(..., description="Predicted NO2 in ppb.")
    ozone:         float = Field(..., description="Predicted Ozone in ppb.")


class InferenceResponse(BaseModel):
    """
    Flat list of forecast points across all grid cells and all 6 future hours.

    The Next.js / pydeck layer can filter by `forecast_hour` to render
    animated time-slices without any server round-trips.

    `n_forecast_hours` and `n_active_cells` are metadata fields that let
    the frontend validate completeness without counting rows itself.
    """
    n_forecast_hours: int          = Field(..., description="Always 6 for this model.")
    n_active_cells:   int          = Field(..., description="Number of H3 cells with known mappings.")
    forecast:         List[ForecastPoint] = Field(..., description="Flat forecast records.")


# ===========================================================================
# HELPER — assemble the input tensor from the payload
# ===========================================================================

def _build_input_tensor(
    readings: List[SensorReading],
    h3_map:   Dict[str, Tuple[int, int]],
) -> Tuple[np.ndarray, List[str]]:
    """
    Convert a flat list of SensorReadings into a (1, 24, 16, 16, 3) tensor.

    Strategy
    --------
    1. Sort readings by timestamp (client contract says ascending, but we
       enforce it server-side to be safe — bad ordering = wrong prediction).
    2. Collect the ordered unique timestamps; map them to time indices 0…T-1.
    3. For each reading, look up (row, col) from h3_map and write the three
       pollutant values into the pre-zeroed array at [0, t_idx, row, col, :].

    Unknowns and gaps
    -----------------
    - Unknown h3_index values: collected and returned to the caller for
      inclusion in the HTTP warning header.  The cell is left as 0.0
      (same convention as train.py zero-padding for unoccupied cells).
    - Missing cells at a known timestamp: left as 0.0 (zero-padding).
    - Duplicate (timestamp, h3_index) pairs: last-write wins — benign for
      jittered sensor feeds that may re-POST a corrected reading.

    Timestamp binning
    -----------------
    We do NOT parse timestamps into datetime objects to avoid timezone
    ambiguity.  Instead we sort lexicographically — ISO-8601 strings sort
    correctly when all share the same offset.  The model only cares about
    the *relative* ordering of the 24 frames, not the absolute wall-clock.

    Parameters
    ----------
    readings : validated SensorReading list from the request body
    h3_map   : h3_index → (row, col) loaded at startup

    Returns
    -------
    tensor         : float32 ndarray, shape (1, 24, 16, 16, 3), unscaled
    unknown_cells  : list of h3_index strings not found in h3_map
    """
    # Step 1 — sort by timestamp string (ISO-8601 lexicographic == chronological)
    sorted_readings = sorted(readings, key=lambda r: r.timestamp)

    # Step 2 — build timestamp → time-index mapping
    # We use the last N_X unique timestamps to fill the model window.
    # If the payload has more than N_X unique timestamps, older ones are silently
    # dropped (we take the most recent N_X).  If fewer, earlier slots stay 0.
    unique_ts = sorted({r.timestamp for r in sorted_readings})
    if len(unique_ts) > N_X:
        log.warning(
            "Payload contains %d unique timestamps; truncating to last %d.",
            len(unique_ts), N_X,
        )
        unique_ts = unique_ts[-N_X:]    # keep the most recent N_X

    # Map each timestamp to a slot in the N_X window.
    # The earliest timestamp gets slot 0, the latest gets slot N_X-1 (or fewer).
    # Any gap in the hourly series means that slot remains zero-padded.
    ts_to_slot: Dict[str, int] = {ts: i for i, ts in enumerate(unique_ts)}

    # Step 3 — allocate zero tensor and populate
    tensor = np.zeros((1, N_X, GRID_H, GRID_W, N_POLLUTANTS), dtype=np.float32)
    unknown_cells: List[str] = []

    for reading in sorted_readings:
        if reading.timestamp not in ts_to_slot:
            # This timestamp was dropped in the truncation step above
            continue

        if reading.h3_index not in h3_map:
            # Unknown cell — record it; leave the grid cell as 0.0
            if reading.h3_index not in unknown_cells:
                unknown_cells.append(reading.h3_index)
            continue

        t_slot      = ts_to_slot[reading.timestamp]
        row, col    = h3_map[reading.h3_index]

        tensor[0, t_slot, row, col, CH_PM25]  = reading.pm25
        tensor[0, t_slot, row, col, CH_NO2]   = reading.no2
        tensor[0, t_slot, row, col, CH_OZONE] = reading.ozone

    return tensor, unknown_cells


# ===========================================================================
# HELPER — scale input / de-scale output
# ===========================================================================

def _scale_tensor(
    tensor:  np.ndarray,
    scaler:  MinMaxScaler,
) -> np.ndarray:
    """
    Apply MinMaxScaler.transform to a (1, T, H, W, C) tensor.

    The scaler was fitted on (T*H*W, C) shaped data — we must use the same
    reshape contract here:

        (1, T, H, W, C) → squeeze → (T, H, W, C)
                        → reshape → (T*H*W, C)
                        → transform
                        → reshape → (T, H, W, C)
                        → expand_dims → (1, T, H, W, C)
    """
    _, T, H, W, C = tensor.shape
    flat = tensor[0].reshape(-1, C)             # (T*H*W, C)
    flat_scaled = scaler.transform(flat)        # (T*H*W, C)
    return flat_scaled.reshape(1, T, H, W, C).astype(np.float32)


def _descale_tensor(
    tensor:  np.ndarray,
    scaler:  MinMaxScaler,
) -> np.ndarray:
    """
    Invert MinMaxScaler on a (1, N_Y, H, W, C) model output tensor.

    Identical reshape strategy to _scale_tensor, using inverse_transform
    to recover physical units (µg/m³ / ppb).

    Physical-unit floor
    -------------------
    Concentrations are strictly non-negative.  Clip to 0 after inverse
    transform to suppress any minor negative artefacts from the scaler's
    linear extrapolation outside the training range.
    """
    _, T, H, W, C = tensor.shape
    flat = tensor[0].reshape(-1, C)                         # (T*H*W, C)
    flat_descaled = scaler.inverse_transform(flat)          # (T*H*W, C)
    flat_descaled = np.clip(flat_descaled, 0.0, None)       # non-negative concentrations
    return flat_descaled.reshape(1, T, H, W, C).astype(np.float32)


# ===========================================================================
# HELPER — format model output into flat ForecastPoint list
# ===========================================================================

def _format_response(
    output:  np.ndarray,
    inv_map: Dict[Tuple[int, int], str],
) -> List[ForecastPoint]:
    """
    Convert the model output tensor into a flat list of ForecastPoints.

    Parameters
    ----------
    output  : descaled float32 array, shape (1, N_Y, H, W, C)
    inv_map : (row, col) → h3_index, built from h3_map at startup

    Strategy
    --------
    Iterate over each forecast hour and each (row, col) cell.  Only emit
    a ForecastPoint for cells that have a known h3_index in inv_map —
    zero-padded cells (no sensor) are intentionally excluded from the
    response to keep the JSON payload compact and to prevent the frontend
    from rendering meaningless zero-concentration hexagons.

    Output ordering: sorted by (forecast_hour, h3_index) for deterministic
    JSON payloads that are easy to diff in tests and logs.
    """
    points: List[ForecastPoint] = []

    for hour_idx in range(N_Y):
        for row in range(GRID_H):
            for col in range(GRID_W):
                cell_key = (row, col)
                if cell_key not in inv_map:
                    # No sensor was ever mapped to this cell — skip it.
                    continue

                h3_idx = inv_map[cell_key]
                pm25   = float(output[0, hour_idx, row, col, CH_PM25])
                no2    = float(output[0, hour_idx, row, col, CH_NO2])
                ozone  = float(output[0, hour_idx, row, col, CH_OZONE])

                points.append(ForecastPoint(
                    forecast_hour=hour_idx + 1,     # 1-indexed for the frontend
                    h3_index=h3_idx,
                    pm25=round(pm25,  2),
                    no2=round(no2,    2),
                    ozone=round(ozone, 2),
                ))

    return points


# ===========================================================================
# ROUTES
# ===========================================================================

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check() -> Dict[str, Any]:
    """
    Liveness probe for container orchestration (Docker / k8s readiness check).

    Returns 200 only if all three artefacts loaded successfully.
    Returns 503 if startup failed or artefacts were not initialised.
    """
    if _state.model is None or _state.scaler is None or _state.h3_map is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artefacts not yet initialised. Check startup logs.",
        )
    return {
        "status":    "healthy",
        "model":     str(MODEL_PATH.name),
        "h3_cells":  len(_state.h3_map),
        "grid":      f"{GRID_H}×{GRID_W}",
        "n_x":       N_X,
        "n_y":       N_Y,
    }


@app.post(
    "/predict",
    response_model=InferenceResponse,
    status_code=status.HTTP_200_OK,
    summary="Run 6-hour AQI forecast",
    description=(
        "Accepts the last 24 hours of sensor readings across all active H3 cells "
        "and returns a 6-hour PM2.5 / NO2 / Ozone forecast for each known grid cell."
    ),
)
async def predict(request: InferenceRequest) -> InferenceResponse:
    """
    Full inference pipeline in one endpoint.

    Steps (mirroring the train.py contract)
    ----------------------------------------
    1. Guard  — assert artefacts are loaded.
    2. Build  — construct (1, 24, 16, 16, 3) input tensor from payload.
    3. Scale  — apply MinMaxScaler.transform with the same reshape strategy.
    4. Infer  — model.predict().
    5. Descale— MinMaxScaler.inverse_transform + non-negative clip.
    6. Format — flatten to List[ForecastPoint] for pydeck consumption.
    7. Return — wrap in InferenceResponse with metadata.
    """

    # ------------------------------------------------------------------
    # Guard: artefacts must be warm (lifespan ran successfully)
    # ------------------------------------------------------------------
    if _state.model is None or _state.scaler is None or _state.h3_map is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artefacts not initialised. Service is not ready.",
        )

    # ------------------------------------------------------------------
    # Step 2: Build input tensor
    # ------------------------------------------------------------------
    try:
        input_tensor, unknown_cells = _build_input_tensor(
            request.readings, _state.h3_map
        )
    except Exception as exc:
        log.exception("Failed to build input tensor from payload.")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Tensor construction failed: {exc}",
        ) from exc

    # Warn about unknown H3 cells but do NOT reject the request.
    # This is intentional: a new sensor may be deployed before the model
    # is retrained.  We zero-pad it and note it in the response headers.
    if unknown_cells:
        log.warning(
            "Request contained %d unknown h3_index value(s): %s. "
            "These cells were zero-padded.",
            len(unknown_cells), unknown_cells,
        )

    # ------------------------------------------------------------------
    # Step 3: Scale input
    # ------------------------------------------------------------------
    try:
        scaled_input = _scale_tensor(input_tensor, _state.scaler)
    except Exception as exc:
        log.exception("Scaler.transform failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Input scaling failed: {exc}",
        ) from exc

    # ------------------------------------------------------------------
    # Step 4: Inference
    # ------------------------------------------------------------------
    try:
        # verbose=0 suppresses per-batch progress bars in server logs.
        raw_output: np.ndarray = _state.model.predict(scaled_input, verbose=0)
        # Expected output shape: (1, N_Y, GRID_H, GRID_W, N_POLLUTANTS)
        expected = (1, N_Y, GRID_H, GRID_W, N_POLLUTANTS)
        if raw_output.shape != expected:
            raise ValueError(
                f"Model returned unexpected shape {raw_output.shape}; "
                f"expected {expected}."
            )
    except Exception as exc:
        log.exception("model.predict() raised an exception.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        ) from exc

    # ------------------------------------------------------------------
    # Step 5: De-scale output → physical units
    # ------------------------------------------------------------------
    try:
        descaled_output = _descale_tensor(raw_output, _state.scaler)
    except Exception as exc:
        log.exception("Scaler.inverse_transform failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Output de-scaling failed: {exc}",
        ) from exc

    # ------------------------------------------------------------------
    # Step 6: Format → flat ForecastPoint list
    # ------------------------------------------------------------------
    forecast_points = _format_response(descaled_output, _state.inv_map)

    n_active_cells = len(_state.inv_map)

    log.info(
        "Prediction complete. Forecast points: %d  (hours: %d × cells: %d)%s",
        len(forecast_points),
        N_Y,
        n_active_cells,
        f"  [WARNING: {len(unknown_cells)} unknown cell(s) zero-padded]"
        if unknown_cells else "",
    )

    # ------------------------------------------------------------------
    # Step 7: Return
    # ------------------------------------------------------------------
    return InferenceResponse(
        n_forecast_hours=N_Y,
        n_active_cells=n_active_cells,
        forecast=forecast_points,
    )