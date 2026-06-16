# ST-AQF Varanasi: Spatio-Temporal Air Quality Forecaster

An end-to-end Machine Learning pipeline for high-resolution air quality forecasting in Varanasi.

Varanasi currently relies on only 3 official Central Pollution Control Board (CPCB) continuous monitoring stations. This project bridges the data gap by using a **ConvLSTM2D neural network** to perform spatiotemporal interpolation, projecting sparse sensor data onto a dense 16×16 spatial grid indexed via **Uber's H3 Hexagonal Indexing**.

---

## 🚀 The Architecture

The pipeline is structured to handle data from raw ingestion to 3D visualization:

1. **Ingestion & Spatial Harmonizer**: Downloads raw CPCB data and maps sensor coordinates to H3 hexbins.
2. **Model Inference**: A `ConvLSTM2D` spatiotemporal model accepts 24 hours of sequence history to predict a 6-hour forecast grid.
3. **FastAPI Backend**: Serves predictions via a high-performance, asynchronous API, built for low-latency inference.
4. **3D Dashboard**: A Next.js frontend using `Deck.GL` and `MapLibre` to render the hexagonal grid in 3D, providing intuitive visual feedback on AQI trends.

---

## 🛠 Tech Stack

- **Deep Learning**: TensorFlow, Keras (ConvLSTM2D architecture)
- **Backend**: FastAPI, Uvicorn, Pydantic
- **Frontend**: Next.js (App Router), Deck.GL, MapLibre, Tailwind CSS
- **Data Science**: NumPy, Pandas, Scikit-Learn, Uber H3
- **Infrastructure**: Docker, Docker Compose (Multi-stage production builds)

---

## How it works

**Training (`train.py`)**
- Loads a processed CSV of hourly `(Timestamp, h3_index, PM2.5, NO2, Ozone)` records and validates the schema.
- Builds a deterministic `h3_index → (row, col)` mapping onto a 16×16 grid by sorting unique H3 cells lexicographically and assigning them row-major (same-resolution H3 cells with shared prefixes land close together spatially).
- Pivots the data into a dense `(T, 16, 16, 3)` spatio-temporal volume, zero-padding any grid cell with no sensor.
- Fits a per-pollutant `MinMaxScaler` on the training split only (no leakage), since PM2.5 (µg/m³) and NO2/Ozone (ppb) live on very different scales.
- Builds sliding-window `tf.data.Dataset`s: 24-hour input windows (`X`) mapped to 6-hour target windows (`Y`), with a non-overlapping chronological train/validation split.
- Trains a ConvLSTM2D-based model (the "ST-AQF" variant, defined in `src/models/model.py`) with Adam, MSE loss, and MAE tracked as a secondary metric, using `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau` callbacks.
- Persists three artefacts needed for inference: the trained Keras model, the fitted scaler, and the H3-to-grid mapping.

**Inference (`main.py`)**
- A FastAPI service loads the model, scaler, and H3 mapping once at startup (via a `lifespan` context manager) and runs a warm-up prediction to avoid first-request latency.
- `POST /predict` accepts the last 24 hours of sensor readings (one or more H3 cells per timestamp), reconstructs the `(1, 24, 16, 16, 3)` input tensor, scales it, runs inference, and inverse-transforms the output back into physical units (clipped to be non-negative).
- The response is a flat, sorted list of forecast points — one per `(forecast_hour, h3_index)` pair — covering only grid cells with a known sensor mapping, keeping the payload compact.
- Unknown H3 cells in a request are zero-padded and logged as warnings rather than rejected, so new sensors can come online before the model is retrained.
- `GET /health` reports readiness and basic model metadata for container orchestration probes.

---

## 📋 Project Structure

```
st-aqf-pipeline/
├── src/
│   ├── api/
│   │   └── main.py          # FastAPI inference service
│   ├── models/
│   │   ├── train.py         # Training pipeline
│   │   └── model.py         # STAQFModels — ConvLSTM2D architecture definitions
│   └── features/
│       └── spatial_harmonizer.py   # Raw CPCB ingestion → H3-indexed CSV
├── data/
│   └── processed/
│       └── varanasi_spatiotemporal_grid.csv
├── dashboard/                  # Next.js frontend
├── models/                     # Keras .keras model & joblib scalers
│   ├── st_aqf_varanasi.keras
│   └── scalers/
│       ├── varanasi_scaler.pkl
│       └── varanasi_h3_mapping.pkl
├── Dockerfile.api               # FastAPI container configuration
└── docker-compose.yml           # Orchestration
```

## Configuration contract

The grid dimensions, sequence lengths, and channel order are shared constants between training and inference and must stay in sync:

| Constant | Value | Meaning |
|---|---|---|
| `GRID_H × GRID_W` | 16 × 16 | Spatial grid size |
| `N_X` | 24 | Input hours (encoder window) |
| `N_Y` | 6 | Forecast hours (decoder window) |
| `N_POLLUTANTS` | 3 | Channels: PM2.5, NO2, Ozone (fixed order) |

## 📦 Quick Start

This project is fully containerized. Ensure you have [Docker](https://www.docker.com/) installed.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kavyamtomriddle/st-aqf-varanasi.git
   cd st-aqf-pipeline
   ```

2. **Spin up the stack:**
   ```bash
   docker-compose up --build
   ```

3. **Access the Dashboard:**
   Open `http://localhost:3000` in your browser.

### Running the API directly

```bash
uvicorn src.api.main:app --reload --port 8000
```

The model, scaler, and H3 mapping must already exist under `models/` (run `train.py` first) — the service fails fast at startup if any artefact is missing.

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "readings": [
      {
        "timestamp": "2024-01-15T14:00:00",
        "h3_index": "8863262a9ffffff",
        "PM2.5": 85.2,
        "NO2": 22.1,
        "Ozone": 18.4
      }
    ]
  }'
```

Readings must be sorted ascending by timestamp and may include multiple H3 cells per hour; the API also enforces ordering server-side as a safety net.

---

Developed by Hitkavyam |
