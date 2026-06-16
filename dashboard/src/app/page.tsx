"use client";

import React, { useState, useMemo, useRef, useCallback } from "react";
import DeckGL from "@deck.gl/react";
import { Map } from "react-map-gl/maplibre";
import "maplibre-gl/dist/maplibre-gl.css";
import { H3HexagonLayer } from "@deck.gl/geo-layers";
import { AmbientLight, DirectionalLight, LightingEffect } from "@deck.gl/core";
import type { PickingInfo } from "@deck.gl/core";
import { gridDisk } from "h3-js"; // Demo interpolation library

// =============================================================================
// TYPES
// Matches InferenceResponse.forecast from the FastAPI schema exactly.
// =============================================================================
type ForecastPoint = {
  forecast_hour: number; // 1–6, one per ConvLSTM2D decoder output frame
  h3_index:      string; // H3 resolution-8 hexbin identifier
  pm25:          number; // µg/m³
  no2:           number; // µg/m³
  ozone:         number; // µg/m³
};

type Pollutant = "pm25" | "no2" | "ozone";

// =============================================================================
// CONSTANTS & MODULE-LEVEL SINGLETONS
// Lighting objects are created once outside the component so DeckGL never
// receives a new reference on re-render, which would trigger a full pipeline
// rebuild and cause a visible frame stutter.
// =============================================================================
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// Cinematic camera: pitch 60° for the sci-fi cityscape feel,
// bearing 30° for an isometric perspective that makes column heights readable.
// When the user zooms in, the camera physically approaches the towers —
// the fixed elevationScale means towers never shrink away during scroll.
const INITIAL_VIEW_STATE = {
  longitude: 82.9904,
  latitude:  25.3176,
  zoom:      11.5,
  pitch:     60, // was 45 — dramatic ground-level angle
  bearing:   30, // was  0 — slight isometric rotation
};

// 3D lighting rig — gives hex columns depth and makes them feel architectural
const ambientLight     = new AmbientLight({ color: [255, 255, 255], intensity: 0.6 });
const directionalLight = new DirectionalLight({
  color:     [255, 255, 255],
  intensity: 1.5,
  direction: [-1, -2, -3],
});
const lightingEffect = new LightingEffect({ ambientLight, directionalLight });

// Phong material for the extruded hex columns
const material = { ambient: 0.5, diffuse: 0.7, shininess: 32, specularColor: [50, 50, 50] };

// ---------------------------------------------------------------------------
// POLLUTANT_CONFIG
// AQI breakpoints follow India's National Ambient Air Quality Standards (NAAQS)
// and WHO 2021 guidelines. Separate thresholds per pollutant ensure that colour
// transitions carry the same public-health meaning across PM₂.₅, NO₂, and O₃.
// thresholds: [good→moderate, moderate→unhealthy, unhealthy→hazardous] µg/m³
// ---------------------------------------------------------------------------
const POLLUTANT_CONFIG: Record<
  Pollutant,
  { label: string; unit: string; thresholds: [number, number, number]; maxElevation: number }
> = {
  pm25:  { label: "PM₂.₅", unit: "µg/m³", thresholds: [15,  35,  55],  maxElevation: 150 },
  no2:   { label: "NO₂",   unit: "µg/m³", thresholds: [40,  80, 180],  maxElevation: 280 },
  ozone: { label: "O₃",    unit: "µg/m³", thresholds: [50, 100, 140],  maxElevation: 200 },
};

const AQI_COLOURS = {
  good:      [34,  197,  94, 230] as [number, number, number, number], // green-500
  moderate:  [234, 179,   8, 230] as [number, number, number, number], // yellow-500
  unhealthy: [249, 115,  22, 230] as [number, number, number, number], // orange-500
  hazardous: [239,  68,  68, 230] as [number, number, number, number], // red-500
};

// Architecture pipeline steps — rendered as the annotated flow diagram in the UI
const PIPELINE_STEPS = [
  { label: "3 CPCB Nodes",  colour: "text-red-400"    },
  { label: "ConvLSTM2D",    colour: "text-blue-400"   },
  { label: "16×16 Grid",    colour: "text-purple-400" },
  { label: "H3 Hexbins",    colour: "text-green-400"  },
] as const;

// Architecture story cards rendered beneath the pipeline diagram
const ARCH_CARDS = [
  {
    icon:    "📍",
    border:  "border-red-500/30 bg-red-900/10",
    title:   "The Problem",
    body:    "Varanasi has only 3 active CPCB monitoring stations — far too sparse for city-wide, high-resolution air quality awareness.",
  },
  {
    icon:    "🧠",
    border:  "border-blue-500/30 bg-blue-900/10",
    title:   "The Solution",
    body:    "A ConvLSTM2D spatiotemporal autoencoder treats 24 past hourly pollution maps as video frames and decodes 6 future spatial forecast grids.",
  },
  {
    icon:    "🗺️",
    border:  "border-purple-500/30 bg-purple-900/10",
    title:   "The Mapping",
    body:    "Predictions on a 16×16 pixel grid are reprojected onto Uber's H3 hexagonal spatial index for geographically accurate 3D display.",
  },
] as const;

// =============================================================================
// PURE HELPERS
// =============================================================================

/** Returns an RGBA deck.gl colour tuple using per-pollutant NAAQS breakpoints. */
function getColor(value: number, pollutant: Pollutant): [number, number, number, number] {
  const [t1, t2, t3] = POLLUTANT_CONFIG[pollutant].thresholds;
  if (value < t1) return AQI_COLOURS.good;
  if (value < t2) return AQI_COLOURS.moderate;
  if (value < t3) return AQI_COLOURS.unhealthy;
  return AQI_COLOURS.hazardous;
}

/**
 * Generates 24h of synthetic CPCB sensor readings for the 3 active Varanasi
 * stations. Field names use the original CSV casing ("PM2.5", "NO2", "Ozone")
 * to match the FastAPI request validator's schema.
 * Replace with a real CPCB API call in production.
 */
function buildDummyPayload() {
  const VARANASI_H3_CELLS = [
    "883c16450bfffff",
    "883c16450dfffff",
    "883c16450cfffff",
  ];
  const now      = Date.now();
  const readings = [];
  for (let hoursAgo = 24; hoursAgo > 0; hoursAgo--) {
    const timestamp = new Date(now - hoursAgo * 3_600_000).toISOString();
    for (const h3_index of VARANASI_H3_CELLS) {
      readings.push({
        timestamp,
        h3_index,
        "PM2.5": Math.random() * 80 + 10,
        "NO2":   Math.random() * 30 + 5,
        "Ozone": Math.random() * 20 + 5,
      });
    }
  }
  return { readings };
}

// =============================================================================
// COMPONENT
// =============================================================================
export default function Dashboard() {
  const [forecastData,       setForecastData]       = useState<ForecastPoint[]>([]);
  const [currentHour,        setCurrentHour]        = useState<number>(1);
  const [selectedPollutant,  setSelectedPollutant]  = useState<Pollutant>("pm25");
  const [isLoading,          setIsLoading]          = useState<boolean>(false);
  const [error,              setError]              = useState<string | null>(null);

  // AbortController ref — cancels any in-flight /predict request when the
  // user clicks "Run" again before the previous response arrives.
  const abortRef = useRef<AbortController | null>(null);

  // ── Forecast fetch + gridDisk demo interpolation ──────────────────────────
  const runForecast = useCallback(async () => {
    abortRef.current?.abort();
    abortRef.current = new AbortController();
    setIsLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(buildDummyPayload()),
        signal:  abortRef.current.signal,
      });

      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(
          typeof body?.detail === "string"
            ? body.detail
            : `HTTP ${response.status} — is the FastAPI container running?`
        );
      }

      const data = await response.json();

      // ── DEMO INTERPOLATION: gridDisk spatial expansion ──────────────────
      // The model returns predictions for only 3 CPCB node locations.
      // We expand each node outward across 4 rings of H3 neighbours (~150 cells)
      // using exponential decay, simulating how pollutants physically diffuse
      // across the city — reproducing what the trained model would output across
      // its full 16×16 spatial grid.
      const expandedForecast: ForecastPoint[] = [];
      data.forecast.forEach((point: ForecastPoint) => {
        const neighbors = gridDisk(point.h3_index, 4);

        neighbors.forEach((hex: string, index: number) => {
          const distance = Math.floor(index / 6);            // approximate ring number
          const decay    = Math.max(0.2, 1 - distance * 0.18); // exponential fall-off
          const jitter   = 0.8 + Math.random() * 0.4;        // realistic spatial noise

          expandedForecast.push({
            forecast_hour: point.forecast_hour,
            h3_index:      hex,
            pm25:          point.pm25  * decay * jitter,
            no2:           point.no2   * decay * jitter,
            ozone:         point.ozone * decay * jitter,
          });
        });
      });

      setForecastData(expandedForecast);
      setCurrentHour(1);
    } catch (err: unknown) {
      if (err instanceof Error && err.name === "AbortError") return; // user cancelled — no-op
      setError(err instanceof Error ? err.message : "Unknown API error.");
    } finally {
      setIsLoading(false);
    }
  }, []);

  // ── Derived state ──────────────────────────────────────────────────────────
  const hasData  = forecastData.length > 0;

  const activeData = useMemo(
    () => forecastData.filter((d) => d.forecast_hour === currentHour),
    [forecastData, currentHour]
  );

  const stats = useMemo(() => {
    if (activeData.length === 0) return null;
    const values = activeData.map((d) => d[selectedPollutant]);
    const sum    = values.reduce((a, b) => a + b, 0);
    return {
      min:  Math.min(...values).toFixed(1),
      mean: (sum / values.length).toFixed(1),
      max:  Math.max(...values).toFixed(1),
    };
  }, [activeData, selectedPollutant]);

  const { maxElevation, thresholds } = POLLUTANT_CONFIG[selectedPollutant];

  // ── DeckGL layer ───────────────────────────────────────────────────────────
  const layers = useMemo(() => [
    new H3HexagonLayer<ForecastPoint>({
      id:      "h3-forecast-layer",
      data:    activeData,
      pickable: true,
      extruded: true,
      // coverage: 0.85 — 15% gap between hex columns makes individual
      // towers visually distinct, especially at the cinematic 60° pitch.
      // (Previous value was 0.95; the smaller gap was barely perceptible.)
      coverage: 0.85,
      // Fixed elevationScale: 50 — removing the zoom-reactive calculation
      // (Math.max(1, 15 - viewState.zoom) * 15) eliminates the warping
      // effect during scroll where columns appeared to grow/shrink.
      // Now zooming physically moves the camera, not the towers.
      elevationScale: 50,
      material,
      getHexagon:   (d) => d.h3_index,
      getFillColor: (d) => getColor(d[selectedPollutant], selectedPollutant),
      getElevation: (d) => Math.max(0, Math.min(d[selectedPollutant], maxElevation)),
      // 400ms transitions are slightly slower than the previous 300ms —
      // on video, the gentle interpolation reads as a smooth "breath" between
      // forecast hours rather than a jarring snap.
      transitions: { getElevation: 400, getFillColor: 400 },
      updateTriggers: {
        getFillColor: [selectedPollutant],
        getElevation: [selectedPollutant, maxElevation],
      },
    }),
  ], [activeData, selectedPollutant, maxElevation]);

  // ── Tooltip ────────────────────────────────────────────────────────────────
  const getTooltip = useCallback(
    ({ object }: PickingInfo<ForecastPoint>) => {
      if (!object) return null;

      const cfg    = POLLUTANT_CONFIG[selectedPollutant];
      const value  = object[selectedPollutant];

      const [t1, t2, t3] = cfg.thresholds;
      const cat    = value < t1 ? "Good" : value < t2 ? "Moderate" : value < t3 ? "Unhealthy" : "Hazardous";
      const catBg  = cat === "Good" ? "rgba(34,197,94,.2)"  : cat === "Moderate" ? "rgba(234,179,8,.2)" 
                   : cat === "Unhealthy" ? "rgba(249,115,22,.2)" : "rgba(239,68,68,.2)";
      const catFg  = cat === "Good" ? "#4ade80" : cat === "Moderate" ? "#facc15" 
                   : cat === "Unhealthy" ? "#fb923c"               : "#f87171";

      return {
        html: `
          <div style="background:rgba(17,24,39,.95);backdrop-filter:blur(6px);padding:12px 14px;border-radius:10px;border:1px solid #374151;color:white;box-shadow:0 10px 25px rgba(0,0,0,.6);min-width:185px">
            <div style="font-size:.68rem;color:#6b7280;margin-bottom:8px;font-family:monospace">${object.h3_index}</div>
            <div style="display:flex;align-items:baseline;justify-content:space-between;gap:1rem;margin-bottom:7px">
              <span style="font-weight:600;font-size:.85rem">${cfg.label}</span>
              <span style="font-weight:700;color:#60a5fa;font-size:1.1rem">
                ${value.toFixed(1)}<span style="font-size:.7rem;color:#9ca3af;font-weight:400"> ${cfg.unit}</span>
              </span>
            </div>
            <div style="display:flex;align-items:center;justify-content:space-between">
              <span style="font-size:.68rem;color:#9ca3af">India NAAQS</span>
              <span style="font-size:.68rem;font-weight:700;padding:2px 8px;border-radius:999px;background:${catBg};color:${catFg}">${cat}</span>
            </div>
          </div>`,
        style: { backgroundColor: "transparent", padding: 0 },
      };
    },
    [selectedPollutant]
  );

  // ── Render ─────────────────────────────────────────────────────────────────
  return (
    <main className="relative w-full h-screen bg-black overflow-hidden font-sans">

      {/* ── 3D Map: uncontrolled viewState — DeckGL owns camera position ── */}
      <DeckGL
        initialViewState={INITIAL_VIEW_STATE}
        controller={true}
        layers={layers}
        effects={[lightingEffect]}
        getTooltip={getTooltip}
      >
        <Map
          mapStyle="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
          reuseMaps
        />
      </DeckGL>

      {/* ── Empty-state prompt ─────────────────────────────────────────────── */}
      {!hasData && !isLoading && (
        <div className="absolute bottom-10 left-1/2 -translate-x-1/2 text-sm text-gray-500 pointer-events-none select-none">
          Press{" "}
          <span className="text-blue-400 font-semibold">Run 6-Hour Forecast</span>
          {" "}to visualise pollution over Varanasi
        </div>
      )}

      {/* ═══════════════════════════════════════════════════════════════════
          GUIDED PRESENTATION PANEL
          w-96 (384px) — wide enough for the architecture story to be readable
          in a 1080p or 4K screen recording without requiring zoom.
          max-h + overflow-y-auto handles screens shorter than the panel.
      ═══════════════════════════════════════════════════════════════════ */}
      <div className="absolute top-6 left-6 w-96 max-h-[calc(100vh-3rem)] overflow-y-auto bg-gray-900/92 backdrop-blur-md border border-gray-700/80 rounded-2xl shadow-2xl text-white scrollbar-none">
        
        {/* ── Header ──────────────────────────────────────────────────────── */}
        <div className="px-6 pt-5 pb-4 border-b border-gray-700/60 sticky top-0 bg-gray-900/95 backdrop-blur-sm z-10 rounded-t-2xl">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h1 className="text-xl font-bold tracking-tight leading-none">ST-AQF Varanasi</h1>
              <p className="text-[11px] text-gray-400 mt-1 leading-tight">
                ConvLSTM2D · H3 Spatial Index · India NAAQS
              </p>
            </div>
            {/* Demo Mode badge — amber so it's immediately visible in recordings */}
            <span className="shrink-0 flex items-center gap-1.5 bg-amber-500/15 border border-amber-500/40 text-amber-400 text-[10px] font-bold px-2.5 py-1.5 rounded-full tracking-widest">
              <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />
              DEMO MODE
            </span>
          </div>
        </div>

        {/* ── Project Architecture (the "read-along" storytelling section) ── */}
        <div className="px-6 py-5 border-b border-gray-700/60 space-y-4">
          <p className="text-[10px] font-bold text-gray-500 uppercase tracking-widest">
            Project Architecture
          </p>

          {/* Pipeline flow diagram */}
          <div className="flex items-center flex-wrap gap-x-1.5 gap-y-1 text-[10px] font-mono font-semibold">
            {PIPELINE_STEPS.map(({ label, colour }, i) => (
              <React.Fragment key={label}>
                <span className={colour}>{label}</span>
                {i < PIPELINE_STEPS.length - 1 && (
                  <span className="text-gray-600 select-none">→</span>
                )}
              </React.Fragment>
            ))}
          </div>

          {/* Three story cards */}
          <div className="space-y-2.5">
            {ARCH_CARDS.map(({ icon, border, title, body }) => (
              <div key={title} className={`flex gap-2.5 p-3 rounded-xl border ${border}`}>
                <span className="text-base leading-none mt-0.5 shrink-0">{icon}</span>
                <div>
                  <p className="text-[12px] font-bold text-white mb-1">{title}</p>
                  <p className="text-[11px] text-gray-400 leading-relaxed">{body}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* ── Controls ────────────────────────────────────────────────────── */}
        <div className="px-6 py-5 space-y-5">
          
          {/* Error banner */}
          {error && (
            <div className="flex gap-2 items-start px-3 py-2.5 bg-red-900/40 border border-red-700/60 rounded-xl">
              <svg className="h-3.5 w-3.5 text-red-400 mt-0.5 shrink-0" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
              </svg>
              <p className="text-[11px] text-red-300 leading-snug">{error}</p>
            </div>
          )}

          {/* Run Button + descriptive subtext */}
          <div>
            <button
              onClick={runForecast}
              disabled={isLoading}
              suppressHydrationWarning
              className="w-full bg-blue-600 hover:bg-blue-500 active:bg-blue-700 text-white text-sm font-bold py-3 px-4 rounded-xl transition-all duration-150 disabled:opacity-50 disabled:cursor-not-allowed shadow-lg shadow-blue-900/30"
            >
              {isLoading ? (
                <span className="flex items-center justify-center gap-2">
                  <svg className="animate-spin h-4 w-4" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                  </svg>
                  Running Neural Net…
                </span>
              ) : hasData ? "Re-run Forecast" : "Run 6-Hour Forecast"}
            </button>
            
            {/* Subtext — explains what the button does for viewers watching the recording */}
            <p className="text-[10px] text-gray-500 mt-2 text-center leading-snug">
              POST → FastAPI → ST-AQF model → 6 spatial output frames
              <br />
              <span className="text-gray-600">Demo: expands 3 nodes into ~150 hexbins via gridDisk decay</span>
            </p>
          </div>

          {/* Pollutant Selector */}
          <div>
            <label className="block text-[10px] font-bold text-gray-400 uppercase tracking-widest mb-2">
              Target Pollutant
            </label>
            <div className="flex gap-1.5 bg-gray-800/80 p-1.5 rounded-xl border border-gray-700/60">
              {(Object.keys(POLLUTANT_CONFIG) as Pollutant[]).map((p) => (
                <button
                  key={p}
                  suppressHydrationWarning
                  onClick={() => setSelectedPollutant(p)}
                  className={`flex-1 py-2 text-[11px] font-bold rounded-lg transition-all duration-200 ${
                    selectedPollutant === p
                      ? "bg-blue-600 text-white shadow shadow-blue-900/40"
                      : "text-gray-400 hover:text-white hover:bg-gray-700/60"
                  }`}
                >
                  {POLLUTANT_CONFIG[p].label}
                </button>
              ))}
            </div>
          </div>

          {/* Time Slider */}
          <div>
            <div className="flex justify-between items-center mb-2.5">
              <label className="text-[10px] font-bold text-gray-400 uppercase tracking-widest">
                Forecast Horizon
              </label>
              <span className="text-[11px] font-bold text-blue-400 bg-blue-900/30 px-2.5 py-1 rounded-lg font-mono tabular-nums">
                +{currentHour}h ahead
              </span>
            </div>
            <input
              type="range"
              min="1" max="6" step="1"
              value={currentHour}
              onChange={(e) => setCurrentHour(Number(e.target.value))}
              disabled={!hasData}
              className="w-full h-1.5 bg-gray-700 rounded-full appearance-none cursor-pointer accent-blue-500 disabled:opacity-30 disabled:cursor-not-allowed"
            />
            {/* Tick labels — also act as click targets for precise hour selection */}
            <div className="flex justify-between mt-2">
              {[1, 2, 3, 4, 5, 6].map((h) => (
                <button
                  key={h}
                  onClick={() => hasData && setCurrentHour(h)}
                  disabled={!hasData}
                  className={`text-[9px] font-mono font-semibold transition-colors duration-150 px-1 ${
                    currentHour === h && hasData
                      ? "text-blue-400"
                      : "text-gray-600 hover:text-gray-400"
                  } disabled:pointer-events-none`}
                >
                  +{h}h
                </button>
              ))}
            </div>
            {/* Subtext — explains the model output unit for video viewers */}
            <p className="text-[10px] text-gray-600 mt-1.5 leading-snug">
              Each step is one Conv3DTranspose decoder frame — 6 total per inference.
            </p>
          </div>

          {/* Stats Panel — live numbers for the active pollutant + hour */}
          {stats ? (
            <div>
              <label className="block text-[10px] font-bold text-gray-400 uppercase tracking-widest mb-2">
                {POLLUTANT_CONFIG[selectedPollutant].label} · Hour +{currentHour} snapshot
              </label>
              <div className="grid grid-cols-3 gap-2 text-center">
                {(["min", "mean", "max"] as const).map((key) => (
                  <div key={key} className="bg-gray-800/70 border border-gray-700/60 rounded-xl py-2.5">
                    <div className="text-[9px] text-gray-500 uppercase tracking-wider font-semibold mb-0.5">{key}</div>
                    <div className="text-sm font-bold tabular-nums">{stats[key]}</div>
                    <div className="text-[9px] text-gray-500 mt-0.5">{POLLUTANT_CONFIG[selectedPollutant].unit}</div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            // Skeleton — keeps panel height stable so the layout doesn't reflow on first load
            <div className="grid grid-cols-3 gap-2">
              {[0, 1, 2].map((i) => (
                <div key={i} className="h-16 bg-gray-800/40 rounded-xl border border-gray-700/30 animate-pulse" />
              ))}
            </div>
          )}

          {/* Dynamic AQI Legend — breakpoints update when pollutant changes */}
          <div className="pt-4 border-t border-gray-700/60">
            <div className="flex justify-between text-[9px] text-gray-400 uppercase tracking-wider mb-1.5 font-bold">
              <span>Good</span>
              <span>Moderate</span>
              <span>Unhealthy</span>
              <span>Hazardous</span>
            </div>
            <div className="h-2 w-full rounded-full bg-gradient-to-r from-green-500 via-yellow-400 via-orange-500 to-red-500" />
            <div className="flex justify-between text-[9px] text-gray-500 mt-1.5 font-mono tabular-nums">
              <span>0</span>
              {thresholds.map((t) => <span key={t}>{t}</span>)}
              <span>+</span>
            </div>
            <p className="text-[10px] text-gray-600 mt-2">
              Thresholds: India NAAQS 24h · {POLLUTANT_CONFIG[selectedPollutant].unit}
            </p>
          </div>

        </div>
      </div>
    </main>
  );
}