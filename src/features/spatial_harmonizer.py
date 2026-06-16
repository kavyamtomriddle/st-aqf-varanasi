import pandas as pd
import h3
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

class SpatialHarmonizer:
    def __init__(self, resolution=8):
        """
        Initializes the harmonizer. 
        H3 Resolution 8 creates hexbins of roughly 0.73 sq km, 
        which perfectly mimics the 500x500m grid from the ST-AQF baseline.
        """
        self.resolution = resolution
        # Setup geolocator to find missing Lat/Lon coordinates
        self.geolocator = Nominatim(user_agent="st_aqf_pipeline")
        # Rate limit to prevent getting blocked by the geocoding API
        self.geocode = RateLimiter(self.geolocator.geocode, min_delay_seconds=1)
        self.coord_cache = {}

    def get_coordinates(self, location_name, city):
        """Fetches Lat/Lon using OpenStreetMap based on the station's text location."""
        query = f"{location_name}, {city}, India"
        
        if query in self.coord_cache:
            return self.coord_cache[query]
            
        print(f"  -> Geocoding coordinates for: {query}")
        try:
            location = self.geocode(query)
            if location:
                coords = (location.latitude, location.longitude)
                self.coord_cache[query] = coords
                return coords
            else:
                # Fallback to city center if specific station location fails
                print(f"     [!] Station not found. Defaulting to {city} center.")
                city_loc = self.geocode(f"{city}, India")
                return (city_loc.latitude, city_loc.longitude) if city_loc else (None, None)
        except Exception as e:
            print(f"     [Error] Geocoding failed: {e}")
            return (None, None)

    def harmonize(self, telemetry_df, stations_info_df, city="Varanasi"):
        """
        Maps point-sensor telemetry data into the H3 spatial grid.
        """
        print("\n[Harmonizer] Starting Spatiotemporal Gridding...")
        df = telemetry_df.copy()
        
        # 1. Map station IDs to their text locations
        # Ensure file_names match the station_id format (no .csv extension)
        stations_info_df['station_id'] = stations_info_df['file_name'].str.replace('.csv', '', regex=False)
        location_map = dict(zip(stations_info_df['station_id'], stations_info_df['station_location']))
        
        # 2. Attach coordinates and H3 indices to the dataframe
        h3_indices = []
        
        # We only need to geocode each unique station once
        unique_stations = df['station_id'].unique()
        station_h3_map = {}
        
        for station in unique_stations:
            loc_name = location_map.get(station, "")
            lat, lon = self.get_coordinates(loc_name, city)
            
            if lat and lon:
                # Convert Lat/Lon to H3 Hexbin ID
                hex_id = h3.latlng_to_cell(lat, lon, self.resolution)
                station_h3_map[station] = hex_id
            else:
                station_h3_map[station] = None
                
        # Apply the mapped H3 IDs to the full dataset
        df['h3_index'] = df['station_id'].map(station_h3_map)
        
        # Drop rows where we couldn't resolve a spatial location
        df = df.dropna(subset=['h3_index'])
        
        # 3. Aggregate data by Time and Spatial Grid (Hexbin)
        # If two sensors fall in the same hexbin, we average their readings
        df = df.reset_index()
        spatiotemporal_grid = df.groupby(['Timestamp', 'h3_index'])[['PM2.5', 'NO2', 'Ozone']].mean().reset_index()
        
        # Set Timestamp back as the index for time-series modeling
        spatiotemporal_grid.set_index('Timestamp', inplace=True)
        
        print("[Harmonizer] Spatiotemporal grid construction complete.")
        return spatiotemporal_grid

# ---------------------------------------------------------
# Execution Block: Connecting Loader to Harmonizer
# ---------------------------------------------------------
if __name__ == "__main__":
    import kagglehub
    import os
    import sys
    
    # Import our loader from the previous step
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
    from src.ingestion.cpcb_loader import CPCBDataLoader
    
    # 1. Ingest Data
    data_dir = kagglehub.dataset_download("abhisheksjha/time-series-air-quality-data-of-india-2010-2023")
    loader = CPCBDataLoader(data_dir=data_dir)
    stations_info = loader.load_stations_info()
    raw_telemetry = loader.pipeline(city_name="Varanasi", target_pollutants=['PM2.5', 'NO2', 'Ozone'])
    
    # 2. Harmonize Data
    if raw_telemetry is not None:
        harmonizer = SpatialHarmonizer(resolution=8)
        grid_data = harmonizer.harmonize(raw_telemetry, stations_info, city="Varanasi")
        
        print("\n--- Final Spatiotemporal Dataset ---")
        print(grid_data.head())
        print(f"Total Grid Records: {len(grid_data)}")
        
        # Save the finalized dataset
        output_path = "./data/processed/varanasi_spatiotemporal_grid.csv"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        grid_data.to_csv(output_path)
        print(f"\nData successfully saved to {output_path}. Ready for ML Modeling!")