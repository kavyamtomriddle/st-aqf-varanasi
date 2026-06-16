import os
import pandas as pd
import numpy as np

class CPCBDataLoader:
    def __init__(self, data_dir):
        """
        Initializes the loader with the path to the raw dataset directory.
        Expects 'stations_info.csv' and individual station files (e.g., 'AP001.csv') 
        to be present inside this directory.
        """
        self.data_dir = data_dir
        self.stations_info_path = os.path.join(data_dir, "stations_info.csv")
        self.stations_df = None

    def load_stations_info(self):
        """Loads and caches the master stations configuration file."""
        if not os.path.exists(self.stations_info_path):
            raise FileNotFoundError(f"Could not find master stations file at {self.stations_info_path}")
        self.stations_df = pd.read_csv(self.stations_info_path)
        return self.stations_df

    def get_city_files(self, city_name="Varanasi"):
        """Filters the station metadata to retrieve filenames belonging to a specific city."""
        if self.stations_df is None:
            self.load_stations_info()
        
        # Case-insensitive filtering for the target city
        city_mask = self.stations_df['city'].str.lower() == city_name.lower()
        city_stations = self.stations_df[city_mask]
        
        if city_stations.empty:
            print(f"[Warning] No stations found for city: {city_name}")
            return []
        
        # Extract associated filenames (ensuring extensions are handled uniformly)
        files = city_stations['file_name'].tolist()
        return [f if f.endswith('.csv') else f"{f}.csv" for f in files]

    def process_station_file(self, file_name, target_pollutants=['PM2.5', 'NO2', 'Ozone']):
        """
        Loads an individual station telemetry file, standardizes timestamps,
        and extracts selected target pollutant columns.
        """
        file_path = os.path.join(self.data_dir, file_name)
        if not os.path.exists(file_path):
            print(f"[Skipping] File not found: {file_path}")
            return None
        
        # Load raw station telemetry
        df = pd.read_csv(file_path)
        
        # Map the dataset's 'From Date' column to a standard datetime index
        # The dataset uses a 'From Date' and 'To Date' setup for hourly intervals
        if 'From Date' in df.columns:
            df['Timestamp'] = pd.to_datetime(df['From Date'])
        elif 'DateTime' in df.columns:
            df['Timestamp'] = pd.to_datetime(df['DateTime'])
        else:
            # Fallback configuration if schema varies across files
            df['Timestamp'] = pd.to_datetime(df.iloc[:, 0])

        df.set_index('Timestamp', inplace=True)
        
        # Dynamically identify matching columns irrespective of specific unit suffixes (e.g., 'PM2.5 (ug/m3)')
        selected_cols = {}
        for pollutant in target_pollutants:
            matched_col = [c for c in df.columns if pollutant.lower() in c.lower()]
            if matched_col:
                selected_cols[matched_col[0]] = pollutant
        
        if not selected_cols:
            print(f"[Warning] None of the target pollutants found in {file_name}")
            return None
            
        df_filtered = df[list(selected_cols.keys())].rename(columns=selected_cols)
        
        # Coerce values to floating numbers, handling any string-based flags or null characters
        for col in df_filtered.columns:
            df_filtered[col] = pd.to_numeric(df_filtered[col], errors='coerce')
            
        # Resample the index to an absolute hourly grid to account for missing sequence intervals
        df_filtered = df_filtered.resample('1h').mean()
        
        # Track the originating station ID for spatial positioning downstream
        df_filtered['station_id'] = os.path.splitext(file_name)[0]
        
        return df_filtered

    def pipeline(self, city_name="Varanasi", target_pollutants=['PM2.5', 'NO2', 'Ozone']):
        """Runs the entire ingestion loop across all regional stations for the city."""
        files = self.get_city_files(city_name)
        processed_dfs = []
        
        for f in files:
            print(f"[Processing] Parsing station file: {f}")
            station_df = self.process_station_file(f, target_pollutants)
            if station_df is not None:
                processed_dfs.append(station_df)
                
        if not processed_dfs:
            print(f"[Error] Complete pipeline failure. No data parsed for {city_name}.")
            return None
            
        # Combine dataframes from all local tracking locations
        combined_df = pd.concat(processed_dfs, axis=0)
        return combined_df

# Quick testing execution block
if __name__ == "__main__":
    import kagglehub
    
    print("Downloading dataset via KaggleHub...")
    # This downloads the dataset and returns the exact path where it is stored locally
    DATA_DIRECTORY = kagglehub.dataset_download("abhisheksjha/time-series-air-quality-data-of-india-2010-2023")
    
    print(f"Dataset securely downloaded to: {DATA_DIRECTORY}")
    
    # Pass the dynamic kaggle path into our loader
    loader = CPCBDataLoader(data_dir=DATA_DIRECTORY)
    
    # Target PM2.5, NO2, and Ozone as specified in your setup objectives
    final_data = loader.pipeline(city_name="Varanasi", target_pollutants=['PM2.5', 'NO2', 'Ozone'])
    
    if final_data is not None:
        print("\n--- Pipeline Executed Successfully ---")
        print(final_data.head())
        print(f"\nTotal Hourly Records Extracted: {len(final_data)}")
        
        # Optional: Save this processed, city-specific dataframe to your local processed folder
        # final_data.to_csv("./data/processed/varanasi_cpcb_cleaned.csv")