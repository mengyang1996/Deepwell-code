import os
import pandas as pd
import numpy as np

# ==========================================================
# Configuration
# ==========================================================
# Input files (The ones with the exact weather appended)
FILE_1 = "/home/kdd1/mtseng/data/Agri/datasets/cows2026_processed_csv_v1/COMBINED_ALL_COWS_1min_with_exact_weather.csv"
FILE_2 = "/home/kdd1/mtseng/data/Agri/datasets/cows_processed_csv_v7/COMBINED_ALL_COWS_1min_with_exact_weather.csv"

# ==========================================================
# Scientific Calculations
# ==========================================================
def calculate_thi(row):
    """Calculates Cattle THI using the formula from Hahn et al. (2009) [Reference 17]."""
    temp_c = row['temperature_C']
    rh = row['relative_humidity_%']
    
    if pd.isna(temp_c) or pd.isna(rh):
        return np.nan
        
    # Standard THI Formula (Reference 17)
    return (1.8 * temp_c + 32) - ((0.55 - 0.005 * rh) * (1.8 * temp_c - 26))

def categorize_thi(thi_val):
    """Categorizes the THI value based on the Livestock Weather Safety Index."""
    if pd.isna(thi_val):
        return "Unknown"
    elif thi_val <= 74:
        return "Normal"
    elif 75 <= thi_val <= 78:
        return "Alert"
    elif 79 <= thi_val <= 83:
        return "Danger"
    else:
        return "Emergency"

def calculate_wct(row):
    """
    Calculates metric Wind Chill Temperature (WCTc).
    Valid only for T <= 10C (50F) and V > 4.8 km/h (3 mph).
    """
    temp_c = row['temperature_C']
    wind_knots = row['wind_speed_knots']
    
    if pd.isna(temp_c) or pd.isna(wind_knots):
        return np.nan
    
    # Conversions
    wind_kmh = wind_knots * 1.852
    wind_mph = wind_knots * 1.15078
    temp_f = (temp_c * 9/5) + 32
    
    # Enforce Wind Chill constraints (<= 50F and > 3mph)
    if temp_f <= 50 and wind_mph > 3:
        wct_c = 13.12 + 0.6215 * temp_c - 11.362 * (wind_kmh ** 0.16) + 0.396 * temp_c * (wind_kmh ** 0.16)
        return wct_c
    else:
        # If conditions aren't met, the "wind chill" is simply the ambient temperature
        return temp_c

# ==========================================================
# Main Processing Pipeline
# ==========================================================
def process_aggregations(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"\n--- Processing {os.path.basename(file_path)} ---")
    
    # 1. Load the 1-minute data
    df = pd.read_csv(file_path)
    
    # 2. Create a proper Datetime index for resampling
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    
    # 3. Calculate New Indices
    print("   Calculating THI, THI Categories, and Wind Chill (WCT)...")
    df['THI'] = df.apply(calculate_thi, axis=1)
    df['THI_Category'] = df['THI'].apply(categorize_thi)
    df['WCT_C'] = df.apply(calculate_wct, axis=1)
    
    # Define how to aggregate the columns. 
    # We want the MEAN for numeric data, and we'll keep the FIRST instance of categorical/string data.
    agg_dict = {
        'Date': 'first',
        'Time': 'first',
        'weather_raw_time': 'first',
        'THI_Category': 'first' # Keeps the category from the start of the time block
    }
    
    # Dynamically add all numeric columns to be averaged (mean)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        agg_dict[col] = 'mean'

    # 4. Create 5-Minute Averages
    print("   Generating 5-minute averages...")
    df_5min = df.groupby('Cow_ID').resample('5min', on='Datetime').agg(agg_dict).reset_index()
    
    # Overwrite the 'Time' column to reflect the new aggregated block time
    df_5min['Time'] = df_5min['Datetime'].dt.strftime('%H:%M:%S')
    df_5min = df_5min.drop(columns=['Datetime'])
    
    out_5min = file_path.replace("_1min_with_exact_weather.csv", "_5min_averaged.csv")
    df_5min.to_csv(out_5min, index=False)
    print(f"   -> Saved: {out_5min}")

    # 5. Create 1-Hour Averages
    print("   Generating 1-hour averages...")
    df_1hr = df.groupby('Cow_ID').resample('1h', on='Datetime').agg(agg_dict).reset_index()
    
    # Overwrite the 'Time' column to reflect the new aggregated block time
    df_1hr['Time'] = df_1hr['Datetime'].dt.strftime('%H:%M:%S')
    df_1hr = df_1hr.drop(columns=['Datetime'])
    
    out_1hr = file_path.replace("_1min_with_exact_weather.csv", "_1hr_averaged.csv")
    df_1hr.to_csv(out_1hr, index=False)
    print(f"   -> Saved: {out_1hr}")

# ==========================================================
# Execution Trigger
# ==========================================================
if __name__ == "__main__":
    process_aggregations(FILE_1)
    process_aggregations(FILE_2)
    print("\n--- All Aggregations Complete! ---")