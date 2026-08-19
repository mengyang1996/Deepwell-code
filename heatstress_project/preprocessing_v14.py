import pandas as pd
import numpy as np
import os
import re
from pathlib import Path
import utm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION ---
BASE_DIR = Path("/home/kdd1/mtseng/data/Agri/cows")
OUTPUT_CSV_DIR = Path("/home/kdd1/mtseng/data/Agri/cows_processed_csv_v7")
OUTPUT_PLOT_DIR = Path("/home/kdd1/mtseng/data/Agri/cows_processed_plots_v8")
OUTPUT_CSV_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PLOT_DIR.mkdir(parents=True, exist_ok=True)

MAX_SPEED_M_MIN = 84.0 

# --- 2. CORE DATA FUNCTIONS ---
def assign_continuous_datetime(df, filename):
    """Handles midnight crossovers and converts UTC to Local Time (-7h)."""
    time_td = pd.to_timedelta(df['UTCtime'])
    day_rollover = (time_td < time_td.shift(1)).cumsum()
    valid_dates = df['UTCdate'].dropna()
    
    if not valid_dates.empty:
        anchor_idx = valid_dates.index[0]
        anchor_date = pd.to_datetime(valid_dates.iloc[0], format='%d/%m/%y')
        base_date = anchor_date - pd.Timedelta(days=day_rollover.iloc[anchor_idx])
    else:
        match = re.search(r'(\d{2})(\d{2})\.CSV$', filename, re.IGNORECASE)
        base_date = pd.to_datetime(f"2025-{match.groups()[1]}-{match.groups()[0]}") if match else pd.to_datetime("2025-01-01")
            
    df['datetime'] = base_date + pd.to_timedelta(day_rollover, unit='D') + time_td
    df['datetime'] = df['datetime'] - pd.Timedelta(hours=7) # Convert to Local Time
    return df

def process_spatial_and_speed_3layer(df):
    """
    3-Layer Iterative Outlier Filter.
    Checks A->B. If bad, checks A->C. If bad, checks A->D. 
    If all 3 fail, assumes A is the glitch, drops A, and continues.
    """
    df['RawTime'], df['UTM_X'], df['UTM_Y'], df['speed'] = np.nan, np.nan, np.nan, np.nan

    gps_mask = df['lat'].notna() & df['lon'].notna()
    if not gps_mask.any(): return df

    df.loc[gps_mask, 'RawTime'] = df.loc[gps_mask, 'datetime'].dt.strftime('%H:%M:%S')
    df.loc[gps_mask, 'lat'] = np.where(df.loc[gps_mask, 'lat'].abs() > 90, df.loc[gps_mask, 'lat'] / 1e7, df.loc[gps_mask, 'lat'])
    df.loc[gps_mask, 'lon'] = np.where(df.loc[gps_mask, 'lon'].abs() > 180, df.loc[gps_mask, 'lon'] / 1e7, df.loc[gps_mask, 'lon'])

    def get_utm(row):
        try:
            u = utm.from_latlon(row['lat'], row['lon'])
            return pd.Series([u[0], u[1]])
        except:
            return pd.Series([np.nan, np.nan])
            
    df.loc[gps_mask, ['UTM_X', 'UTM_Y']] = df[gps_mask].apply(get_utm, axis=1).values
    
    valid_gps = df.dropna(subset=['UTM_X', 'UTM_Y']).copy()
    if len(valid_gps) < 2: return df
        
    times = valid_gps['datetime'].values
    xs = valid_gps['UTM_X'].values
    ys = valid_gps['UTM_Y'].values
    indices = valid_gps.index.values
    
    is_valid = np.ones(len(valid_gps), dtype=bool)
    
    def calc_speed(idx1, idx2):
        dist = np.sqrt((xs[idx2] - xs[idx1])**2 + (ys[idx2] - ys[idx1])**2)
        dt_min = (times[idx2] - times[idx1]) / np.timedelta64(1, 'm')
        if dt_min <= 0: return np.inf 
        return dist / dt_min

    curr = 0
    while curr < len(valid_gps) - 1:
        if not is_valid[curr]:
            curr += 1
            continue
            
        next_idx = curr + 1
        while next_idx < len(valid_gps) and not is_valid[next_idx]: next_idx += 1
        if next_idx >= len(valid_gps): break
            
        s1 = calc_speed(curr, next_idx)
        if s1 > MAX_SPEED_M_MIN:
            layer2 = next_idx + 1
            while layer2 < len(valid_gps) and not is_valid[layer2]: layer2 += 1
            if layer2 < len(valid_gps) and calc_speed(curr, layer2) <= MAX_SPEED_M_MIN:
                is_valid[next_idx] = False
                continue
                
            layer3 = layer2 + 1
            while layer3 < len(valid_gps) and not is_valid[layer3]: layer3 += 1
            if layer3 < len(valid_gps) and calc_speed(curr, layer3) <= MAX_SPEED_M_MIN:
                is_valid[next_idx] = False
                is_valid[layer2] = False
                continue
            
            is_valid[curr] = False
        else:
            curr = next_idx
            
    final_valid_idx = np.where(is_valid)[0]
    speeds = np.zeros(len(valid_gps))
    speeds[:] = np.nan
    for i in range(1, len(final_valid_idx)):
        speeds[final_valid_idx[i]] = calc_speed(final_valid_idx[i-1], final_valid_idx[i])
        
    invalid_indices = indices[~is_valid]
    if len(invalid_indices) > 0:
        # Notice we DO NOT include 'temp' in this list. The temperature data is safely kept!
        df.loc[invalid_indices, ['lat', 'lon', 'UTM_X', 'UTM_Y', 'RawTime']] = np.nan
        print(f"    - 3-Layer Check: Removed {len(invalid_indices)} outliers (Temp kept).")
        
    df.loc[indices, 'speed'] = speeds
    
    # Absolute failsafe
    df.loc[df['speed'] > MAX_SPEED_M_MIN, 'speed'] = np.nan
    
    return df

def calculate_1min_metrics(group):
    valid_accel = group['x'].notna() & group['y'].notna() & group['z'].notna()
    x = group.loc[valid_accel, 'x'].astype(float).values
    y = group.loc[valid_accel, 'y'].astype(float).values
    z = group.loc[valid_accel, 'z'].astype(float).values
    if len(x) < 2: return None

    mi = np.mean(np.sqrt(x**2 + y**2 + z**2))
    sma = np.mean(np.abs(x) + np.abs(y) + np.abs(z))
    energy = np.mean((x**2 + y**2 + z**2)**2)
    sum_xyz_sq = (x + y + z)**2
    entropy = np.mean((1 + sum_xyz_sq) * np.log(1 + sum_xyz_sq + 1e-9))
    mv = (np.sum(np.abs(np.diff(x))) + np.sum(np.abs(np.diff(y))) + np.sum(np.abs(np.diff(z)))) / len(x)

    return pd.Series({
        'AvgX': np.mean(x), 'AvgY': np.mean(y), 'AvgZ': np.mean(z), 'AvgXYZ': np.mean(x+y+z),
        'MinX': np.min(x), 'MinY': np.min(y), 'MinZ': np.min(z),
        'MaxX': np.max(x), 'MaxY': np.max(y), 'MaxZ': np.max(z),
        'SDX': np.std(x), 'SDY': np.std(y), 'SDZ': np.std(z), 'SD_XYZ': np.std(x)+np.std(y)+np.std(z),
        'MI': mi, 'SMA': sma, 'Energy': energy, 'Entropy': entropy, 'MV': mv
    })

def finalize_output(df, cow_id):
    df = df.copy()
    df.insert(0, 'Cow_ID', cow_id) 
    df['Date'] = df.index.strftime('%Y-%m-%d')
    df['Time'] = df.index.strftime('%H:%M:%S')
    
    front_cols = ['Cow_ID', 'Date', 'Time', 'RawTime', 'temp', 'lat', 'lon', 'UTM_X', 'UTM_Y', 'speed']
    front_cols = [c for c in front_cols if c in df.columns]
    metric_cols = [c for c in df.columns if c not in front_cols]
    return df[front_cols + metric_cols]

# --- 3. PLOTTING FUNCTION (Updated to 5-Min Only, Speed vs Temp) ---
def plot_hourly_barchart(df5, cow_id, title_suffix, filename_suffix, out_dir):
    agg_dict = {'MV': ['mean', 'std'], 'speed': ['mean', 'std'], 'temp': ['mean', 'std']}
    hourly_5 = df5.groupby(df5['datetime'].dt.hour).agg(agg_dict) if not df5.empty else pd.DataFrame()
    
    all_hours = pd.Index(range(24), name='Hour')
    empty_tuples = [('MV', 'mean'), ('MV', 'std'), ('speed', 'mean'), ('speed', 'std'), ('temp', 'mean'), ('temp', 'std')]
    
    if not hourly_5.empty: 
        hourly_5 = hourly_5.reindex(all_hours)
    else: 
        hourly_5 = pd.DataFrame(np.nan, index=all_hours, columns=pd.MultiIndex.from_tuples(empty_tuples))

    sns.set_theme(style="whitegrid")
    # 2 Rows, 1 Column
    fig, axs = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"Cow ID: {cow_id} | Hourly Averages | {title_suffix}", fontsize=18, fontweight='bold', y=0.96)
    
    hours = all_hours.values
    mv_color = '#2ab7ca'
    speed_color = '#ff9f00' # Orange
    temp_color = '#d62728'  # Red
    
    # --- Top Subplot: MV & Speed ---
    axs[0].bar(hours, hourly_5['MV']['mean'], yerr=hourly_5['MV']['std'], capsize=4, color=mv_color, edgecolor='black', alpha=0.7)
    axs[0].set_title('Movement Variation (MV) & Average Speed', fontsize=14)
    axs[0].set_ylabel('Mean MV ± SD (Bars)', fontsize=12, color=mv_color, fontweight='bold')
    
    ax_s0 = axs[0].twinx()
    ax_s0.plot(hours, hourly_5['speed']['mean'], color=speed_color, linewidth=2.5, marker='o')
    ax_s0.fill_between(hours, hourly_5['speed']['mean'] - hourly_5['speed']['std'], 
                       hourly_5['speed']['mean'] + hourly_5['speed']['std'], color=speed_color, alpha=0.2)
    ax_s0.set_ylabel('Mean Speed m/min ± SD', fontsize=12, color=speed_color, fontweight='bold')
    ax_s0.grid(False)
    
    # --- Bottom Subplot: MV & Temperature ---
    axs[1].bar(hours, hourly_5['MV']['mean'], yerr=hourly_5['MV']['std'], capsize=4, color=mv_color, edgecolor='black', alpha=0.7)
    axs[1].set_title('Movement Variation (MV) & Average Temperature', fontsize=14)
    axs[1].set_ylabel('Mean MV ± SD (Bars)', fontsize=12, color=mv_color, fontweight='bold')
    axs[1].set_xlabel('Hour of Day (0-23)', fontsize=12)
    
    ax_s1 = axs[1].twinx()
    ax_s1.plot(hours, hourly_5['temp']['mean'], color=temp_color, linewidth=2.5, marker='o')
    ax_s1.fill_between(hours, hourly_5['temp']['mean'] - hourly_5['temp']['std'], 
                       hourly_5['temp']['mean'] + hourly_5['temp']['std'], color=temp_color, alpha=0.2)
    ax_s1.set_ylabel('Mean Temperature ± SD', fontsize=12, color=temp_color, fontweight='bold')
    ax_s1.grid(False)

    # Formatting X-Axis
    tick_hours = hours[::3]
    for ax in axs:
        ax.set_xticks(tick_hours)
        ax.set_xticklabels([f"{h:02d}:00" for h in tick_hours], rotation=45, ha='right')
        ax.set_xlim(-1, 24) 
        ax.grid(axis='x', visible=False) 

    plt.tight_layout()
    plt.subplots_adjust(top=0.90) 
    plt.savefig(out_dir / f"{cow_id}_{filename_suffix}.png", dpi=200)
    plt.close()

# --- 4. MASTER PIPELINE ---
def run_master_pipeline():
    all_1min_dfs = [] 
    all_5min_dfs = [] # Collect purely for the combined Master Plot
    
    for folder_path in sorted(BASE_DIR.iterdir()):
        if not folder_path.is_dir(): continue
        
        cow_id = folder_path.name
        csv_files = list(folder_path.glob("*.CSV"))
        if not csv_files: continue
            
        print(f"\nProcessing Cow ID: {cow_id}...")
        dfs = []
        for f in csv_files:
            if os.path.getsize(f) > 0:
                try:
                    available_cols = pd.read_csv(f, nrows=0).columns.tolist()
                    target_cols = ['x', 'y', 'z', 'UTCtime', 'UTCdate', 'temp', 'lat', 'lon']
                    use_cols = [c for c in target_cols if c in available_cols]
                    df = pd.read_csv(f, usecols=use_cols)
                    for c in target_cols:
                        if c not in df.columns: df[c] = np.nan
                    df = assign_continuous_datetime(df, f.name)
                    dfs.append(df)
                except Exception as e:
                    print(f"    - Warning: Could not read {f.name} -> {e}")
                    
        if not dfs: continue
            
        merged_df = pd.concat(dfs, ignore_index=True).dropna(subset=['datetime']).sort_values('datetime')
        merged_df = process_spatial_and_speed_3layer(merged_df)
        
        # Track A: Acceleration
        m1_metrics = merged_df.groupby(pd.Grouper(key='datetime', freq='1min')).apply(calculate_1min_metrics, include_groups=False).dropna(subset=['MV'])
        m5_metrics = m1_metrics.resample('5min').mean().dropna(subset=['MV'])
        m15_metrics = m1_metrics.resample('15min').mean().dropna(subset=['MV'])

        # Track B: Environment
        last_valid = lambda s: s.dropna().iloc[-1] if len(s.dropna()) > 0 else np.nan
        df_idx = merged_df.set_index('datetime')
        env_cols = ['RawTime', 'temp', 'lat', 'lon', 'UTM_X', 'UTM_Y', 'speed']
        
        m1_env = df_idx[env_cols].resample('1min').agg(last_valid).dropna(how='all')
        m5_env = df_idx[env_cols].resample('5min').agg(last_valid).dropna(how='all')
        m15_env = df_idx[env_cols].resample('15min').agg(last_valid).dropna(how='all')

        m1 = m1_metrics.join(m1_env, how='outer')
        m5 = m5_metrics.join(m5_env, how='outer')
        m15 = m15_metrics.join(m15_env, how='outer')
        
        # Format and save individual CSVs
        m1_final = finalize_output(m1, cow_id)
        m5_final = finalize_output(m5, cow_id)
        m15_final = finalize_output(m15, cow_id)
        
        m1_final.to_csv(OUTPUT_CSV_DIR / f"{cow_id}_merged_1min.csv", index=False)
        m5_final.to_csv(OUTPUT_CSV_DIR / f"{cow_id}_merged_5min.csv", index=False)
        m15_final.to_csv(OUTPUT_CSV_DIR / f"{cow_id}_merged_15min.csv", index=False)
        
        # Collect Data
        all_1min_dfs.append(m1_final) 
        all_5min_dfs.append(m5_final) 

        # Plot Individual Cow (Overall, Weekly, Daily) using ONLY 5-Min data
        cow_out_dir = OUTPUT_PLOT_DIR / cow_id
        cow_out_dir.mkdir(parents=True, exist_ok=True)
        
        m5['datetime'] = m5.index
        
        start_date, end_date = m5['datetime'].min().floor('D'), m5['datetime'].max().ceil('D')
        
        plot_hourly_barchart(m5, cow_id, "Overall Timeframe", "0_Overall", cow_out_dir)
        
        c_date, w_num = start_date, 1
        while c_date < end_date:
            n_date = c_date + pd.Timedelta(days=7)
            w5 = m5[(m5['datetime']>=c_date)&(m5['datetime']<n_date)]
            if not w5.empty:
                plot_hourly_barchart(w5, cow_id, f"Week {w_num}", f"1_Week_{w_num:02d}", cow_out_dir)
            c_date, w_num = n_date, w_num + 1

        c_date, d_num = start_date, 1
        while c_date < end_date:
            n_date = c_date + pd.Timedelta(days=1)
            d5 = m5[(m5['datetime']>=c_date)&(m5['datetime']<n_date)]
            if not d5.empty:
                plot_hourly_barchart(d5, cow_id, f"Day {d_num} ({c_date.strftime('%Y-%m-%d')})", f"2_Day_{d_num:03d}", cow_out_dir)
            c_date, d_num = n_date, d_num + 1

    # --- FINAL COMBINED OUTPUT ---
    if all_1min_dfs:
        print("\n--- Generating Master Combined Outputs ---")
        
        combined_1 = pd.concat(all_1min_dfs, ignore_index=True)
        combined_1.to_csv(OUTPUT_CSV_DIR / "COMBINED_ALL_COWS_1min.csv", index=False)
        print("  - Saved COMBINED_ALL_COWS_1min.csv")
        
        combined_5 = pd.concat(all_5min_dfs, ignore_index=True)
        combined_5['datetime'] = pd.to_datetime(combined_5['Date'] + ' ' + combined_5['Time'])
        
        plot_hourly_barchart(combined_5, "ALL COWS", "Aggregate Behavior (All Cows)", "0_COMBINED_OVERALL", OUTPUT_PLOT_DIR)
        print("  - Generated COMBINED Master Plot")

if __name__ == "__main__":
    print(f"--- Starting Master Pipeline ---")
    run_master_pipeline()
    print(f"\n--- Pipeline Complete. Outputs saved to {OUTPUT_PLOT_DIR} ---")