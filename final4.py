import pandas as pd
import geopandas as gpd
from shapely.geometry import box
import numpy as np
import os
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.cluster import AgglomerativeClustering
from libpysal.weights import KNN, Queen
from spopt.region import Skater
from datetime import timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==========================================================
# 1. Paths and Configuration
# ==========================================================
base_out_dir = "/home/kdd1/mtseng/data/Agri/images"
os.makedirs(base_out_dir, exist_ok=True)

# Dataset configurations
datasets = {
    "Trial 2": {
        "file": "/home/kdd1/mtseng/data/Agri/datasets_old/DeepWell_Cropped_Buffered_300m_activity.csv",
        "date_col": "datetime",
        "easting_col": "Easting",
        "northing_col": "Northing",
        "activity_col": "Activity",
        "activity_mode": "column_based",  # A=active, I=inactive
        "crs": "EPSG:32612"
    },
    "Trial 1": {
        "file": "/home/kdd1/mtseng/data/Agri/datasets_old/datasets_old/Filtered_Cattle_No_Hotspot.csv",
        "date_col": "CorrectedDate",
        "easting_col": "Easting",
        "northing_col": "Northing",
        "activity_col": "Activity",
        "activity_mode": "column_based",  # A=active, I=inactive
        "crs": "EPSG:32612"
    }
}

# Time windows (day offsets from dataset start)
time_windows = {
    "Week_1-2": (0, 14),
    "Week_3-4": (14, 28),
    "Week_5-6": (28, 42),
    "Week_1-4": (0, 28),
    "Week_1-6": (0, 42)
}

grid_sizes = [25, 50, 75, 100, 125, 150]
base_cmap = plt.cm.viridis_r

# ==========================================================
# 2. Setup Versioning
# ==========================================================
def get_next_version_dir(base_dir):
    """
    Scan base_dir for any folder whose name starts with 'v' followed by
    one or more digits (e.g. v1, v9, v5_MultiType_Temporal) and return
    the next version folder path: v{max+1}.
    """
    max_v = 0
    for name in os.listdir(base_dir):
        m = re.match(r'v(\d+)', name)   # matches leading vN in any folder name
        if m:
            max_v = max(max_v, int(m.group(1)))
    new_version = f"v{max_v + 1}"
    return os.path.join(base_dir, new_version), new_version

current_run_dir, new_version = get_next_version_dir(base_out_dir)
os.makedirs(current_run_dir, exist_ok=True)
print(f"Output directory: {current_run_dir}")

# ==========================================================
# 3. Optimized Hot Spot Analysis (Getis-Ord Gi*)
# ==========================================================
def getis_ord_gi_star(grid, value_col='frequency', k=8):
    """
    Compute Getis-Ord Gi* statistic for hot spot analysis.
    Returns z-scores and classification labels.
    """
    if len(grid) < 4:
        grid['gi_star_z'] = 0.0
        grid['hotspot_label'] = 'Not Significant'
        return grid

    # Reset index to guarantee 0-based; KNN neighbor keys will match positions
    grid = grid.reset_index(drop=True)

    k_use = min(k, len(grid) - 1)
    try:
        w = KNN.from_dataframe(grid, k=k_use)
        w.transform = 'R'  # row standardize
    except Exception:
        grid['gi_star_z'] = 0.0
        grid['hotspot_label'] = 'Not Significant'
        return grid

    x = grid[value_col].values.astype(float)
    n = len(x)
    x_bar = x.mean()
    s = x.std()

    if s == 0:
        grid['gi_star_z'] = 0.0
        grid['hotspot_label'] = 'Not Significant'
        return grid

    # Build positional lookup: neighbor dict keys -> array positions
    keys = list(w.neighbors.keys())
    key_to_pos = {k: pos for pos, k in enumerate(keys)}

    z_scores = []
    for key in keys:
        neighbor_keys = list(w.neighbors[key]) + [key]  # include self
        neighbor_pos = [key_to_pos[nk] for nk in neighbor_keys if nk in key_to_pos]
        w_ij = np.zeros(n)
        w_ij[neighbor_pos] = 1.0
        wi_sum = w_ij.sum()

        num = (w_ij * x).sum() - x_bar * wi_sum
        denom = s * np.sqrt((n * wi_sum - wi_sum ** 2) / (n - 1))
        if denom == 0:
            z_scores.append(0.0)
        else:
            z_scores.append(num / denom)

    grid['gi_star_z'] = z_scores

    def classify_hotspot(z):
        if z >= 2.576:
            return 'Hot Spot 99%'
        elif z >= 1.960:
            return 'Hot Spot 95%'
        elif z >= 1.645:
            return 'Hot Spot 90%'
        elif z <= -2.576:
            return 'Cold Spot 99%'
        elif z <= -1.960:
            return 'Cold Spot 95%'
        elif z <= -1.645:
            return 'Cold Spot 90%'
        else:
            return 'Not Significant'

    grid['hotspot_label'] = grid['gi_star_z'].apply(classify_hotspot)
    return grid

# ==========================================================
# 4. Plotting Functions
# ==========================================================
hotspot_colors = {
    'Hot Spot 99%':   '#BD0026',
    'Hot Spot 95%':   '#F03B20',
    'Hot Spot 90%':   '#FD8D3C',
    'Not Significant': '#FFFFCC',
    'Cold Spot 90%':  '#74C476',
    'Cold Spot 95%':  '#238B45',
    'Cold Spot 99%':  '#005A32',
}

def _base_title(algo, window_name, cell_size, n_clusters=None):
    """Build a consistent plot title (without activity label since we're combining all data)."""
    nc_str = f" | n={n_clusters}" if n_clusters is not None else ""
    return (
        f"{algo} | {window_name}\n"
        f"[All Data] | {cell_size}m grid{nc_str}"
    )


def plot_skater(grid, n_clusters, window_name,
                cell_size, out_path):
    """Single-panel SKATER plot with density legend."""
    med = grid.groupby('skater_label')['frequency'].median().sort_values(ascending=False)
    rank_map = {label: idx + 1 for idx, label in enumerate(med.index)}
    grid = grid.copy()
    grid['rank'] = grid['skater_label'].map(rank_map)
    
    # Calculate average points per grid for each rank
    stats = grid.groupby('rank')['frequency'].agg(['sum', 'count'])

    fig, ax = plt.subplots(1, 1, figsize=(9, 8))
    grid.plot(column='rank', ax=ax, cmap=base_cmap,
              vmin=1, vmax=n_clusters, edgecolor='black', linewidth=0.1)

    patches = []
    for r in range(1, n_clusters + 1):
        if r in stats.index:
            # round total points to handle the 1e-4 random jitter added during processing
            total_pts = int(round(stats.loc[r, 'sum']))
            n_grids = int(stats.loc[r, 'count'])
            avg_density = total_pts / n_grids if n_grids > 0 else 0
            label_str = f"Rank {r}: {avg_density:.1f} pts/grid"
        else:
            label_str = f"Rank {r}: 0 pts/grid"
            
        patches.append(Patch(
            facecolor=base_cmap((r - 1) / (n_clusters - 1) if n_clusters > 1 else 0),
            label=label_str
        ))

    ax.legend(handles=patches, loc='upper right', title="Cluster Density", fontsize=7)
    ax.set_title(_base_title("SKATER", window_name, cell_size, n_clusters), fontsize=10)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_schc(grid, n_clusters, window_name,
              cell_size, out_path):
    """Single-panel SCHC plot with density legend."""
    med = grid.groupby('schc_label')['frequency'].median().sort_values(ascending=False)
    rank_map = {label: idx + 1 for idx, label in enumerate(med.index)}
    grid = grid.copy()
    grid['rank'] = grid['schc_label'].map(rank_map)

    # Calculate average points per grid for each rank
    stats = grid.groupby('rank')['frequency'].agg(['sum', 'count'])

    fig, ax = plt.subplots(1, 1, figsize=(9, 8))
    grid.plot(column='rank', ax=ax, cmap=base_cmap,
              vmin=1, vmax=n_clusters, edgecolor='black', linewidth=0.1)

    patches = []
    for r in range(1, n_clusters + 1):
        if r in stats.index:
            # round total points to handle the 1e-4 random jitter added during processing
            total_pts = int(round(stats.loc[r, 'sum']))
            n_grids = int(stats.loc[r, 'count'])
            avg_density = total_pts / n_grids if n_grids > 0 else 0
            label_str = f"Rank {r}: {avg_density:.1f} pts/grid"
        else:
            label_str = f"Rank {r}: 0 pts/grid"
            
        patches.append(Patch(
            facecolor=base_cmap((r - 1) / (n_clusters - 1) if n_clusters > 1 else 0),
            label=label_str
        ))

    ax.legend(handles=patches, loc='upper right', title="Cluster Density", fontsize=7)
    ax.set_title(_base_title("SCHC", window_name, cell_size, n_clusters), fontsize=10)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_hotspot(grid, window_name,
                 cell_size, out_path):
    """Single-panel Optimized Hot Spot (Gi*) plot."""
    present_labels = grid['hotspot_label'].unique().tolist()
    ordered_labels = [k for k in hotspot_colors if k in present_labels]
    color_map = grid['hotspot_label'].map(hotspot_colors)

    fig, ax = plt.subplots(1, 1, figsize=(9, 8))
    grid.assign(color=color_map).plot(
        ax=ax, color=color_map, edgecolor='black', linewidth=0.1
    )

    hs_patches = [
        Patch(facecolor=hotspot_colors[lbl], label=lbl)
        for lbl in ordered_labels
    ]
    ax.legend(handles=hs_patches, loc='upper right',
              title="Hot Spot Classification", fontsize=7)
    ax.set_title(_base_title("Optimized Hot Spot (Gi*)", window_name, cell_size), fontsize=10)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()

# ==========================================================
# 5. Core Analysis Function
# ==========================================================
def run_analysis(gdf_subset, area_name, window_name, t_start, t_end,
                  window_dir, log_source):
    """
    Run grid-based SKATER, SCHC, and Hot Spot analysis for a given subset.
    Now processes all data together (no activity separation).
    """
    if gdf_subset.empty:
        return

    n_points = len(gdf_subset)
    print(f"    >>> {area_name} | {window_name} | {n_points} points (all data combined)")

    # Write log
    with open(os.path.join(window_dir, "setting_note.txt"), "w") as f:
        f.write(f"Input Source: {log_source}\n")
        f.write(f"Area: {area_name}\n")
        f.write(f"Time Window: {window_name}\n")
        f.write(f"Date Range: {t_start} to {t_end}\n")
        f.write(f"Activity: All Data Combined\n")
        f.write(f"Point count: {n_points}\n")
        f.write(f"Grid sizes tested: {grid_sizes}\n")
        f.write(f"Algorithms: SKATER, SCHC, Optimized Hot Spot (Gi*)\n")
        f.write(f"N clusters range: 2-10\n")

    for cell_size in grid_sizes:
        minx, miny, maxx, maxy = gdf_subset.total_bounds
        nx = int(np.ceil((maxx - minx) / cell_size))
        ny = int(np.ceil((maxy - miny) / cell_size))

        if nx * ny < 4:
            continue

        cells = [
            box(
                minx + i * cell_size,
                miny + j * cell_size,
                minx + (i + 1) * cell_size,
                miny + (j + 1) * cell_size
            )
            for i in range(nx) for j in range(ny)
        ]

        grid = gpd.GeoDataFrame(geometry=cells, crs=gdf_subset.crs)

        try:
            grid = gpd.clip(grid, gdf_subset.geometry.union_all().convex_hull)
        except Exception:
            pass

        if len(grid) < 4:
            continue

        joined = gpd.sjoin(gdf_subset, grid, how='left', predicate='within')
        grid['frequency'] = (
            joined.groupby('index_right')
            .size()
            .reindex(grid.index, fill_value=0)
            .values
        )
        # tiny jitter for uniqueness
        grid['frequency'] = grid['frequency'].astype(float)
        grid['frequency'] += np.random.uniform(-1e-4, 1e-4, size=len(grid))

        # Hot Spot analysis (once per grid size)
        grid = getis_ord_gi_star(grid, value_col='frequency', k=min(8, len(grid)-1))

        k_clust = min(8, len(grid) - 1)
        if k_clust < 2:
            continue

        try:
            w_clust = KNN.from_dataframe(grid, k=k_clust)
        except Exception:
            continue

        for n_clusters in range(2, 11):
            try:
                # SKATER
                skater = Skater(
                    gdf=grid,
                    w=w_clust,
                    attrs_name=['frequency'],
                    n_clusters=n_clusters
                )
                skater.solve()
                grid['skater_label'] = skater.labels_

                # SCHC
                schc = AgglomerativeClustering(
                    n_clusters=n_clusters,
                    connectivity=w_clust.sparse
                )
                grid['schc_label'] = schc.fit_predict(grid[['frequency']])

                base_name = (
                    f"{area_name}_{window_name}_"
                    f"{cell_size}m_n{n_clusters}"
                )

                plot_skater(
                    grid.copy(),
                    n_clusters=n_clusters,
                    window_name=window_name,
                    cell_size=cell_size,
                    out_path=os.path.join(window_dir, base_name + "_SKATER.png")
                )

                plot_schc(
                    grid.copy(),
                    n_clusters=n_clusters,
                    window_name=window_name,
                    cell_size=cell_size,
                    out_path=os.path.join(window_dir, base_name + "_SCHC.png")
                )

                # Hot spot saved once per cell_size (same regardless of n_clusters),
                # only write on the first n_clusters iteration to avoid duplicates
                if n_clusters == 2:
                    hs_name = (
                        f"{area_name}_{window_name}_"
                        f"{cell_size}m_HotSpot.png"
                    )
                    plot_hotspot(
                        grid.copy(),
                        window_name=window_name,
                        cell_size=cell_size,
                        out_path=os.path.join(window_dir, hs_name)
                    )

            except Exception as e:
                continue

# ==========================================================
# 6. Process DeepWell Dataset
# ==========================================================
print("\n" + "="*60)
print("Processing DeepWell Dataset")
print("="*60)

deepwell_area_dir = os.path.join(current_run_dir, "DeepWell")
os.makedirs(deepwell_area_dir, exist_ok=True)

cfg = datasets["Trial 2"]

if not os.path.exists(cfg["file"]):
    print(f"  WARNING: {cfg['file']} not found, skipping DeepWell.")
else:
    df_dw = pd.read_csv(cfg["file"]).dropna(subset=[cfg["easting_col"], cfg["northing_col"]])
    df_dw[cfg["date_col"]] = pd.to_datetime(df_dw[cfg["date_col"]], infer_datetime_format=True)
    gdf_dw = gpd.GeoDataFrame(
        df_dw,
        geometry=gpd.points_from_xy(df_dw[cfg["easting_col"]], df_dw[cfg["northing_col"]]),
        crs=cfg["crs"]
    )
    print(f"  Loaded DeepWell: {len(gdf_dw)} records")

    dw_start = gdf_dw[cfg["date_col"]].min()

    for window_name, (start_day, end_day) in time_windows.items():
        t_start = dw_start + timedelta(days=start_day)
        t_end   = dw_start + timedelta(days=end_day)

        time_subset = gdf_dw[
            (gdf_dw[cfg["date_col"]] >= t_start) &
            (gdf_dw[cfg["date_col"]] <  t_end)
        ].copy()

        if time_subset.empty:
            print(f"  Skipping DeepWell | {window_name}: no data")
            continue

        window_dir = os.path.join(deepwell_area_dir, window_name)
        os.makedirs(window_dir, exist_ok=True)

        run_analysis(
            gdf_subset=time_subset,
            area_name="DeepWell",
            window_name=window_name,
            t_start=t_start,
            t_end=t_end,
            window_dir=window_dir,
            log_source=cfg["file"]
        )

# ==========================================================
# 7. Process Filtered_Cattle Dataset
# ==========================================================
print("\n" + "="*60)
print("Processing Filtered_Cattle Dataset")
print("="*60)

cattle_area_dir = os.path.join(current_run_dir, "Filtered_Cattle")
os.makedirs(cattle_area_dir, exist_ok=True)

cfg_c = datasets["Trial 1"]
if not os.path.exists(cfg_c["file"]):
    print(f"WARNING: {cfg_c['file']} not found, skipping.")
else:
    df_cattle = pd.read_csv(cfg_c["file"]).dropna(
        subset=[cfg_c["easting_col"], cfg_c["northing_col"]]
    )
    df_cattle[cfg_c["date_col"]] = pd.to_datetime(
        df_cattle[cfg_c["date_col"]], infer_datetime_format=True
    )
    gdf_cattle = gpd.GeoDataFrame(
        df_cattle,
        geometry=gpd.points_from_xy(
            df_cattle[cfg_c["easting_col"]], df_cattle[cfg_c["northing_col"]]
        ),
        crs=cfg_c["crs"]
    )
    print(f"  Loaded Filtered_Cattle: {len(gdf_cattle)} records")

    cattle_start = gdf_cattle[cfg_c["date_col"]].min()

    for window_name, (start_day, end_day) in time_windows.items():
        t_start = cattle_start + timedelta(days=start_day)
        t_end   = cattle_start + timedelta(days=end_day)

        time_subset = gdf_cattle[
            (gdf_cattle[cfg_c["date_col"]] >= t_start) &
            (gdf_cattle[cfg_c["date_col"]] <  t_end)
        ].copy()

        if time_subset.empty:
            print(f"  Skipping Cattle | {window_name}: no data")
            continue

        window_dir = os.path.join(cattle_area_dir, window_name)
        os.makedirs(window_dir, exist_ok=True)

        run_analysis(
            gdf_subset=time_subset,
            area_name="Filtered_Cattle",
            window_name=window_name,
            t_start=t_start,
            t_end=t_end,
            window_dir=window_dir,
            log_source=cfg_c["file"]
        )

print(f"\n{'='*60}")
print(f"Processing complete. Files saved in: {current_run_dir}")
print(f"{'='*60}")