import os
import re
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd

def extract_coordinates_from_filename(filename):
    """
    Extract latitude and longitude from a filename based on 'lat_' and 'lon_'.
    Returns a tuple (lon, lat) as floats if found; otherwise, returns None.
    """
    lat_match = re.search(r"lat_(-?\d+\.?\d*)", filename)
    lon_match = re.search(r"lon_(-?\d+\.?\d*)", filename)
    if lat_match and lon_match:
        lat = float(lat_match.group(1))
        lon = float(lon_match.group(1))
        return lon, lat
    return None

def plot_geographical_data(geodata_base, regions_division, regions_list, point_name,
                           ua_va_points_dir, sla_dir, msl_csv_file,
                           save_plots=False, save_dir=None):
    """
    Plots geographical information using the new file structure and base paths.

    Parameters:
      geodata_base (str): Base directory for geodata (e.g. "D:\PhD\LSTM_StormSurge\data\geodata")
      regions_division (str): The region division folder name (e.g. "region_division_01")
      regions_list (list): List of region names (e.g. ["Region7.0", "Region1.0"]). The numeric portion of these names is used to match the 'id' field in the region center shapefile.
      point_name (str): The name of the point folder (used for processed wind/residual data)
      ua_va_points_dir (str): Processed wind points directory (e.g. constructed from ua_va_points_base and point_name)
      sla_dir (str): Processed residual (SLA) directory (constructed from sla_base and point_name)
      msl_csv_file (str or None): Path to the atmospheric pressure CSV file. If None, MSL data is skipped.
      save_plots (bool): Whether to save the plot.
      save_dir (str): Directory where the plot will be saved.
      
    This function:
      1. Loads the region center points from the shapefile located at:
         os.path.join(geodata_base, regions_division, "region_points.shp")
      2. Filters these centers to only those whose 'id' matches the numeric portion of any name in regions_list.
      3. Loads region boundaries from either "Regions_bs.shp" or "Regions_idw.shp" in the same geodata division folder.
      4. Extracts coordinates from the processed wind and residual filenames.
      5. If an msl_csv_file is provided, extracts atmospheric pressure coordinates.
      6. Plots all of these items using Cartopy.
    """

    # --- Build full geodata directory ---
    geodata_dir = os.path.join(geodata_base, regions_division)
    
    # --- Load region center points ---
    region_points_path = os.path.join(geodata_dir, "region_points.shp")
    if not os.path.exists(region_points_path):
        print("Region points shapefile not found:", region_points_path)
        return
    gdf_points = gpd.read_file(region_points_path)
    
    # Convert regions_list names to numeric IDs.
    region_ids = []
    for reg in regions_list:
        try:
            # Assume region names are like "Region7.0" - extract 7
            num = float(reg.replace("Region", ""))
            region_ids.append(int(round(num)))
        except Exception as e:
            print(f"Error parsing region {reg}: {e}")
    # Filter the centers (assumes shapefile has an 'id' column)
    gdf_centers = gdf_points[gdf_points['id'].isin(region_ids)]
    
    # --- Load region boundaries ---
    regions_boundary = None
    regions_bs = os.path.join(geodata_dir, "Regions_bs.shp")
    regions_idw = os.path.join(geodata_dir, "Regions_idw.shp")
    if os.path.exists(regions_bs):
        regions_boundary = gpd.read_file(regions_bs)
    elif os.path.exists(regions_idw):
        regions_boundary = gpd.read_file(regions_idw)
    
    # --- Extract processed wind and residual coordinates from filenames ---
    wind_coords = set()
    for fname in os.listdir(ua_va_points_dir):
        coords = extract_coordinates_from_filename(fname)
        if coords:
            wind_coords.add(coords)
    residual_coords = set()
    for fname in os.listdir(sla_dir):
        coords = extract_coordinates_from_filename(fname)
        if coords:
            residual_coords.add(coords)
    
    # --- Extract atmospheric pressure coordinate if msl_csv_file is provided ---
    msl_coords = None
    if msl_csv_file is not None:
        msl_coords = extract_coordinates_from_filename(msl_csv_file)
    
    # --- Plotting using Cartopy ---
    fig, ax = plt.subplots(figsize=(20, 16), subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([-5, 30, 50, 66], crs=ccrs.PlateCarree())
    ax.set_title("Geographical Overview of Input Data")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    
    # Add map features.
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='black')
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue')
    
    # Plot region center points.
    if not gdf_centers.empty:
        gdf_centers.plot(ax=ax, color='green', markersize=100, label="Region Center")
        for idx, row in gdf_centers.iterrows():
            ax.text(row['lon'], row['lat'] + 0.3, f"id: {row['id']}", fontsize=9, ha='center', color='green')
    
    # Plot region boundaries.
    if regions_boundary is not None:
        regions_boundary.plot(ax=ax, facecolor='none', edgecolor='purple', linewidth=1, label="Region Boundary")
    
    # Draw lines connecting wind and residual points.
    for wind_lon, wind_lat in wind_coords:
        for res_lon, res_lat in residual_coords:
            ax.plot([wind_lon, res_lon], [wind_lat, res_lat], color='blue', linestyle=':', linewidth=1, transform=ccrs.PlateCarree())
    
    # Plot wind points.
    for lon, lat in wind_coords:
        ax.scatter(lon, lat, color='blue', s=80, marker='o', edgecolor='black', label="Wind (ua/va)")
    
    # Plot residual points.
    for lon, lat in residual_coords:
        ax.scatter(lon, lat, color='red', s=100, marker='x', label="Residual")
    
    # Plot atmospheric pressure point, only if available.
    if msl_coords:
        ax.scatter(msl_coords[0], msl_coords[1], facecolor='none', edgecolor='black', s=200, marker='o', label="Atm. Pressure")
    
    # Remove duplicate labels from the legend.
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc='upper right')
    
    if save_plots and save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plot_path = os.path.join(save_dir, "geographical_overview.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    
    #plt.show()
