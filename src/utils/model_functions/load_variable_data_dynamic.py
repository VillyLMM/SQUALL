import os
import re
import pandas as pd

def load_variable_data_dynamic(directory, variable, included_years, regions_list=None):
    """
    Load and merge CSV files for a given variable from a directory over a range of years.
    
    Only the specified regions in regions_list will be processed.
    
    Parameters:
      directory (str): Path to the directory containing CSV files or subdirectories.
      variable (str): "ua", "va", or "residual".
      included_years (tuple): (start_year, end_year)
      regions_list (list, optional): List of specific region folder names to include.
    
    Returns:
      combined_data (pd.DataFrame): Data merged on "time".
    """
    # --- Recursive processing: if directory has subdirectories, process each and merge ---
    subdirs = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]

    # Filter to only include the specified regions, if provided
    if regions_list:
        subdirs = [d for d in subdirs if d in regions_list]

    if subdirs:
        dfs = []
        for sub in subdirs:
            sub_dir = os.path.join(directory, sub)
            df_sub = load_variable_data_dynamic(sub_dir, variable, included_years, regions_list)
            if df_sub is not None and not df_sub.empty:
                dfs.append(df_sub)
        if dfs:
            merged = dfs[0]
            for df in dfs[1:]:
                merged = pd.merge(merged, df, on="time", how="outer")
            return merged
        else:
            return None

    # --- Otherwise, process files in this directory ---
    points_data = {}
    start_year, end_year = included_years

    for f in os.listdir(directory):
        if not f.endswith('.csv'):
            continue

        # Determine naming scheme.
        if variable in ["ua", "va"]:
            is_old = f.startswith(variable + "_")
            is_new_wind = f.startswith("hbm.") and ("ua.va" in f)
            is_region = f.startswith("fldmean_")
            if not (is_old or is_new_wind or is_region):
                continue
        elif variable == "residual":
            is_tidal = f.startswith("hbm.") and ("tidalcorrected" in f)
            if not is_tidal:
                continue
        else:
            continue

        # Extract year.
        year = None
        if variable in ["ua", "va"]:
            if f.startswith("hbm.") and ("ua.va" in f):
                parts = f.split('_')
                subparts = parts[0].split('.')
                try:
                    year = int(subparts[2])
                except (IndexError, ValueError):
                    m = re.search(r'\b(19\d{2}|20\d{2})\b', f)
                    if m:
                        year = int(m.group(1))
                    else:
                        continue
            else:
                parts = f.split('_')
                if "fldmean" in f:
                    try:
                        year = int(parts[2])
                    except (ValueError, IndexError):
                        m = re.search(r'\b(19\d{2}|20\d{2})\b', f)
                        if m:
                            year = int(m.group(1))
                        else:
                            continue
                else:
                    try:
                        year = int(parts[1])
                    except (ValueError, IndexError):
                        m = re.search(r'\b(19\d{2}|20\d{2})\b', f)
                        if m:
                            year = int(m.group(1))
                        else:
                            continue
        elif variable == "residual":
            parts = f.split('_')
            subparts = parts[0].split('.')
            try:
                year = int(subparts[2])
            except (IndexError, ValueError):
                m = re.search(r'\b(19\d{2}|20\d{2})\b', f)
                if m:
                    year = int(m.group(1))
                else:
                    continue
        if year is None or not (start_year <= year <= end_year):
            continue

        # Determine point key.
        if variable == "residual":
            parts = f.split('_')
            try:
                lat_val = parts[2]  
                lon_val = parts[4].split('.')[0]
            except IndexError:
                continue
            point_key = f"lat_{lat_val}_lon_{lon_val}"
        else:
            parts = f.split('_')
            if "fldmean" in f:
                point_key = os.path.basename(os.path.normpath(directory))
            else:
                if ("lat" in parts) and ("lon" in parts):
                    try:
                        lat_index = parts.index("lat")
                        lon_index = parts.index("lon")
                        lat_val = parts[lat_index + 1]
                        lon_val = parts[lon_index + 1].split('.')[0]
                        point_key = f"lat_{lat_val}_lon_{lon_val}"
                    except ValueError:
                        point_key = os.path.basename(os.path.normpath(directory))
                else:
                    point_key = os.path.basename(os.path.normpath(directory))

        points_data.setdefault(point_key, []).append(os.path.join(directory, f))

    combined_data = None
    for point, files in points_data.items():
        point_dfs = []
        for file in files:
            df = pd.read_csv(file, parse_dates=['time'])
            df.drop(columns=["lat", "lon"], errors="ignore", inplace=True)
            if variable == "residual":
                if "residuals" in df.columns:
                    new_col = f"{variable}_{point}"
                    df.rename(columns={"residuals": new_col}, inplace=True)
                else:
                    continue
            else:
                if "fldmean" in file:
                    candidates = [col for col in df.columns if col.startswith(variable)]
                    if candidates:
                        new_col = f"{variable}_fldmean_{point}"
                        df.rename(columns={candidates[0]: new_col}, inplace=True)
                        df = df[['time', new_col]]
                    else:
                        continue
                else:
                    if variable in df.columns:
                        new_col = f"{variable}_{point}"
                        df.rename(columns={variable: new_col}, inplace=True)
                    else:
                        continue
                    if variable in ["ua", "va"]:
                        other = "va" if variable == "ua" else "ua"
                        if other in df.columns:
                            df.drop(columns=[other], inplace=True)
            point_dfs.append(df)
        if not point_dfs:
            continue
        point_combined = pd.concat(point_dfs, ignore_index=True)
        if combined_data is None:
            combined_data = point_combined
        else:
            combined_data = pd.merge(combined_data, point_combined, on='time', how='outer')
    return combined_data
