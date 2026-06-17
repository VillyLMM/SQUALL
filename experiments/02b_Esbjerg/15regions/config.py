 
    
import sys
import os
import gc
import torch  # for clearing CUDA cache
from pathlib import Path

# --- How many times to run LSTM_main ---
N_RUNS = 10   # <--- set this to whatever N you want (ensemble size)


# --- Adjust Python Path ---
# Add the directory containing LSTM_main.py to sys.path.
# Ensure this path is exactly where main script is located.
main_script_dir = str(Path(__file__).resolve().parents[3] / "src" / "models" / "LSTM")
if main_script_dir not in sys.path:
    sys.path.insert(0, main_script_dir)

# --- Configuration Parameters ---
regions_division = "region_division_01"          # e.g., folder containing regional data

regions_list = [
    "Region1.0", "Region2.0", "Region3.0", "Region4.0", "Region5.0",
    "Region6.0", "Region7.0", "Region8.0", "Region9.0", "Region10.0",
    "Region11.0", "Region12.0", "Region13.0", "Region14.0", "Region15.0",
]

point_name = "02b_Esbjerg"   # point name (for residual and ua/va point data)

#Obtion of including pressure... Currently not an option, so set to "None"
msl_csv = None #"uerra_mslp_1961_2018_lon_8.3_lat_55.4.csv"

# predict residuals or total water levels (False = total water levels)?
predict_residual_only = False
use_scaling = True

input_bins = [
    (0, -36, 1),
    (-72, -168, 6),      # 6h mean (3–7d)
    (-169, -337, 24),    # daily mean (7–14d)
    (-338, -1177, 168)   # weekly mean (14–49d)
]

sequence_length = sum((abs(s - e) // st) + 1 for s, e, st in input_bins)

#Hyperparameters should match those obtained from BO
hidden_size   = 63
num_layers    = 3
learning_rate = 0.003897
batch_size    = 939
num_epochs    = 62

quantiles      = [0.1, 0.50, 0.9]
scale_quantile = [1.22, 1, 1.22]
quantile_pairs = [(0.1, 0.9)]

peak_threshold          = 90
scaling_factor          = 9.7
extreme_threshold       = 95
scaling_factor_extreme  = 2.7

include_leadtime = False
leadtime         = 6

included_years = [1961, 2018]

test_obs = False
observational_data_path = str(
    Path(__file__).resolve().parents[3] / "data" / "raw" / "observations"
    / "CombinedDataFiles" / "02b_Esbjerg" / "lat_55.48_lon_8.40_sla.csv"
)


# --- Launch the Script multiple times ---
if __name__ == '__main__':
    from main import main as lstm_main #For BO, import BO from BO

    for run_idx in range(N_RUNS):
        print("\n" + "=" * 40)
        print(f"   Starting LSTM_main run {run_idx+1}/{N_RUNS}")
        print("=" * 40 + "\n")

        # Run your original main()
        lstm_main()

        print(f"\n--- Finished run {run_idx+1}/{N_RUNS} ---")

        # --- CLEAR HISTORY / MEMORY BETWEEN RUNS ---
        # Clear CUDA cache (if using GPU)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        # Ask Python to free any unreferenced objects
        gc.collect()

        print("Memory cleared, proceeding to next run.\n")
    
    
    
    
    
   