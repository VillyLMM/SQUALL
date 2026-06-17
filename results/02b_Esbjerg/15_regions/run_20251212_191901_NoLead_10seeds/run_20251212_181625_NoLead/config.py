 
    
import sys
import os
import gc
import torch  # for clearing CUDA cache

# --- How many times to run LSTM_main ---
N_RUNS = 30   # <--- set this to whatever N you want


# --- Adjust Python Path ---
# Add the directory containing LSTM_main.py to sys.path.
# Ensure this path is exactly where your main script is located.
main_script_dir = r"D:\PhD\LSTM_StormSurge\src\models\LSTM"
if main_script_dir not in sys.path:
    sys.path.insert(0, main_script_dir)

# --- Configuration Parameters ---
regions_division = "region_division_01"          # e.g., folder containing regional data

regions_list = [
    "Region1.0", "Region2.0", "Region3.0", "Region4.0", "Region5.0",
    "Region6.0", "Region7.0", "Region8.0", "Region9.0", "Region10.0",
    "Region11.0", "Region12.0", "Region13.0", "Region14.0", "Region15.0",
]

#point_name = "14_Landsort" 
point_name = "02b_Esbjerg"   # point name (for residual and ua/va point data)

msl_csv = None #"uerra_mslp_1961_2018_lon_8.3_lat_55.4.csv"

# predict residuals or total water levels (False = total water levels)?
predict_residual_only = True
use_scaling = True

input_bins = [
    (0, -36, 1),
    (-72, -168, 6),      # 6h mean (3–7d)
    (-169, -337, 24),    # daily mean (7–14d)
    (-338, -1177, 168)   # weekly mean (14–49d)
]

sequence_length = sum((abs(s - e) // st) + 1 for s, e, st in input_bins)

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
observational_data_path = (
    r"D:\PhD\LSTM_StormSurge\data\raw\observations\CombinedDataFiles"
    r"\02b_Esbjerg\lat_55.48_lon_8.40_sla.csv"
)


# --- Launch the Main Script multiple times ---
if __name__ == '__main__':
    from main import main as lstm_main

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
    
    
    
    
    
    
    
    
# #   #RUN WITH DIFFERENT SEEDS   
# import sys
# import os
# import random
# import pandas as pd
# import time

# # --- Adjust Python Path ---
# # Add the directory containing LSTM_main_withRandomness.py to sys.path.
# main_script_dir = r"D:\PhD\LSTM_StormSurge\src\models\LSTM"
# if main_script_dir not in sys.path:
#     sys.path.insert(0, main_script_dir)

# # ===========================
# # Experiment configuration
# # ===========================
# regions_division = "region_division_01"

# regions_list = [
#     "Region1.0", "Region2.0", "Region3.0", "Region4.0", "Region5.0",
#     "Region6.0", "Region7.0", "Region8.0", "Region9.0", "Region10.0",
#     "Region11.0", "Region12.0", "Region13.0", "Region14.0", "Region15.0",
# ]

# point_name = "09_KoegeHavn"

# msl_csv = None  # e.g., "uerra_mslp_1961_2018_lon_8.3_lat_55.4.csv"
# predict_residual_only = True
# use_scaling = True

# # how many independent training runs?
# num_seeds = 25

# input_bins = [
#      (0, -71, 1),
#      (-72, -168, 6),    # 6h mean (3–7d)
#      (-169, -337, 24),  # daily mean (7–14d)
#      (-338, -1177, 168) # weekly mean (14–49d)
#  ]


# # input_bins = [
# #     (0, -36, 1),
# # ]

# sequence_length = sum((abs(s - e) // st) + 1 for s, e, st in input_bins)



# hidden_size   = 84
# num_layers    = 4
# learning_rate = 0.001418
# batch_size    = 785
# num_epochs    = 34

# quantiles      = [0.1, 0.50, 0.9]
# scale_quantile = [4.9, 1, 4.9]
# quantile_pairs = [(0.1, 0.9)]

# peak_threshold          = 90
# scaling_factor          = 2.4
# extreme_threshold       = 95
# scaling_factor_extreme  = 1.6

# include_leadtime = True
# leadtime         = 36

# included_years = [1961, 2018]

# test_obs = False
# observational_data_path = r"D:\PhD\LSTM_StormSurge\data\raw\observations\CombinedDataFiles\02b_Esbjerg\lat_55.48_lon_8.40_sla.csv"

# # Optional: will be set per seed by the launcher (nice for logging)
# random_seed = None

# # ===========================
# # Multi-seed launcher
# # ===========================
# if __name__ == '__main__':
#     from LSTM_main_withRandomness import main as lstm_main

#     # --- Create parent "seed experiment" folder ---
#     timestamp_suffix = time.strftime("%Y%m%d_%H%M%S")

#     if include_leadtime:
#         lt_hours = int(leadtime)
#         experiment_dir = os.path.join(
#             r"D:\PhD\LSTM_StormSurge\results",
#             point_name,
#             f"{len(regions_list)}_regions",
#             f"run_{timestamp_suffix}_{lt_hours}h_seedExperiment"
#         )
#     else:
#         experiment_dir = os.path.join(
#             r"D:\PhD\LSTM_StormSurge\results",
#             point_name,
#             f"{len(regions_list)}_regions",
#             f"run_{timestamp_suffix}_NoLead_seedExperiment"
#         )

#     os.makedirs(experiment_dir, exist_ok=True)
#     print(f"Experiment folder: {experiment_dir}")

#     all_metrics = []

#     # This module object *is* your config
#     cfg_module = sys.modules[__name__]

#     for i in range(num_seeds):
#         # Draw a fresh random seed
#         seed = random.randint(0, 2**31 - 1)
#         cfg_module.random_seed = seed  # you can also log this inside main

#         # Create a dedicated subfolder for this seed
#         seed_dir_name = f"run_seed_{i+1:02d}"
#         seed_dir = os.path.join(experiment_dir, seed_dir_name)
#         os.makedirs(seed_dir, exist_ok=True)

#         print(f"\n=== Running model with seed {seed} ({i+1}/{num_seeds}) ===")
#         print(f"Seed run directory: {seed_dir}")

#         # one full train/val/test run
#         metrics = lstm_main(cfg_module=cfg_module, seed=seed, run_dir=seed_dir)
#         all_metrics.append(metrics)

#     # ===== Aggregate results across seeds =====
#     metrics_df = pd.DataFrame(all_metrics)
#     print("\nPer-seed metrics:")
#     print(metrics_df)

#     # Compute mean / std / min / max for each metric (excluding 'seed')
#     if "seed" in metrics_df.columns:
#         summary = metrics_df.drop(columns=["seed"]).agg(['mean', 'std', 'min', 'max'])
#     else:
#         summary = metrics_df.agg(['mean', 'std', 'min', 'max'])

#     print("\n=== Multi-seed summary (uncertainty bands) ===")
#     print(summary)

#     # Save CSVs into the experiment folder
#     metrics_csv = os.path.join(experiment_dir, "multi_seed_raw_metrics.csv")
#     summary_csv = os.path.join(experiment_dir, "multi_seed_summary.csv")

#     metrics_df.to_csv(metrics_csv, index=False)
#     summary.to_csv(summary_csv)

#     print(f"\nSaved per-seed metrics to: {metrics_csv}")
#     print(f"Saved summary metrics to:   {summary_csv}")
