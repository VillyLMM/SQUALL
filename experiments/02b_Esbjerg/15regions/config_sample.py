import sys
import os
import gc
import torch
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[3]

# points main.py / BO.py at the sample data instead of the full dataset
data_root = str(_repo_root / "data" / "sample" / "processed")
geodata_base = str(_repo_root / "data" / "sample" / "geodata")

N_RUNS = 3

main_script_dir = str(_repo_root / "src" / "models" / "LSTM")
if main_script_dir not in sys.path:
    sys.path.insert(0, main_script_dir)

regions_division = "region_division_01"

regions_list = [
    "Region1.0", "Region2.0", "Region3.0", "Region4.0", "Region5.0",
    "Region6.0", "Region7.0", "Region8.0", "Region9.0", "Region10.0",
    "Region11.0", "Region12.0", "Region13.0", "Region14.0", "Region15.0",
]

point_name = "02b_Esbjerg"
msl_csv = None
predict_residual_only = False
use_scaling = True

input_bins = [
    (0, -36, 1),
    (-72, -168, 6),
    (-169, -337, 24),
    (-338, -1177, 168)
]

sequence_length = sum((abs(s - e) // st) + 1 for s, e, st in input_bins)

hidden_size   = 63
num_layers    = 3
learning_rate = 0.003897
batch_size    = 512
num_epochs    = 20

quantiles      = [0.1, 0.50, 0.9]
scale_quantile = [1.22, 1, 1.22]
quantile_pairs = [(0.1, 0.9)]

peak_threshold          = 90
scaling_factor          = 9.7
extreme_threshold       = 95
scaling_factor_extreme  = 2.7

include_leadtime = False
leadtime         = 6

# 5-year slice included in data/sample/
included_years = [2000, 2004]

test_obs = False
observational_data_path = None

if __name__ == '__main__':
    from main import main as lstm_main

    for run_idx in range(N_RUNS):
        print(f"\n--- Run {run_idx + 1}/{N_RUNS} ---")
        lstm_main()
        torch.cuda.empty_cache()
        gc.collect()
