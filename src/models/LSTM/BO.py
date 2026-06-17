import os
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from bayes_opt import BayesianOptimization
import config
import importlib
import shutil
import random
import time
from sklearn.metrics import mean_absolute_error, r2_score

# Ensure utilities on path
_repo_root = Path(__file__).resolve().parents[3]
functions_path = str(_repo_root / "src" / "utils" / "model_functions")
if functions_path not in sys.path:
    sys.path.insert(0, functions_path)

class_path = str(Path(__file__).resolve().parent / "classes")
if class_path not in sys.path:
    sys.path.append(class_path)

training_path = str(Path(__file__).resolve().parent / "training")
if training_path not in sys.path:
    sys.path.append(training_path)

# Load functions
from load_variable_data_dynamic import load_variable_data_dynamic
from find_column_names import find_column, find_columns
from create_sequences_binned import create_sequences_binned
from kge import kge
from rme_peak import rme_peak
from logging_functions_test import setup_logging

from LSTM_dropout import SimpleLSTMModel
from losses import JointQuantileLoss
from training import train_model


def main(point_name=None):
    # allow overriding config.point_name
    if point_name is not None:
        config.point_name = point_name

    # Reload config ONLY if it came from a file, not from the running script
    if getattr(config, "__name__", "") != "__main__":
        importlib.reload(config)


    # Config settings
    input_bins             = config.input_bins
    quantiles              = config.quantiles
    scale_quantile         = config.scale_quantile
    peak_threshold         = config.peak_threshold
    extreme_threshold      = config.extreme_threshold
    scaling_factor         = config.scaling_factor
    scaling_factor_extreme = config.scaling_factor_extreme
    use_scaling            = config.use_scaling
    include_leadtime       = config.include_leadtime
    leadtime               = config.leadtime
    regions_list           = config.regions_list
    point_name             = config.point_name
    msl_csv                = config.msl_csv
    #num_epochs             = config.num_epochs # Not relevant when early stopping is implemented

    # Keep base copies for BO to modify from
    base_scale_quantile         = scale_quantile
    base_scaling_factor         = scaling_factor
    base_scaling_factor_extreme = scaling_factor_extreme

    # Data directories
    _custom = getattr(config, "data_root", None)
    _data_root = Path(_custom) if _custom else _repo_root / "data" / "processed"
    sla_dir   = str(_data_root / "sla_points" / "detide" / point_name)
    ua_va_dir = str(_data_root / "ua_va_points" / point_name)
    atm_csv   = str(_data_root / "atm_pressure" / msl_csv) if msl_csv else None

    ua_va_regions_base = str(_data_root / "ua_va_regions")
    regions_dir        = os.path.join(ua_va_regions_base, config.regions_division)

    # Logging + device (lead time reflected in output folder name)
    _results_root = str(_repo_root / "results")
    if include_leadtime:
        lt_hours = int(leadtime)
        run_dir = os.path.join(
            _results_root,
            point_name,
            f"{len(regions_list)}_regions",
            f"run_{datetime.now():%Y%m%d_%H%M%S}_BO_{lt_hours}h_lead_NO_ALPHA"
        )
    else:
        run_dir = os.path.join(
            _results_root,
            point_name,
            f"{len(regions_list)}_regions",
            f"run_{datetime.now():%Y%m%d_%H%M%S}_BO_NoLead_NO_ALPHA"
        )
    os.makedirs(run_dir, exist_ok=True)
    progress_log_path = os.path.join(run_dir, "bo_progress.txt")
    
    def log_bo_progress(message: str):
        """
        Append a line to the BO progress log and also print to console.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"{timestamp} | {message}"
        print(line)
        with open(progress_log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


    # Save the exact input bins used in this run
    seq_len = sum((abs(s - e) // st) + 1 for s, e, st in input_bins)
    with open(os.path.join(run_dir, "input_bins.txt"), "w", encoding="utf-8") as f:
        f.write(f"timestamp: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"point_name: {point_name}\n")
        f.write(f"leadtime_hours: {int(leadtime) if include_leadtime else 0}\n")
        f.write(f"regions_division: {config.regions_division}\n")
        f.write(f"regions_list: {', '.join(regions_list)}\n")
        f.write(f"sequence_length: {seq_len}\n")
        f.write("bo_variant: Bayesian Optimization (SimpleLSTMModel)\n")
        f.write("input_bins:\n")
        for (s, e, st) in input_bins:
            f.write(f"  - start={s:5d}  end={e:5d}  step={st}\n")

    # Copy config to output folder
    shutil.copy(config.__file__, run_dir)
    setup_logging(run_dir, datetime.now().strftime('%Y%m%d_%H%M%S'))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load + merge data
    data_dict = {
        'ua'    : load_variable_data_dynamic(ua_va_dir, 'ua', config.included_years, regions_list),
        'va'    : load_variable_data_dynamic(ua_va_dir, 'va', config.included_years, regions_list),
        'res'   : load_variable_data_dynamic(sla_dir,   'residual', config.included_years, regions_list),
        'ua_reg': load_variable_data_dynamic(regions_dir, 'ua', config.included_years, regions_list),
        'va_reg': load_variable_data_dynamic(regions_dir, 'va', config.included_years, regions_list),
    }

    df = None
    for d in data_dict.values():
        if d is None:
            continue
        df = d if df is None else pd.merge(df, d, on='time', how='outer')
    if atm_csv:
        m = pd.read_csv(atm_csv)
        m['time'] = pd.to_datetime(m['datetime'])
        m.drop('datetime', axis=1, inplace=True)
        df = pd.merge(df, m, on='time', how='inner')

    ua_cols = find_columns(df, 'ua')
    va_cols = find_columns(df, 'va')
    res_col = find_column(df, 'residual')

    # Add tide to the df so we can add it back at eval
    df["reconstructed_tide"] = data_dict["res"]["reconstructed_tide"]
    tide_col = "reconstructed_tide"

    # Residual-only target (we train on residuals). If total WL should be target, set predict_residual_only=False
    if not getattr(config, "predict_residual_only", True):
        df[res_col] = df[res_col] + df[tide_col]

    cols = ['time'] + ua_cols + va_cols + (['msl_pressure'] if atm_csv else []) + [tide_col, res_col]
    df   = df[cols].sort_values('time').dropna().reset_index(drop=True)

    # If "include leadtime" water level variables is "lagged" by leadtime and included as X
    if include_leadtime:
        lr = int(leadtime)
        df.insert(df.columns.get_loc(res_col), 'lagged_residual', df[res_col].shift(lr))
        df = df.iloc[lr:].reset_index(drop=True)

    n     = len(df)
    i1,i2 = int(0.7*n), int(0.8*n)
    train_df, val_df = df.iloc[:i1].copy(), df.iloc[i1:i2].copy()
    # Convert percentile thresholds to actual data values (like in main)

    # Data is scaled if use_scaling = True
    scalers  = {}
    features = [c for c in train_df.columns if c!='time']
    if use_scaling:
        for col in features:
            mms = MinMaxScaler()
            train_df[col] = mms.fit_transform(train_df[[col]])
            val_df[col]   = mms.transform(val_df[[col]])
            scalers[col]  = mms

    # Threshold for "peaks" and "extremes"
    threshold_value = np.percentile(train_df[res_col], peak_threshold)
    extreme_threshold_value = np.percentile(train_df[res_col], extreme_threshold)

    tr_vals = train_df.drop('time', axis=1).values
    vl_vals = val_df.drop('time', axis=1).values
    
    print("DEBUG:", point_name)
    print("  tr_vals.shape:", tr_vals.shape)
    print("  vl_vals.shape:", vl_vals.shape)
    print("  input_bins:", input_bins)

    X_tr_np, y_tr_np = create_sequences_binned(tr_vals, input_bins)
    X_vl_np, y_vl_np = create_sequences_binned(vl_vals, input_bins)

    X_tr = torch.tensor(X_tr_np, dtype=torch.float32)              
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32).view(-1, 1)  
    X_vl = torch.tensor(X_vl_np, dtype=torch.float32)              
    y_vl = torch.tensor(y_vl_np, dtype=torch.float32).view(-1, 1)  


    from TimeseriesDataset import TimeSeriesDataset

    epoch_counts     = []
    epoch_stds       = []
    rme_peaks        = []
    rme_peaks_std    = []
    kge_stds         = []
    iteration_times  = []
    mc_runs_done     = []

    mae_means        = []
    mae_stds         = []
    r2_means         = []
    r2_stds          = []

    mil_means        = []
    mil_stds         = []
    icp_means        = []
    icp_stds         = []
    
    rme_min          = []
    rme_max          = []
    kge_min          = []
    kge_max          = []
    mae_min          = []
    mae_max          = []
    r2_min           = []
    r2_max           = []

    # --- Capture outer variables as default args to avoid NameError if cleaned later ---
   
    def lstm_objective(
            hidden_size,
            num_layers,
            lr,
            batch_size_opt,
            scale_last_q,
            scale_factor,
            extreme_scale,
            X_tr=X_tr, y_tr=y_tr, X_vl=X_vl, y_vl=y_vl,
            val_df=val_df, scalers=scalers,
            res_col=res_col, tide_col=tide_col,
            quantiles=quantiles,
            base_scale_quantile=base_scale_quantile,
            peak_threshold=peak_threshold, extreme_threshold=extreme_threshold,
            use_scaling=use_scaling, config=config, device=device
    ):
        # Number of stochastic model runs per BO evaluation
        N_MC_RUNS = 10
        PER_RUN_TIME_LIMIT = 15 * 60.0  # 15 minutes in seconds

        
        hs = int(round(hidden_size))
        nl = int(round(num_layers))
        bs = int(round(batch_size_opt))

        # Start from the base quantile weights and override the last one
        scales = list(base_scale_quantile)
        if len(scales) > 0:
            scales[-1] *= float(scale_last_q)

        # DataLoaders can be reused across the MC runs
        tr_ld = DataLoader(TimeSeriesDataset(X_tr, y_tr), batch_size=bs, shuffle=True)
        vl_ld = DataLoader(TimeSeriesDataset(X_vl, y_vl), batch_size=bs, shuffle=False)
        

        max_epochs = 100   # train at most 100 epochs
        patience   = 10 #10

        kge_scores_all    = []
        rme_values_all    = []
        epochs_all        = []
        run_times_all     = []

        mae_scores_all    = []
        r2_scores_all     = []

        mil_scores_all    = []
        icp_scores_all    = []

        total_start_time = time.time()

        # Precompute median and interval quantile indices
        median_idx = quantiles.index(0.5)
        # prefer 0.1/0.9 if available, else min/max quantiles
        if 0.1 in quantiles and 0.9 in quantiles:
            low_q_idx = quantiles.index(0.1)
            high_q_idx = quantiles.index(0.9)
            has_interval = True
        elif len(quantiles) >= 2:
            # use min & max quantiles as fallback
            low_q_idx = int(np.argmin(quantiles))
            high_q_idx = int(np.argmax(quantiles))
            has_interval = True
        else:
            low_q_idx = high_q_idx = None
            has_interval = False

        for run_idx in range(N_MC_RUNS):
            run_start_time = time.time()

            # fresh model + loss + optimizer for each run
            model = SimpleLSTMModel(X_tr.shape[2], hs, nl, len(quantiles)).to(device)
            crit  = JointQuantileLoss(
                quantiles=quantiles,
                scale_quantile=scales,
                threshold=threshold_value,
                extreme_threshold=extreme_threshold_value,
                scaling_factor=float(scale_factor),
                scaling_factor_extreme=float(extreme_scale),
            )
            optm  = torch.optim.Adam(model.parameters(), lr=lr)
            
            
            
            # train with early stopping
            best_state_dict, train_losses, val_losses, best_val_loss, best_epoch = train_model(
                model=model,
                criterion=crit,
                optimizer=optm,
                train_loader=tr_ld,
                val_loader=vl_ld,
                max_epochs=max_epochs,
                patience=patience,
                logger=None,
            )

            # restore best checkpoint
            if best_state_dict is not None:
                model.load_state_dict(best_state_dict)
            del best_state_dict
            

            # evaluate on validation set
            preds_med = []
            preds_low = []
            preds_high = []
            acts = []

            with torch.no_grad():
                for Xb, yb in vl_ld:
                    Xb = Xb.to(device)
                    yb = yb.to(device)
                    out = model(Xb).cpu().numpy()  # shape (batch, n_quantiles)

                    preds_med.append(out[:, median_idx])

                    if has_interval:
                        preds_low.append(out[:, low_q_idx])
                        preds_high.append(out[:, high_q_idx])

                    acts.append(yb.cpu().numpy().flatten())

            p_med = np.concatenate(preds_med)
            a     = np.concatenate(acts)       
            
            
            if has_interval:
                p_low  = np.concatenate(preds_low)
                p_high = np.concatenate(preds_high)

            # inverse-scale residuals (if scaled)
            if use_scaling:
                scaler_res = scalers[res_col]
                p_med = scaler_res.inverse_transform(p_med.reshape(-1, 1)).flatten()
                a     = scaler_res.inverse_transform(a.reshape(-1, 1)).flatten()

                if has_interval:
                    p_low  = scaler_res.inverse_transform(p_low.reshape(-1, 1)).flatten()
                    p_high = scaler_res.inverse_transform(p_high.reshape(-1, 1)).flatten()

            # add tide for TOTAL WL metrics, if we trained on residuals
            if getattr(config, "predict_residual_only", True):
                tide_full = val_df[tide_col].values
                tide_eval = tide_full[-len(p_med):]  # align
                if use_scaling:
                    tide_scaler = scalers[tide_col]
                    tide_eval = tide_scaler.inverse_transform(
                        tide_eval.reshape(-1, 1)
                    ).ravel()
                p_med = p_med + tide_eval
                a     = a + tide_eval

                if has_interval:
                    p_low  = p_low + tide_eval
                    p_high = p_high + tide_eval

            # Metrics on median prediction
            _, _, _, kge_score = kge(p_med, a)
            rme_results  = rme_peak(p_med, a, percentile=peak_threshold)
            rme_value    = rme_results['RME_peak']
            
            mae_value = mean_absolute_error(a, p_med)
            r2_value  = r2_score(a, p_med)

            # MIL & ICP on prediction interval
            if has_interval:
                interval_lengths = p_high - p_low
                mil_value = float(np.nanmean(interval_lengths))
                icp_value = float(np.mean((a >= p_low) & (a <= p_high)))
            else:
                mil_value = np.nan
                icp_value = np.nan

            kge_scores_all.append(kge_score)
            rme_values_all.append(rme_value)
            epochs_all.append(best_epoch)

            mae_scores_all.append(mae_value)
            r2_scores_all.append(r2_value)
            mil_scores_all.append(mil_value)
            icp_scores_all.append(icp_value)

            run_elapsed = time.time() - run_start_time
            run_times_all.append(run_elapsed)

            # --- Progress for each Monte Carlo run ---
            run_msg = (
                f"MC run {run_idx+1}/{N_MC_RUNS} finished in {run_elapsed/60:.2f} minutes "
                f"(KGE={kge_score:.4f}, RME_peak={rme_value:.4f}, "
                f"MIL={mil_value:.4f}, ICP={icp_value:.3f}, "
                f"best_val_loss={best_val_loss:.6f}, epochs={best_epoch})"
            )
            log_bo_progress(run_msg)


            # per-run cleanup to avoid memory buildup
            del model, optm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            import gc; gc.collect()
            
            # --- Time cap: stop MC runs if this run took more than 10 minutes ---
            if run_elapsed > PER_RUN_TIME_LIMIT:
                print(
                    f"      Run {run_idx+1}/{N_MC_RUNS} exceeded {PER_RUN_TIME_LIMIT/60:.1f} minutes. "
                    f"Stopping further MC runs for this BO iteration."
                )
                break

            
        runs_done = len(kge_scores_all)
        # aggregate across MC runs
        mean_kge    = float(np.nanmean(kge_scores_all)) if len(kge_scores_all) > 0 else -9999.0
        mean_rme    = float(np.nanmean(rme_values_all)) if len(rme_values_all) > 0 else np.nan
        mean_epochs = float(np.nanmean(epochs_all)) if len(epochs_all) > 0 else np.nan

        std_kge     = float(np.nanstd(kge_scores_all)) if len(kge_scores_all) > 0 else np.nan
        std_rme     = float(np.nanstd(rme_values_all)) if len(rme_values_all) > 0 else np.nan
        std_epochs  = float(np.nanstd(epochs_all)) if len(epochs_all) > 0 else np.nan

        mean_mae    = float(np.nanmean(mae_scores_all)) if len(mae_scores_all) > 0 else np.nan
        mean_r2     = float(np.nanmean(r2_scores_all))  if len(r2_scores_all)  > 0 else np.nan
        std_mae     = float(np.nanstd(mae_scores_all))  if len(mae_scores_all) > 0 else np.nan
        std_r2      = float(np.nanstd(r2_scores_all))   if len(r2_scores_all)  > 0 else np.nan

        mean_mil    = float(np.nanmean(mil_scores_all)) if len(mil_scores_all) > 0 else np.nan
        mean_icp    = float(np.nanmean(icp_scores_all)) if len(icp_scores_all) > 0 else np.nan
        std_mil     = float(np.nanstd(mil_scores_all))  if len(mil_scores_all) > 0 else np.nan
        std_icp     = float(np.nanstd(icp_scores_all))  if len(icp_scores_all) > 0 else np.nan

        min_rme    = float(np.nanmin(rme_values_all)) if len(rme_values_all)>0 else np.nan
        max_rme    = float(np.nanmax(rme_values_all)) if len(rme_values_all)>0 else np.nan

        min_kge    = float(np.nanmin(kge_scores_all)) if len(kge_scores_all)>0 else np.nan
        max_kge    = float(np.nanmax(kge_scores_all)) if len(kge_scores_all)>0 else np.nan

        min_mae_v  = float(np.nanmin(mae_scores_all)) if len(mae_scores_all)>0 else np.nan
        max_mae_v  = float(np.nanmax(mae_scores_all)) if len(mae_scores_all)>0 else np.nan

        min_r2_v   = float(np.nanmin(r2_scores_all)) if len(r2_scores_all)>0 else np.nan
        max_r2_v   = float(np.nanmax(r2_scores_all)) if len(r2_scores_all)>0 else np.nan




        total_elapsed = time.time() - total_start_time
        

        # store means and stds for this BO iteration
        epoch_counts.append(mean_epochs)
        epoch_stds.append(std_epochs)
        rme_peaks.append(mean_rme)
        rme_peaks_std.append(std_rme)
        kge_stds.append(std_kge)
        iteration_times.append(total_elapsed)

        mae_means.append(mean_mae)
        mae_stds.append(std_mae)
        r2_means.append(mean_r2)
        r2_stds.append(std_r2)

        mil_means.append(mean_mil)
        mil_stds.append(std_mil)
        icp_means.append(mean_icp)
        icp_stds.append(std_icp)
        
        mc_runs_done.append(runs_done)
        
        rme_min.append(min_rme)
        rme_max.append(max_rme)
        
        kge_min.append(min_kge)
        kge_max.append(max_kge)
        
        mae_min.append(min_mae_v)
        mae_max.append(max_mae_v)
        
        r2_min.append(min_r2_v)
        r2_max.append(max_r2_v)
        



        summary_line_1 = (
            f"BO iteration with up to {N_MC_RUNS} MC runs finished in "
            f"{total_elapsed/60:.2f} minutes"
        )
        summary_line_2 = (
            f"  Summary: mean_KGE={mean_kge:.4f} ± {std_kge:.4f}, "
            f"mean_RME_peak={mean_rme:.4f} ± {std_rme:.4f}, "
            f"mean_MAE={mean_mae:.4f} ± {std_mae:.4f}, "
            f"mean_R2={mean_r2:.4f} ± {std_r2:.4f}, "
            f"mean_epochs={mean_epochs:.2f} ± {std_epochs:.2f}"
        )
        
        log_bo_progress(summary_line_1)
        log_bo_progress(summary_line_2)

        # cleanup loaders as well
        del tr_ld, vl_ld
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc; gc.collect()

        return mean_kge if not np.isnan(mean_kge) else -9999.0


    pbounds = {
        'hidden_size'   : (32, 128),
        'num_layers'    : (1, 4),
        'lr'            : (1e-4, 1e-2),
        'batch_size_opt': (500, 1300),
        'scale_last_q'  : (1, 3),
        'scale_factor'  : (1, 10),
        'extreme_scale' : (1, 3),
    }

    optimizer_bo = BayesianOptimization(
        f=lstm_objective,
        pbounds=pbounds,
        random_state=42,
    )
    
    # Tell GP the objective is noisy (std ~0.08 => var ~0.0064)
    #optimizer_bo.set_gp_params(alpha=config.gp_alpha)

    # Run BO with defensive cleanup even on error
    try:
        #optimizer_bo.maximize(init_points=100, n_iter=100)
        optimizer_bo.maximize(init_points=30, n_iter=20)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc; gc.collect()

    print("Best hyperparameters found:", optimizer_bo.max)

    records = []
    for i, res in enumerate(optimizer_bo.res):
        rec = {
            'target (KGE)': res['target'],       # mean KGE used by BO
            'KGE_std': kge_stds[i],
            'KGE_min': kge_min[i],
            'KGE_max': kge_max[i],
            **res['params'],
            'epochs': epoch_counts[i],     # mean epochs
            'epochs_std': epoch_stds[i],
            'RME_peak': rme_peaks[i],          # mean RME_peak
            'RME_peak_std': rme_peaks_std[i],
            'RME_peak_min': rme_min[i],
            'RME_peak_max': rme_max[i],
            'MAE': mae_means[i],
            'MAE_std': mae_stds[i],
            'MAE_min': mae_min[i],
            'MAE_max': mae_max[i],
            'R2': r2_means[i],
            'R2_std': r2_stds[i],
            'R2_min': r2_min[i],
            'R2_max': r2_max[i],
            'MIL': mil_means[i],
            'MIL_std': mil_stds[i],
            'ICP': icp_means[i],
            'ICP_std': icp_stds[i],
            'MC_runs_done': mc_runs_done[i],
            'wall_time_min': iteration_times[i] / 60.0,
        }
        records.append(rec)

    log_df = pd.DataFrame(records)
    log_csv = os.path.join(run_dir, 'bayes_log.csv')
    log_df.to_csv(log_csv, index=False)
    print(f"Bayesian optimization log saved to: {log_csv}")

    # --- defensive cleanup of big tensors/arrays/objects (after BO is done) ---
    del X_tr, y_tr, X_vl, y_vl, X_tr_np, y_tr_np, X_vl_np, y_vl_np
    del train_df, val_df, df, data_dict, scalers
    del optimizer_bo, records, log_df
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc; gc.collect()

    # ensure log handlers are flushed/closed
    import logging
    logging.shutdown()


# if __name__ == '__main__':
#     # Example: pass point_name from CLI args or defaults
#     if len(sys.argv) > 1:
#         main(point_name=sys.argv[1])
#     else:
#         main()

if __name__ == '__main__':
    import traceback
    import sys
    import os

    try:
        if len(sys.argv) > 1:
            main(point_name=sys.argv[1])
        else:
            main()
    except Exception:
        # Always write full traceback to a file in the current directory
        err_log = os.path.join(os.getcwd(), "bo_error.log")
        with open(err_log, "w", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        print(f"\n[ERROR] An exception occurred. Full traceback written to {err_log}", file=sys.stderr)
        raise



