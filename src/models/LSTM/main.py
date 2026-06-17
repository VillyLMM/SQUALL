import random
import numpy as np
import torch

def set_seed(seed: int):
    random.seed(seed)                       # Python RNG
    np.random.seed(seed)                    # NumPy RNG
    torch.manual_seed(seed)                 # CPU RNG
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)    # all CUDA devices
    # make CUDA convs deterministic (may slow you down a bit):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    import os
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import sys
    import shutil
    import time
    from datetime import datetime
    import pandas as pd
    import warnings
    warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)
    import numpy as np
    import torch
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from torch.utils.data import DataLoader, Dataset
    import torch.nn as nn
    import logging
    import matplotlib.pyplot as plt
    import pickle
    import copy
    
    # config
    import config
    
    # pick a seed
    # SEED = getattr(config, "random_seed", 42)
    # set_seed(SEED)
    
    use_scaling = config.use_scaling
    sequence_length = config.sequence_length
    hidden_size = config.hidden_size
    num_layers = config.num_layers
    num_epochs = config.num_epochs
    batch_size = config.batch_size
    learning_rate = config.learning_rate
    input_bins = config.input_bins

    quantiles = config.quantiles
    scale_quantile = config.scale_quantile
    quantile_pairs = config.quantile_pairs

    peak_threshold = config.peak_threshold
    scaling_factor = config.scaling_factor
    extreme_threshold = config.extreme_threshold
    scaling_factor_extreme = config.scaling_factor_extreme

    include_leadtime = config.include_leadtime
    leadtime = config.leadtime
    included_years = config.included_years

    regions_division = config.regions_division
    regions_list = config.regions_list
    point_name = config.point_name
    
    # New parameters for observational testing
    test_obs = getattr(config, "test_obs", False)
    observational_data_path = getattr(config, "observational_data_path", None)

    # paths
    from pathlib import Path
    _repo_root = Path(__file__).resolve().parents[3]
    _custom = getattr(config, "data_root", None)
    _data_root = Path(_custom) if _custom else _repo_root / "data" / "processed"
    sla_base = str(_data_root / "sla_points" / "detide")
    ua_va_points_base = str(_data_root / "ua_va_points")
    ua_va_regions_base = str(_data_root / "ua_va_regions")
    atm_pressure_dir = str(_data_root / "atm_pressure")
    _custom_geo = getattr(config, "geodata_base", None)
    geodata_base = _custom_geo if _custom_geo else str(_repo_root / "data" / "geodata")

    geodata_dir = os.path.join(geodata_base, regions_division)
    sla_dir = os.path.join(sla_base, point_name)
    ua_va_points_dir = os.path.join(ua_va_points_base, point_name)
    regions_dir_parent = os.path.join(ua_va_regions_base, regions_division)

    # set up output folder
    save_plots = True
    num_regions = len(regions_list)
    results_dir = os.path.join(str(_repo_root / "results"), point_name, f"{num_regions}_regions")
    timestamp_suffix = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if include_leadtime:
        lt_hours = int(leadtime)  # should already be in hours
        run_dir = os.path.join(
            str(_repo_root / "results"),
            point_name,
            f"{len(regions_list)}_regions",
            f"run_{datetime.now():%Y%m%d_%H%M%S}_{lt_hours}h"
        )
    else:
        run_dir = os.path.join(
            str(_repo_root / "results"),
            point_name,
            f"{len(regions_list)}_regions",
            f"run_{datetime.now():%Y%m%d_%H%M%S}_NoLead"
        )
    
    #run_dir = os.path.join(results_dir, f"run_{timestamp_suffix}")
    
    
    os.makedirs(run_dir, exist_ok=True)
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    try:
        config_path = os.path.realpath(config.__file__)
        shutil.copy(config_path, os.path.join(run_dir, os.path.basename(config_path)))
    except Exception as e:
        print(f"Warning: Could not copy config file: {e}")

    # logging and device
    if config.msl_csv is not None:
        msl_csv_file = os.path.join(atm_pressure_dir, config.msl_csv)
    else:
        msl_csv_file = None
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
       
    # Ensure utilities on path
    functions_path = str(_repo_root / "src" / "utils" / "model_functions")
    if functions_path not in sys.path:
        sys.path.insert(0, functions_path)

    class_path = str(Path(__file__).resolve().parent / "classes")
    if class_path not in sys.path:
        sys.path.append(class_path)

    training_path = str(Path(__file__).resolve().parent / "training")
    if training_path not in sys.path:
        sys.path.append(training_path)
        
    from load_variable_data_dynamic import load_variable_data_dynamic
    from plot_zoomed_predictions_wUncertainty import plot_zoomed_predictions_wUncertainty
    from evaluate_quantiles_wQuantiles import evaluate_quantiles, evaluate_multiple_quantiles
    from logging_functions_test import setup_logging, log_user_inputs, log_metrics, log_detailed_quantile_metrics
    from extract_and_plot_peaks import plot_window_peak_comparison
    from create_sequences_binned import create_sequences_binned
    from find_column_names import find_column, find_columns
    from plot_loss_curves_wQuantiles import plot_loss_curves_wQuantiles
    from plot_geo_points import plot_geographical_data
    from plot_data_pdf import plot_data_pdf
    from plot_predicted_actual_density import plot_predicted_actual_density, plot_predicted_actual_density_simple
    from evaluate_quantiles_intervals import evaluate_quantile_intervals
    from kge import kge
    from rme_peak import rme_peak
    
    from LSTM_dropout import SimpleLSTMModel
    from losses import JointQuantileLoss

    log_file = setup_logging(run_dir, timestamp_suffix)

    # load and merge input data
    data_dict = {}
    data_dict["ua"] = load_variable_data_dynamic(ua_va_points_dir, "ua", included_years, regions_list)
    data_dict["va"] = load_variable_data_dynamic(ua_va_points_dir, "va", included_years, regions_list)
    data_dict["residual"] = load_variable_data_dynamic(sla_dir, "residual", included_years, regions_list)
    data_dict["ua_regions"] = load_variable_data_dynamic(os.path.join(ua_va_regions_base, regions_division), "ua", included_years, regions_list)
    data_dict["va_regions"] = load_variable_data_dynamic(os.path.join(ua_va_regions_base, regions_division), "va", included_years, regions_list)

    merged_data = None
    for var in ["ua", "va", "residual", "ua_regions", "va_regions"]:
        if data_dict.get(var) is not None:
            merged_data = data_dict[var] if merged_data is None else pd.merge(merged_data, data_dict[var], on="time", how="outer")
    if msl_csv_file:
        msl_df = pd.read_csv(msl_csv_file)
        msl_df["time"] = pd.to_datetime(msl_df["datetime"])
        msl_df.drop(columns=["datetime"], inplace=True)
        merged_data = pd.merge(merged_data, msl_df, on="time", how="inner")

    merged_data["reconstructed_tide"] = data_dict["residual"]["reconstructed_tide"]
    ua_cols = find_columns(merged_data, "ua")
    va_cols = find_columns(merged_data, "va")
    residual_col = find_column(merged_data, "residual")
    tide_col = find_column(merged_data, "reconstructed_tide")
    if not config.predict_residual_only:
        merged_data[residual_col] += merged_data[tide_col]
    desired_order = (["time"] + ua_cols + va_cols + ([tide_col, "msl_pressure", residual_col] if msl_csv_file else [tide_col, residual_col]))
    merged_data = merged_data[desired_order].sort_values("time").dropna().reset_index(drop=True)
    
    if include_leadtime:
        lt = int(leadtime)
        lagged = merged_data[residual_col].shift(lt)
        merged_data = merged_data.iloc[lt:].copy().reset_index(drop=True)
        merged_data.insert(merged_data.columns.get_loc(residual_col), "lagged_residual", lagged.iloc[lt:].reset_index(drop=True))

    total = len(merged_data)
    i1, i2 = int(0.7*total), int(0.8*total)
    train_data, val_data, test_data = merged_data.iloc[:i1], merged_data.iloc[i1:i2], merged_data.iloc[i2:]

    prefixes = ["ua", "va", "reconstructed_tide", "msl_pressure", "lagged", "residual"]
    scalers = {}
    cols_to_scale = [c for c in merged_data.columns if any(c.startswith(p) for p in prefixes)]
    if use_scaling:
        for c in cols_to_scale:
            mms = MinMaxScaler()
            train_data[c] = mms.fit_transform(train_data[[c]])
            val_data[c] = mms.transform(val_data[[c]])
            test_data[c] = mms.transform(test_data[[c]])
            scalers[c] = mms
    with open(os.path.join(run_dir, "scalers.pkl"), "wb") as f:
        pickle.dump(scalers, f)
    
    train_times = train_data["time"].values
    val_times   = val_data["time"].values
    test_times  = test_data["time"].values
    
    train_vals = train_data.drop(columns=["time"]).values
    val_vals = val_data.drop(columns=["time"]).values
    test_vals = test_data.drop(columns=["time"]).values

    threshold_value = np.percentile(train_vals[:, -1], peak_threshold)
    extreme_threshold_value = np.percentile(train_vals[:, -1], extreme_threshold)
    X_seq_train, y_train = create_sequences_binned(train_vals, input_bins)
    X_seq_val, y_val = create_sequences_binned(val_vals, input_bins)
    X_seq_test, y_test = create_sequences_binned(test_vals, input_bins)

    from TimeseriesDataset import TimeSeriesDataset

    train_loader = DataLoader(TimeSeriesDataset(torch.tensor(X_seq_train, dtype=torch.float32).to(device), torch.tensor(y_train, dtype=torch.float32).view(-1,1).to(device)), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(TimeSeriesDataset(torch.tensor(X_seq_val, dtype=torch.float32).to(device), torch.tensor(y_val, dtype=torch.float32).view(-1,1).to(device)), batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(TimeSeriesDataset(torch.tensor(X_seq_test, dtype=torch.float32).to(device), torch.tensor(y_test, dtype=torch.float32).view(-1,1).to(device)), batch_size=batch_size, shuffle=False)

    # Plot initial data distributions
    fig, ax_main, ax_left, ax_right = plot_data_pdf(y_train, y_val, y_test,
                                                    left_percentile=10, right_percentile=90,
                                                    left_ylim=3.5, right_ylim=3.5,
                                                    figsize=(8, 8))
        
    


    # instantiate model and unified criterion
    model = SimpleLSTMModel(input_size=X_seq_train.shape[2], hidden_size=hidden_size, num_layers=num_layers, output_size=len(quantiles)).to(device)
    criterion = JointQuantileLoss(
        quantiles=quantiles,
        scale_quantile=scale_quantile,
        threshold=threshold_value,
        extreme_threshold=extreme_threshold_value,
        scaling_factor=scaling_factor,
        scaling_factor_extreme=scaling_factor_extreme
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    log_user_inputs(
        directory=run_dir,
        use_scaling=use_scaling,
        sequence_length=sequence_length,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_epochs=num_epochs,
        batch_size=batch_size,
        included_years=included_years,
        X_seq_train=X_seq_train,
        X_seq_val=X_seq_val,
        X_seq_test=X_seq_test,
        input_features=X_seq_train.shape[2],
        scaling_factor=scale_quantile,
        peak_threshold=peak_threshold,
        learning_rate=learning_rate
    )

    # training
    from training import train_model
    
    
    max_epochs = 100
    patience = 10
    
    # best_model_state, train_losses, val_losses, best_val_loss, best_epoch = train_model(
    #     model=model,
    #     criterion=criterion,
    #     optimizer=optimizer,
    #     train_loader=train_loader,
    #     val_loader=val_loader,
    #     max_epochs=num_epochs,
    #     patience=10,
    #     logger=logging.getLogger(),  # or logger=None
    # )
    
    # train and record wall time
    train_start_time = time.perf_counter()
    
    best_model_state, train_losses, val_losses, best_val_loss, best_epoch = train_model(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=max_epochs,
        patience=patience,
        logger=logging.getLogger(),
    )
    
    train_end_time = time.perf_counter()
    training_time_sec = train_end_time - train_start_time
    
    print(f"\nTraining time (wall-clock): {training_time_sec:.2f} seconds "
          f"({training_time_sec/3600:.2f} hours)")
    logging.info(f"Training time (wall-clock): {training_time_sec:.2f} seconds "
                 f"({training_time_sec/3600:.2f} hours)")
    # save model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)


    model_save_path = os.path.join(run_dir, "trained_lstm_model.pth")
    torch.save(model.state_dict(), model_save_path)
    logging.info(f"Model saved to {model_save_path}")
    print(f"Model saved to {model_save_path}")


    
    # inference and record wall time
    model.eval()
    
    # Warm-up (important for GPU timing stability)
    with torch.no_grad():
        for X_batch, _ in test_loader:
            _ = model(X_batch)
            break
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    infer_start_time = time.perf_counter()
    
    predictions, actuals = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            predictions.append(outputs.cpu().numpy())
            actuals.append(y_batch.cpu().numpy())
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    infer_end_time = time.perf_counter()
    inference_time_sec = infer_end_time - infer_start_time
    
    # concatenate after timing
    predictions = np.concatenate(predictions)
    actuals = np.concatenate(actuals)
    
    n_samples = len(actuals)
    time_per_sample = inference_time_sec / n_samples
    
    print(f"\nInference time (total): {inference_time_sec:.4f} seconds")
    print(f"Inference time per sample: {time_per_sample*1000:.6f} ms")
    print(f"Number of samples: {n_samples}")
    
    logging.info(f"Inference time (total): {inference_time_sec:.4f} seconds")
    logging.info(f"Inference time per sample: {time_per_sample*1000:.6f} ms")
    logging.info(f"Number of samples: {n_samples}")

    
    median_pred = predictions[:, criterion.median_index]
    lower_preds = [predictions[:, idx] for idx in criterion.lower_indices]
    upper_preds = [predictions[:, idx] for idx in criterion.upper_indices]
    
    if use_scaling:
        residual_scaler = scalers[residual_col]
        lower_preds_inverse = [residual_scaler.inverse_transform(p.reshape(-1, 1)).flatten() for p in lower_preds]
        median_pred_inverse = residual_scaler.inverse_transform(median_pred.reshape(-1, 1)).flatten()
        upper_preds_inverse = [residual_scaler.inverse_transform(p.reshape(-1, 1)).flatten() for p in upper_preds]
        actuals_inverse = residual_scaler.inverse_transform(actuals.reshape(-1, 1)).flatten()
    else:
        lower_preds_inverse = lower_preds
        median_pred_inverse = median_pred
        upper_preds_inverse = upper_preds
        actuals_inverse = actuals
    
    predictions_inverse = np.column_stack([*lower_preds_inverse, median_pred_inverse, *upper_preds_inverse])
    
    
    
    
    
    
    
    #Add Astronomical tides to predictions before model evaluation
    #1. Extract the reconstructed tide for your test period
    if config.predict_residual_only:
        tide_full = test_data[tide_col].values
        n_preds = len(median_pred_inverse)
        tide_test = tide_full[-n_preds:]

        if use_scaling:
            tide_scaler = scalers[tide_col]
            tide_test = tide_scaler.inverse_transform(tide_test.reshape(-1,1)).flatten()

        median_pred_inverse = median_pred_inverse + tide_test
        actuals_inverse  = actuals_inverse       + tide_test
        lower_preds_inverse = lower_preds_inverse + tide_test
        upper_preds_inverse = upper_preds_inverse + tide_test
        predictions_inverse = np.column_stack([*lower_preds_inverse, median_pred_inverse, *upper_preds_inverse])
        
    else:
        n_preds = len(median_pred_inverse)
    
    

    
    mse_unscaled = mean_squared_error(actuals_inverse, median_pred_inverse)
    rmse_unscaled = np.sqrt(mse_unscaled)
    mae_unscaled = mean_absolute_error(actuals_inverse, median_pred_inverse)
    r2_unscaled = r2_score(actuals_inverse, median_pred_inverse)
    gamma, beta_peak, r, kge_score = kge(median_pred_inverse, actuals_inverse)
    rme_peak_dict = rme_peak(median_pred_inverse, actuals_inverse, percentile=peak_threshold)
    general_metrics = {
        "MSE": mse_unscaled,
        "RMSE": rmse_unscaled,
        "MAE": mae_unscaled,
        "RME_peak": rme_peak_dict["RME_peak"],
        "RME_99_peak": rme_peak_dict["RME_99_peak"],
        "KGE": kge_score,
        "R²": r2_unscaled,
    }
    
    quantile_metrics = evaluate_quantiles(actuals_inverse, predictions_inverse, quantile=1 - peak_threshold / 100, pred_column=2)
    log_metrics(general_metrics, quantile_metrics, peak_threshold)
    quantile_results = evaluate_multiple_quantiles(actuals_inverse, predictions_inverse)
    log_detailed_quantile_metrics(quantile_results)
    interval_results = evaluate_quantile_intervals(actuals_inverse, predictions_inverse, quantiles, quantile_pairs)
    print(interval_results)
    
    interval_df = pd.DataFrame(interval_results).T
    interval_df.index.name = 'quantile_pair'
    interval_df.to_csv(os.path.join(run_dir, 'interval_results.csv'))
    
    fig, ax_main, ax_left, ax_right = plot_predicted_actual_density(
        actuals_inverse, median_pred_inverse,
        left_percentile=5, right_percentile=95,
        left_ylim=3.5, right_ylim=3.5, figsize=(10, 10),
        save_plots=True, save_dir=plots_dir
    )
    
    plot_predicted_actual_density_simple(
        actuals_inverse,
        median_pred_inverse,
        figsize=(6, 6),
        save_plots=True,
        save_dir=plots_dir
        )

    
    
    plot_geographical_data(geodata_base, regions_division, regions_list, point_name,
                    ua_va_points_dir, sla_dir, msl_csv_file,
                    save_plots=True, save_dir=plots_dir)
    
    effective_epochs = len(train_losses)
    train_quantile_losses = [[] for _ in range(len(quantiles))] # DEAD
    val_quantile_losses   = [[] for _ in range(len(quantiles))] # DEAD
    plot_loss_curves_wQuantiles(train_losses, val_losses,
                                train_quantile_losses, val_quantile_losses,
                                quantiles, effective_epochs, True, plots_dir)


    # Build timestamps aligned with the predictions/actuals
    n_preds = len(actuals_inverse)
    timestamps = merged_data["time"].iloc[-n_preds:].values
    
    plot_zoomed_predictions_wUncertainty(
        actuals_inverse, predictions_inverse, quantiles, 
        peak_threshold, points_per_plot=10000, 
        save_plots=save_plots, plots_dir=plots_dir,
        timestamps=timestamps,
    )
    
    window_size = 6
    timestamps = merged_data["time"].iloc[-len(actuals_inverse):].values
    actual_peaks, predicted_peaks = plot_window_peak_comparison(
        actuals_inverse, median_pred_inverse, timestamps,
        window_size=window_size, peak_threshold=0, 
        save_plots=save_plots, save_dir=plots_dir
    )
    


    # optional: evaluate against in-situ observations
    if test_obs and observational_data_path is not None:
        from evaluate_observations import evaluate_against_observations
        evaluate_against_observations(
            observational_data_path=observational_data_path,
            merged_data=merged_data,
            actuals_inverse=actuals_inverse,
            median_pred_inverse=median_pred_inverse,
            plots_dir=plots_dir,
            peak_threshold=peak_threshold,
            save_plots=save_plots,
        )

    # save predictions to csv
    save_df = pd.DataFrame({
        "time": timestamps,                     # already aligned earlier
        "actuals_inverse": actuals_inverse,
    })

    # Add each quantile prediction as its own column
    for i, q in enumerate(quantiles):
        save_df[f"q_{q}"] = predictions_inverse[:, i]

    # Save to CSV in the run directory
    output_csv = os.path.join(run_dir, "predictions_output.csv")
    save_df.to_csv(output_csv, index=False)

    print(f"\nSaved predictions CSV to:\n{output_csv}\n")


if __name__ == '__main__':
    main()
