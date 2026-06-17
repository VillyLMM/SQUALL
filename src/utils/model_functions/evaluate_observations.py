import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from rme_peak import rme_peak
from extract_and_plot_peaks import plot_window_peak_comparison


def evaluate_against_observations(
    observational_data_path,
    merged_data,
    actuals_inverse,
    median_pred_inverse,
    plots_dir,
    peak_threshold,
    save_plots=True,
):
    """
    Compare LSTM predictions and HBM model output against observational data.

    Parameters
    ----------
    observational_data_path : str
        Path to the obs file (tab-separated, timestamp + value).
    merged_data : pd.DataFrame
        Full merged dataframe used for modelling (must have a 'time' column).
    actuals_inverse : np.ndarray
        Target series in physical units (HBM / model target).
    median_pred_inverse : np.ndarray
        LSTM median prediction in physical units.
    plots_dir : str
        Directory where plots for obs comparison should be saved.
    peak_threshold : float
        Percentile for peak-based metrics (e.g. 95).
    save_plots : bool
        Whether to save plots.
    """

    try:
        # 1) Load observational data
        obs_df = pd.read_csv(
            observational_data_path,
            sep="\t",
            header=None,
            names=["timestamp", "obs_value"],
            dtype={"timestamp": str},
        )

        # Remove gap values (999) and scale centimetres -> metres
        obs_df = obs_df[obs_df["obs_value"] != 999]
        obs_df["obs_value"] = obs_df["obs_value"] / 100.0

        # Convert timestamp to datetime (YYMMDDHHMM)
        obs_df["time"] = pd.to_datetime(obs_df["timestamp"], format="%Y%m%d%H%M")

        # Keep only hourly records (minute == 0) and drop duplicates
        obs_df_overlap = obs_df[obs_df["time"].dt.minute == 0].copy()
        obs_df_overlap = obs_df_overlap.drop_duplicates(subset=["time"])

        # Detrend / remove mean from observations
        obs_df_overlap["obs_value"] = (
            obs_df_overlap["obs_value"] - obs_df_overlap["obs_value"].mean()
        )

        # 2) Build prediction dataframe using model timestamps
        test_times = pd.to_datetime(
            merged_data["time"].iloc[-len(actuals_inverse):]
        )
        pred_df = pd.DataFrame(
            {
                "time": test_times,
                "model_prediction": median_pred_inverse,
                "actual": actuals_inverse,
            }
        )

        # Merge observations with model predictions (inner join on time)
        merged_obs = pd.merge(
            pred_df,
            obs_df_overlap[["time", "obs_value"]],
            on="time",
            how="inner",
        )

        # 3) Metrics: Obs vs LSTM
        mse_obs = mean_squared_error(
            merged_obs["obs_value"], merged_obs["model_prediction"]
        )
        rmse_obs = np.sqrt(mse_obs)
        mae_obs = mean_absolute_error(
            merged_obs["obs_value"], merged_obs["model_prediction"]
        )
        r2_obs = r2_score(
            merged_obs["obs_value"], merged_obs["model_prediction"]
        )

        rme_peak_obs_dict = rme_peak(
            merged_obs["model_prediction"].values,
            merged_obs["obs_value"].values,
            percentile=peak_threshold,
        )
        rme_peak_obs = rme_peak_obs_dict["RME_peak"]
        rme_99_peak_obs = rme_peak_obs_dict["RME_99_peak"]

        logging.info(
            f"Obs vs LSTM → RMSE: {rmse_obs:.6f}, MAE: {mae_obs:.6f}, "
            f"R²: {r2_obs:.6f}, RME_peak: {rme_peak_obs:.6f}, "
            f"RME_99_peak: {rme_99_peak_obs:.6f}"
        )
        print(
            f"[Obs vs LSTM]   RMSE: {rmse_obs:.4f}, MAE: {mae_obs:.4f}, "
            f"R²: {r2_obs:.4f}, RME_peak: {rme_peak_obs:.4f}, "
            f"RME_99_peak: {rme_99_peak_obs:.4f}"
        )

        # 4) Metrics: Obs vs HBM (actuals)
        mse_tgt = mean_squared_error(
            merged_obs["obs_value"], merged_obs["actual"]
        )
        rmse_tgt = np.sqrt(mse_tgt)
        mae_tgt = mean_absolute_error(
            merged_obs["obs_value"], merged_obs["actual"]
        )
        r2_tgt = r2_score(
            merged_obs["obs_value"], merged_obs["actual"]
        )

        rme_peak_tgt_dict = rme_peak(
            merged_obs["actual"].values,
            merged_obs["obs_value"].values,
            percentile=peak_threshold,
        )
        rme_peak_tgt = rme_peak_tgt_dict["RME_peak"]
        rme_99_peak_tgt = rme_peak_tgt_dict["RME_99_peak"]

        logging.info(
            f"Obs vs HBM → RMSE: {rmse_tgt:.6f}, MAE: {mae_tgt:.6f}, "
            f"R²: {r2_tgt:.6f}, RME_peak: {rme_peak_tgt:.6f}, "
            f"RME_99_peak: {rme_99_peak_tgt:.6f}"
        )
        print(
            f"[Obs vs HBM] RMSE: {rmse_tgt:.4f}, MAE: {mae_tgt:.4f}, "
            f"R²: {r2_tgt:.4f}, RME_peak: {rme_peak_tgt:.4f}, "
            f"RME_99_peak: {rme_99_peak_tgt:.4f}"
        )

        # 5) Plotting
        obs_save_dir = os.path.join(plots_dir, "obs")
        os.makedirs(obs_save_dir, exist_ok=True)

        if save_plots:
            chunk_size = 1000
            n = len(merged_obs)

            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                chunk = merged_obs.iloc[start:end]

                fig, ax = plt.subplots(figsize=(12, 4))
                ax.plot(
                    chunk["time"],
                    chunk["obs_value"],
                    label="Observed",
                    linewidth=1,
                )
                ax.plot(
                    chunk["time"],
                    chunk["actual"],
                    label="HBM",
                    linewidth=1,
                    linestyle="--",
                )
                ax.plot(
                    chunk["time"],
                    chunk["model_prediction"],
                    label="LSTM",
                    linewidth=1,
                )
                ax.set_xlabel("Time")
                ax.set_ylabel("Water level (m)")
                ax.set_title(f"Obs vs Actual vs Pred (pts {start}–{end})")
                ax.legend()
                ax.grid(True)

                fn = os.path.join(
                    obs_save_dir,
                    f"obs_act_pred_{start:05d}_{end:05d}.png",
                )
                fig.savefig(fn, dpi=200)
                plt.close(fig)

            # Second plot: windowed peak comparison (Obs vs LSTM)
            window_size = 6
            timestamps = merged_obs["time"].values
            print("Plotting windowed peak comparison for observations...")
            plot_window_peak_comparison(
                merged_obs["obs_value"].values,
                merged_obs["model_prediction"].values,
                timestamps,
                window_size=window_size,
                peak_threshold=0,
                save_plots=True,
                save_dir=obs_save_dir,
            )

    except Exception as e:
        logging.error(f"Error during observational data evaluation: {e}")
