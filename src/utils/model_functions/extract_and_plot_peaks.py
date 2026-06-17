import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks
import pandas as pd


def extract_true_peaks(data, timestamps, window_size):
    data = np.array(data)
    timestamps = np.array(timestamps)

    # Detect peaks using SciPy's find_peaks
    peak_indices, _ = find_peaks(data)
    true_peaks = data[peak_indices]
    true_peak_times = timestamps[peak_indices]

    # Split into windows and extract maximum peak per window
    max_peaks = []
    peak_dates = []
    num_windows = len(timestamps) // window_size

    for i in range(num_windows):
        start_idx = i * window_size
        # For the last window, set end_time differently to avoid out-of-bound indexing.
        if i == num_windows - 1:
            end_time = timestamps[-1]
            window_mask = (true_peak_times >= timestamps[start_idx]) & (true_peak_times <= end_time)
        else:
            end_idx = start_idx + window_size
            window_mask = (true_peak_times >= timestamps[start_idx]) & (true_peak_times < timestamps[end_idx])
            
        peaks_in_window = true_peaks[window_mask]
        if len(peaks_in_window) > 0:
            max_peak = peaks_in_window.max()
            max_peaks.append(max_peak)
            peak_dates.append(true_peak_times[window_mask][np.argmax(peaks_in_window)])
        else:
            max_peaks.append(None)
            peak_dates.append(None)

    return np.array(max_peaks, dtype=np.float64), np.array(peak_dates)


def plot_window_peak_comparison(actual, predicted, timestamps, window_size, 
                                peak_threshold=None, save_plots=False, save_dir="Plots"):
    """
    Extracts the highest peaks in non-overlapping windows for both actual and predicted time series,
    filters them by a threshold if provided, and then plots them. The points are colored by density.
    Also adds vertical dashed lines at the 5th, 10th, 50th, 90th, and 95th percentiles (of actual peaks).
    
    Parameters:
        actual (array-like): The actual time series values.
        predicted (array-like): The predicted time series values.
        timestamps (array-like): Corresponding timestamps.
        window_size (int): Number of time steps per window.
        peak_threshold (float, optional): If provided, only peaks above this percentile of actual peaks are plotted.
        save_plots (bool): Whether to save the plot.
        save_dir (str): Directory where plots should be saved.
    
    Returns:
        actual_peaks (np.ndarray): Array of actual peak values (one per window) after filtering.
        predicted_peaks (np.ndarray): Array of predicted peak values (one per window) after filtering.
    """
    # Extract peaks from both series
    actual_peaks, _ = extract_true_peaks(actual, timestamps, window_size)
    predicted_peaks, _ = extract_true_peaks(predicted, timestamps, window_size)
    
    # Ensure both arrays have the same length
    num_windows = min(len(actual_peaks), len(predicted_peaks))
    actual_peaks = actual_peaks[:num_windows]
    predicted_peaks = predicted_peaks[:num_windows]

    # Filter out NaN and Inf values
    valid_mask = ~(np.isnan(actual_peaks) | np.isnan(predicted_peaks) | 
                   np.isinf(actual_peaks) | np.isinf(predicted_peaks))
    actual_peaks = actual_peaks[valid_mask]
    predicted_peaks = predicted_peaks[valid_mask]

    if len(actual_peaks) == 0 or len(predicted_peaks) == 0:
        print("Warning: No valid peaks found after filtering NaNs and Infs.")
        return actual_peaks, predicted_peaks

    # Filter based on peak_threshold if provided
    if peak_threshold is not None and peak_threshold > 0:
        threshold_value = np.percentile(actual_peaks, peak_threshold)
        filter_indices = np.where(actual_peaks >= threshold_value)[0]
        actual_peaks = actual_peaks[filter_indices]
        predicted_peaks = predicted_peaks[filter_indices]

    if len(actual_peaks) == 0 or len(predicted_peaks) == 0:
        print("Warning: No peaks remain after applying peak threshold filter.")
        return actual_peaks, predicted_peaks

    # Calculate density of points for coloring
    xy = np.vstack([actual_peaks, predicted_peaks])
    z = gaussian_kde(xy)(xy)

    plt.figure(figsize=(6, 6))
    #scatter = plt.scatter(actual_peaks, predicted_peaks, c=z, s=20, cmap='vivid',
    #                      edgecolors='none', alpha=0.5)
    scatter = plt.scatter(actual_peaks, predicted_peaks, c='black', s=10,
                          edgecolors='none', alpha=0.9)
    
    
    # Plot the ideal y=x line
    min_val = min(np.nanmin(actual_peaks), np.nanmin(predicted_peaks))
    max_val = max(np.nanmax(actual_peaks), np.nanmax(predicted_peaks))
    plt.plot([min_val, max_val], [min_val, max_val], 'r', label='1:1')
    
    # Compute and plot vertical dashed lines at the specified percentiles
    percentiles = [5, 10, 50, 90, 95, 99]
    #for p in percentiles:
        #perc_val = np.percentile(actual_peaks, p)
        #plt.axvline(x=perc_val, linestyle='--', color='black', alpha = 0.7, linewidth=0.5, label=f'{p}th percentile')
    
    plt.xlabel("HBM [m]")
    plt.ylabel("LSTM [m]")
    #plt.title("Comparison of Actual vs. Predicted Peaks per Window")
    plt.legend()
    #plt.colorbar(scatter, label="Density")
    
    if save_plots:
        import os
        os.makedirs(save_dir, exist_ok=True)
        plot_path = os.path.join(save_dir, "window_peak_comparison.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    
    #plt.show()
    
    return actual_peaks, predicted_peaks



def plot_monthly_peak_comparison(actual, predicted, timestamps, window_size, save_plots=False, save_dir="Plots"):
    """
    Creates 12 subplots comparing actual and predicted peaks per month.

    Parameters:
        actual (array-like): The actual time series values.
        predicted (array-like): The predicted time series values.
        timestamps (array-like): Corresponding timestamps for the values.
        window_size (int): The number of time steps in each window.
        save_plots (bool): Whether to save the plot.
        save_dir (str): Directory where plots should be saved.
    """
    actual_peaks, actual_peak_dates = extract_true_peaks(actual, timestamps, window_size)
    predicted_peaks, predicted_peak_dates = extract_true_peaks(predicted, timestamps, window_size)

    # Filter NaN and Inf values
    valid_mask = ~(np.isnan(actual_peaks) | np.isnan(predicted_peaks) | 
                   np.isinf(actual_peaks) | np.isinf(predicted_peaks))
    
    actual_peaks = actual_peaks[valid_mask]
    predicted_peaks = predicted_peaks[valid_mask]
    actual_peak_dates = actual_peak_dates[valid_mask]
    predicted_peak_dates = predicted_peak_dates[valid_mask]

    # Check if there are valid peaks left
    if len(actual_peaks) == 0 or len(predicted_peaks) == 0:
        print("Warning: No valid peaks found after filtering NaNs and Infs.")
        return

    actual_months = pd.to_datetime(actual_peak_dates).month
    predicted_months = pd.to_datetime(predicted_peak_dates).month

    fig, axes = plt.subplots(3, 4, figsize=(15, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for month in range(1, 13):
        ax = axes[month - 1]

        # Filter data for the current month
        mask = actual_months == month
        if mask.sum() == 0:
            ax.set_title(month_labels[month - 1])
            ax.grid(True, linestyle='--', alpha=0.6)
            continue

        actual_peaks_month = actual_peaks[mask]
        predicted_peaks_month = predicted_peaks[mask]

        if len(actual_peaks_month) > 0:
            xy = np.vstack([actual_peaks_month, predicted_peaks_month])
            z = gaussian_kde(xy)(xy)
            ax.scatter(actual_peaks_month, predicted_peaks_month, c=z, s=20, cmap='viridis', edgecolors='none', alpha=0.5)
            min_val = min(np.nanmin(actual_peaks_month), np.nanmin(predicted_peaks_month))
            max_val = max(np.nanmax(actual_peaks_month), np.nanmax(predicted_peaks_month))
            ax.plot([min_val, max_val], [min_val, max_val], 'r--')

        ax.set_title(month_labels[month - 1])
        ax.grid(True, linestyle='--', alpha=0.6)

    fig.text(0.5, 0.04, 'Actual Peak Value', ha='center', fontsize=12)
    fig.text(0.04, 0.5, 'Predicted Peak Value', va='center', rotation='vertical', fontsize=12)
    plt.tight_layout()

    # Save plot if required
    if save_plots:
        os.makedirs(save_dir, exist_ok=True)
        plot_path = os.path.join(save_dir, "monthly_peak_comparison.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")

    plt.show()

















import matplotlib.dates as mdates
import random

def plot_time_series_with_peaks(actual, predicted, timestamps, window_size, save_plots=False, save_dir="Plots"):
    """
    Plots actual vs. predicted time series and overlays detected peaks.
    Each pair of actual and predicted peaks is assigned a unique random color for visual inspection.

    Parameters:
        actual (array-like): The actual time series values.
        predicted (array-like): The predicted time series values.
        timestamps (array-like): Corresponding timestamps for the values.
        window_size (int): The number of time steps in each window.
        save_plots (bool): Whether to save the plot.
        save_dir (str): Directory where plots should be saved.
    """
    # Extract peaks
    actual_peaks, actual_peak_dates = extract_true_peaks(actual, timestamps, window_size)
    predicted_peaks, predicted_peak_dates = extract_true_peaks(predicted, timestamps, window_size)

    # Filter NaN and Inf values
    valid_mask = ~(np.isnan(actual_peaks) | np.isnan(predicted_peaks) |
                   np.isinf(actual_peaks) | np.isinf(predicted_peaks))
    
    actual_peaks = actual_peaks[valid_mask]
    predicted_peaks = predicted_peaks[valid_mask]
    actual_peak_dates = actual_peak_dates[valid_mask]
    predicted_peak_dates = predicted_peak_dates[valid_mask]

    # Ensure equal number of peaks before assigning colors
    min_peaks = min(len(actual_peaks), len(predicted_peaks))
    actual_peaks = actual_peaks[:min_peaks]
    predicted_peaks = predicted_peaks[:min_peaks]
    actual_peak_dates = actual_peak_dates[:min_peaks]
    predicted_peak_dates = predicted_peak_dates[:min_peaks]

    # Generate random colors for each pair
    colors = [f"#{random.randint(0, 0xFFFFFF):06x}" for _ in range(len(actual_peaks))]

    # Create figure
    fig, ax = plt.subplots(figsize=(18, 6))

    # Plot actual and predicted time series
    ax.plot(timestamps, actual, label="Actual", color="black", alpha=0.7)
    ax.plot(timestamps, predicted, label="Predicted", color="red", alpha=0.7)

    # Overlay actual and predicted peaks with assigned colors
    for i in range(len(actual_peaks)):
        ax.scatter(actual_peak_dates[i], actual_peaks[i], color=colors[i], marker="o", s=80, label=f"Actual Peak {i+1}" if i == 0 else None)
        ax.scatter(predicted_peak_dates[i], predicted_peaks[i], color=colors[i], marker="s", s=80, label=f"Predicted Peak {i+1}" if i == 0 else None)

    # Formatting
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.set_title("Time Series with Identified Peaks")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)

    # Improve time axis formatting
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)

    # Limit x-axis to show only the first 1000 data points
    ax.set_xlim(timestamps[0], timestamps[min(2000, len(timestamps)-1)])
    
    ax.set_ylim(-0.50, 0.50)

    # Save plot if required
    if save_plots:
        os.makedirs(save_dir, exist_ok=True)
        plot_path = os.path.join(save_dir, "time_series_with_peaks.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")

    plt.show()



