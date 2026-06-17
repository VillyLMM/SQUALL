import numpy as np
from scipy.stats import pearsonr

def kge(sim, obs, percentile=90):
    """
    Computes the Kling-Gupta Efficiency (KGE) score with beta calculated for high-flow events only.

    Parameters:
        sim (array-like): Simulated values.
        obs (array-like): Observed values.
        percentile (float): Percentile threshold for peak flow filtering (default=90).

    Returns:
        float: Modified KGE score with peak-only beta.
    """
    if len(sim) != len(obs):
        raise ValueError("Simulated and observed arrays must have the same length.")

    # Compute correlation coefficient (r) on the full dataset
    r, _ = pearsonr(sim, obs)

    # Compute peak threshold based on the percentile of observed values
    threshold = np.percentile(obs, percentile)

    # Select only peak flows (above the threshold)
    peak_mask = obs >= threshold
    sim_peaks = sim[peak_mask]
    obs_peaks = obs[peak_mask]

    # Ensure we have enough peak events to compute beta
    if len(obs_peaks) == 0 or len(sim_peaks) == 0:
        return np.nan  # Return NaN if no peak events exist

    # Compute peak-only beta (mean ratio for peak values)
    beta_peak = np.mean(sim_peaks) / np.mean(obs_peaks)

    # Compute gamma (variability ratio) on the full dataset
    gamma = np.std(sim) / np.std(obs)

    # Compute modified KGE score
    kge_score = 1 - np.sqrt((r - 1)**2 + (beta_peak - 1)**2 + (gamma - 1)**2)

    return gamma, beta_peak, r, kge_score



def kge_peak_focused(sim, obs, percentile=90):
    """
    Computes a peak-focused Kling-Gupta Efficiency (KGE) score.

    Parameters:
        sim (array-like): Simulated values.
        obs (array-like): Observed values.
        percentile (float): Percentile threshold for peak flow filtering (default=90).

    Returns:
        tuple: (gamma_peak, beta_peak, r_peak, kge_peak)
    """
    if len(sim) != len(obs):
        raise ValueError("Simulated and observed arrays must have the same length.")

    # Compute peak threshold based on the percentile of observed values
    threshold = np.percentile(obs, percentile)

    # Select only peak flows (above the threshold)
    peak_mask = obs >= threshold
    sim_peaks = sim[peak_mask]
    obs_peaks = obs[peak_mask]

    # Ensure we have enough peak events to compute metrics
    if len(obs_peaks) < 2 or len(sim_peaks) < 2:  # Need at least 2 points for correlation
        return np.nan, np.nan, np.nan, np.nan  # Return NaNs if no peak events exist

    # Compute correlation coefficient (r) using only peak values
    r_peak, _ = pearsonr(sim_peaks, obs_peaks)

    # Compute beta (mean ratio) using only peak values
    beta_peak = np.mean(sim_peaks) / np.mean(obs_peaks)

    # Compute gamma (variability ratio) using only peak values
    gamma_peak = np.std(sim_peaks) / np.std(obs_peaks)

    # Compute peak-focused KGE score
    kge_peak = 1 - np.sqrt((r_peak - 1)**2 + (beta_peak - 1)**2 + (gamma_peak - 1)**2)

    return gamma_peak, beta_peak, r_peak, kge_peak
