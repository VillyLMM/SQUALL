# import numpy as np

# def rme_peak(sim, obs, percentile=90):
#     """
#     Computes the Relative Mean Error (RME) for the top 10% peak events.

#     Parameters:
#         sim (array-like): Simulated values.
#         obs (array-like): Observed values.
#         percentile (float): Percentile threshold for peak flow filtering (default=90).

#     Returns:
#         float: Relative Mean Error (%) for peak flows.
#     """
#     # Compute the peak threshold
#     threshold = np.percentile(obs, percentile)

#     # Identify peak events (observed values above threshold)
#     peak_mask = obs >= threshold
#     sim_peaks = sim[peak_mask]
#     obs_peaks = obs[peak_mask]

#     # Ensure there are peak events to calculate error
#     if len(obs_peaks) == 0:
#         return np.nan  # Return NaN if no peak events exist

#     # Compute Relative Mean Error (RME) as a percentage
#     rme_peak = (np.sum(np.abs(sim_peaks - obs_peaks)) / np.sum(obs_peaks)) * 100

#     return rme_peak 






import numpy as np

def rme_peak(sim, obs, percentile=90):
    """
    Computes the Relative Mean Error (RME) for two peak thresholds:
      1) RME_peak      – peaks above the given percentile (default 90)
      2) RME_99_peak   – peaks above the 99th percentile (top 1%)

    Parameters
    ----------
    sim : array-like
        Simulated values.
    obs : array-like
        Observed values.
    percentile : float, optional
        Percentile threshold for RME_peak (default=90).

    Returns
    -------
    dict
        {
            'RME_peak': RME at the given percentile,
            'RME_99_peak': RME at the 99th percentile
        }
    """
    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)
    mask = np.isfinite(sim) & np.isfinite(obs)
    sim, obs = sim[mask], obs[mask]

    def _rme_for_percentile(p):
        threshold = np.percentile(obs, p)
        peak_mask = obs >= threshold
        if not np.any(peak_mask):
            return np.nan
        sim_peaks = sim[peak_mask]
        obs_peaks = obs[peak_mask]
        denom = np.sum(obs_peaks)
        if denom == 0:
            return np.nan
        return (np.sum(np.abs(sim_peaks - obs_peaks)) / denom) * 100.0

    return {
        "RME_peak": _rme_for_percentile(percentile),
        "RME_99_peak": _rme_for_percentile(99)
    }





