import numpy as np
import pandas as pd 

def evaluate_quantile_intervals(actuals, predictions, quantiles, quantile_pairs):
    """
    Evaluate MIL and ICP for each quantile pair over all data and over the top 10% peak values.
    
    Parameters:
        actuals (array-like): The observed values.
        predictions (array-like): 2D array of predictions where each column corresponds to a quantile.
        quantiles (list): List of quantile levels (e.g., [0.1, 0.2, 0.5, 0.8, 0.9]).
        quantile_pairs (list of tuples): List of (lower_quantile, upper_quantile) pairs to evaluate.
        
    Returns:
        pd.DataFrame: DataFrame containing MIL and ICP for each quantile pair, both overall and for peaks.
                    Keys for peaks have the suffix '_peak'.
    """
    results = {}
    actuals = np.array(actuals).flatten()  # ensure shape is (n,)
    predictions = np.array(predictions)
    
    # Evaluate for all data
    for q_low, q_high in quantile_pairs:
        try:
            low_idx = quantiles.index(q_low)
            high_idx = quantiles.index(q_high)
        except ValueError:
            print(f"Quantile pair ({q_low}, {q_high}) not found in quantiles list.")
            continue

        lower_pred = predictions[:, low_idx]
        upper_pred = predictions[:, high_idx]
        mil = np.mean(upper_pred - lower_pred)
        icp = np.mean((actuals >= lower_pred) & (actuals <= upper_pred))
        results[f"{q_low}-{q_high}"] = {"MIL": mil, "ICP": icp}
    
    # Define peak values as the top 10% of actuals (i.e., values above the 90th percentile)
    threshold = np.percentile(actuals, 90)
    peak_mask = actuals >= threshold

    # Evaluate for peak values only
    for q_low, q_high in quantile_pairs:
        try:
            low_idx = quantiles.index(q_low)
            high_idx = quantiles.index(q_high)
        except ValueError:
            continue

        lower_pred_peak = predictions[peak_mask, low_idx]
        upper_pred_peak = predictions[peak_mask, high_idx]
        # Check if there are any peak points
        if lower_pred_peak.size > 0:
            mil_peak = np.mean(upper_pred_peak - lower_pred_peak)
            icp_peak = np.mean((actuals[peak_mask] >= lower_pred_peak) & (actuals[peak_mask] <= upper_pred_peak))
        else:
            mil_peak = np.nan
            icp_peak = np.nan

        results[f"{q_low}-{q_high}_peak"] = {"MIL": mil_peak, "ICP": icp_peak}

    return pd.DataFrame(results).T
