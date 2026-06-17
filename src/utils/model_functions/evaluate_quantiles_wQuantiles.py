from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def evaluate_quantiles(actuals, predictions, quantile, pred_column=1):
    """
    Evaluate the model's performance on specific quantiles of the data, including bias and error variance.
    
    Parameters:
        actuals (array-like): Array of actual values.
        predictions (array-like): Array of predicted values. If predictions is a 2D array
                                  with shape (n_samples, 3), the column specified by pred_column
                                  will be used (default is 1, corresponding to the median prediction).
        quantile (float): Quantile to evaluate (e.g., 0.1 for the 10th percentile).
        pred_column (int): Column index to use from predictions if multi-dimensional.
    
    Returns:
        dict: Dictionary containing metrics for low values, high values, and median values,
              including MAE, RMSE, Bias, and Variance (of the error).
    """
    # If predictions is multi-dimensional, extract the specified column (e.g., median predictions)
    if predictions.ndim > 1:
        pred_vals = predictions[:, pred_column]
    else:
        pred_vals = predictions

    # Compute the quantile thresholds for actual values
    lower_threshold = np.quantile(actuals, quantile)
    upper_threshold = np.quantile(actuals, 1 - quantile)
    
    # Identify indices for each category
    low_indices = actuals <= lower_threshold
    high_indices = actuals >= upper_threshold
    median_indices = (actuals > lower_threshold) & (actuals < upper_threshold)
    
    # Compute metrics for low values
    low_errors = pred_vals[low_indices] - actuals[low_indices]
    low_mae = mean_absolute_error(actuals[low_indices], pred_vals[low_indices])
    low_rmse = np.sqrt(mean_squared_error(actuals[low_indices], pred_vals[low_indices]))
    low_bias = np.mean(low_errors)
    low_variance = np.var(low_errors)
    
    # Compute metrics for high values
    high_errors = pred_vals[high_indices] - actuals[high_indices]
    high_mae = mean_absolute_error(actuals[high_indices], pred_vals[high_indices])
    high_rmse = np.sqrt(mean_squared_error(actuals[high_indices], pred_vals[high_indices]))
    high_bias = np.mean(high_errors)
    high_variance = np.var(high_errors)
    
    # Compute metrics for median values
    median_errors = pred_vals[median_indices] - actuals[median_indices]
    median_mae = mean_absolute_error(actuals[median_indices], pred_vals[median_indices])
    median_rmse = np.sqrt(mean_squared_error(actuals[median_indices], pred_vals[median_indices]))
    median_bias = np.mean(median_errors)
    median_variance = np.var(median_errors)
    
    return {
        "low_values": {
            "MAE": low_mae,
            "RMSE": low_rmse,
            "Bias": low_bias,
            "Variance": low_variance
        },
        "high_values": {
            "MAE": high_mae,
            "RMSE": high_rmse,
            "Bias": high_bias,
            "Variance": high_variance
        },
        "median_values": {
            "MAE": median_mae,
            "RMSE": median_rmse,
            "Bias": median_bias,
            "Variance": median_variance
        }
    }

def evaluate_multiple_quantiles(actuals, predictions, pred_column=1):
    # function body...

    """
    Evaluate the model performance for fixed quantiles: 1%, 5%, 10%, and 20%.
    
    Parameters:
        actuals (array-like): Actual values.
        predictions (array-like): Predicted values.
    
    Returns:
        dict: A dictionary where the keys are the quantile values (0.01, 0.05, 0.10, 0.20)
              and the values are the evaluation metrics dictionaries returned by evaluate_quantiles.
    """
    # Define the fixed quantiles to evaluate
    quantiles = [0.01, 0.05, 0.10, 0.20]
    results = {}
    
    for q in quantiles:

        results[q] = evaluate_quantiles(actuals, predictions, q)
    
    return results

