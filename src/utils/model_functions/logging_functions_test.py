import logging
from datetime import datetime
import os

# def setup_logging(directory, timestamp_suffix):
#     """
#     Set up logging to write to both console and a file, using a predefined timestamp suffix.
#     """
#     log_filename = os.path.join(directory, f"model_run_log_{timestamp_suffix}.log")

#     # Create a custom logger
#     logger = logging.getLogger()
#     logger.setLevel(logging.INFO)

#     # Clear existing handlers (important when rerunning the script)
#     if logger.hasHandlers():
#         logger.handlers.clear()

#     # Create file handler
#     file_handler = logging.FileHandler(log_filename)
#     file_handler.setLevel(logging.INFO)

#     # Create console handler
#     console_handler = logging.StreamHandler()
#     console_handler.setLevel(logging.INFO)

#     # Define formatter (without "INFO -")
#     formatter = logging.Formatter('%(message)s')  # Only log the message
#     file_handler.setFormatter(formatter)
#     console_handler.setFormatter(formatter)

#     # Add handlers to the logger
#     logger.addHandler(file_handler)
#     logger.addHandler(console_handler)

#     return log_filename


def setup_logging(directory, timestamp_suffix):
    """
    Set up logging to write to both console and a file, using a predefined timestamp suffix.
    Same output as the original, but safely closes/removes old handlers to avoid buildup.
    """
    log_filename = os.path.join(directory, f"model_run_log_{timestamp_suffix}.log")

    # Root logger (you use logging.info(...) directly, so root is correct)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Close & remove existing handlers (important on reruns / multiple sweeps)
    for h in list(logger.handlers):
        try:
            h.flush()
        except Exception:
            pass
        try:
            h.close()
        except Exception:
            pass
        logger.removeHandler(h)

    # Create file handler (same behavior, just explicit encoding)
    file_handler = logging.FileHandler(log_filename, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)

    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Formatter EXACTLY like your original
    formatter = logging.Formatter('%(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add handlers back
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Don’t change propagation or other globals—preserve original behavior
    return log_filename


def log_user_inputs(directory, use_scaling, sequence_length, hidden_size, num_layers, num_epochs, 
                    batch_size, included_years, X_seq_train, X_seq_val, X_seq_test, input_features, 
                    scaling_factor, peak_threshold, learning_rate):
    """
    Log user inputs and model configuration details, including final epoch loss.
    """
    logging.info(f"User Inputs:")
    logging.info(f"Directory: {directory}")
    logging.info(f"Use Scaling: {use_scaling}")
    logging.info(f"Sequence Length: {sequence_length}")
    logging.info(f"Hidden Size: {hidden_size}")
    logging.info(f"Number of Layers: {num_layers}")
    logging.info(f"Number of Epochs: {num_epochs}")
    logging.info(f"Batch Size: {batch_size}")
    logging.info(f"Included Years: {included_years}")
    logging.info(f"Training Samples: {len(X_seq_train)}")
    logging.info(f"Validation Samples: {len(X_seq_val)}")
    logging.info(f"Test Samples: {len(X_seq_test)}")
    logging.info(f"Input Features: {input_features}")
    logging.info(f"Peak Threshold: {peak_threshold}%")
    logging.info(f"Scaling Factor in Loss Func.: {scaling_factor}")
    logging.info(f"Optimizer: Adam")
    logging.info(f"Learning Rate: {learning_rate}")


def log_metrics(general_metrics, quantile_metrics, peak_threshold):
    """
    Log model evaluation metrics and quantile-specific metrics with clean spacing.

    Parameters:
        general_metrics (dict): General evaluation metrics (MSE, RMSE, MAE, RME_peak, KGE, R²).
        quantile_metrics (dict): Quantile-specific metrics (10% lows, median, 10% peaks).
        peak_threshold (int): Percentile threshold for peak events.
    """
    # Log general metrics
    logging.info("\nModel Evaluation Metrics:")
    logging.info(f"MSE: {general_metrics['MSE']:.4f}")
    logging.info(f"RMSE: {general_metrics['RMSE']:.4f}")
    logging.info(f"MAE: {general_metrics['MAE']:.4f}")
    logging.info(f"RME_peak: {general_metrics['RME_peak']:.4f}")  # ✅ Fixed key reference
    logging.info(f"KGE: {general_metrics['KGE']:.4f}")  # ✅ Fixed incorrect reference
    logging.info(f"R²: {general_metrics['R²']:.4f}")

    # Add exactly one blank line before quantile metrics
    logging.info("")
    logging.info("Evaluation Metrics by Quantiles:")
    logging.info(f"{peak_threshold}% Lows - MAE: {quantile_metrics['low_values']['MAE']:.4f}, "
                 f"RMSE: {quantile_metrics['low_values']['RMSE']:.4f}, "
                 f"Bias: {quantile_metrics['low_values']['Bias']:.4f}")
    logging.info(f"Median - MAE: {quantile_metrics['median_values']['MAE']:.4f}, "
                 f"RMSE: {quantile_metrics['median_values']['RMSE']:.4f}, "
                 f"Bias: {quantile_metrics['median_values']['Bias']:.4f}")
    logging.info(f"{peak_threshold}% Peaks - MAE: {quantile_metrics['high_values']['MAE']:.4f}, "
                 f"RMSE: {quantile_metrics['high_values']['RMSE']:.4f}, "
                 f"Bias: {quantile_metrics['high_values']['Bias']:.4f}")



def log_CNN_metrics(cnn_metrics):
    """Logs CNN classification model evaluation metrics."""
    logging.info("CNN Model Evaluation:")
    for metric, value in cnn_metrics.items():
        logging.info(f"  - {metric}: {value:.4f}")
        
        
        
def log_detailed_quantile_metrics(quantile_results):
    """
    Log detailed evaluation metrics for multiple quantiles.

    The expected structure of quantile_results is:
    {
        0.01: {
            'low_values': {'MAE': ..., 'RMSE': ..., 'Bias': ..., 'Variance': ...},
            'median_values': {'MAE': ..., 'RMSE': ..., 'Bias': ..., 'Variance': ...},
            'high_values': {'MAE': ..., 'RMSE': ..., 'Bias': ..., 'Variance': ...}
        },
        0.05: { ... },
        0.10: { ... },
        0.20: { ... },
        ...
    }
    """
    for q, groups in quantile_results.items():
        lower_pct = int(q * 100)
        upper_pct = int((1 - q) * 100)
        logging.info(f"\nResults for quantile {q:.2f} (i.e., {lower_pct}th & {upper_pct}th percentiles):")
        for group in ['low_values', 'median_values', 'high_values']:
            logging.info(f"  {group}:")
            for metric, value in groups[group].items():
                logging.info(f"    {metric}: {value:.4f}")
