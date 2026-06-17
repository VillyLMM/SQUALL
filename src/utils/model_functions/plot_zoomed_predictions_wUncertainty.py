# import os
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd  # Needed for datetime formatting

# def plot_zoomed_predictions_wUncertainty(actuals_inverse, predictions_inverse, quantiles, 
#                                           peak_threshold, points_per_plot, 
#                                           save_plots, plots_dir, color="red", timestamps=None):
#     """
#     Plot zoomed-in sections of actual vs. predicted values including multiple uncertainty bands,
#     with a smaller error subplot below (error = predicted median - actual).

#     Assumes that the quantile list is symmetric around 0.5 (the median). For each symmetric pair
#     (e.g. 0.05 with 0.95, 0.1 with 0.9, etc.), an uncertainty band is drawn using a different shade.

#     Parameters:
#         actuals_inverse (array-like): Actual values after inverse scaling.
#         predictions_inverse (array-like): Predicted values after inverse scaling, shape (n, len(quantiles)).
#         quantiles (list): List of quantile levels in increasing order. Must include 0.5.
#         peak_threshold (float): Percentile threshold for a horizontal line (e.g., 90).
#         points_per_plot (int): Number of points to display on each plot.
#         save_plots (bool): Whether to save the plots.
#         plots_dir (str): Directory in which to save the plots.
#         color (str): Color for the median prediction curve. Defaults to "red".
#         timestamps (array-like or None): Optional datetime objects corresponding to the data points.
#                                           If provided, the bottom x-axis will show formatted dates; 
#                                           otherwise indices are used.
#     """
#     if 0.5 not in quantiles:
#         raise ValueError("The quantiles list must include 0.5 for the median.")
    
#     # Determine the median index.
#     median_index = quantiles.index(0.5)
#     median_predictions_inverse = predictions_inverse[:, median_index]
    
#     # Define lower and upper indices.
#     lower_indices = [i for i, q in enumerate(quantiles) if q < 0.5]
#     upper_indices = [i for i, q in enumerate(quantiles) if q > 0.5]
    
#     # Number of symmetric pairs (assumes symmetry: the number of lower and upper indices are equal).
#     num_pairs = min(len(lower_indices), len(upper_indices))
    
#     # Create a list of colors using a colormap (e.g., "Blues"). Adjust the range for desired intensity.
#     cmap = plt.get_cmap("Blues")
#     colors = [cmap(0.3 + 0.5 * (i / max(1, num_pairs))) for i in range(num_pairs)]
    
#     num_plots = int(np.ceil(len(actuals_inverse) / points_per_plot))
#     threshold_value = np.percentile(actuals_inverse, peak_threshold)
    
#     for i in range(num_plots):
#         start_idx = i * points_per_plot
#         end_idx = min((i + 1) * points_per_plot, len(actuals_inverse))
        
#         # Use timestamps if provided, otherwise fall back to indices
#         if timestamps is not None:
#             x = timestamps[start_idx:end_idx]
#         else:
#             x = np.arange(start_idx, end_idx)

#         # Create a 2-row layout: main plot taller than error plot
#         fig, (ax_main, ax_err) = plt.subplots(
#             2, 1, figsize=(15, 5.5), sharex=True,
#             gridspec_kw={"height_ratios": [3, 1]}
#         )

#         # ---- Main panel ----
#         ax_main.plot(x, actuals_inverse[start_idx:end_idx], color='black', label="SLA HBM", alpha=0.99)
#         ax_main.plot(x, median_predictions_inverse[start_idx:end_idx], color=color, label="Predicted Median SLA", alpha=0.8)
        
#         # Uncertainty bands
#         for j in range(num_pairs):
#             lower_band = predictions_inverse[start_idx:end_idx, lower_indices[j]]
#             upper_band = predictions_inverse[start_idx:end_idx, upper_indices[-(j+1)]]
#             ax_main.fill_between(x, lower_band, upper_band, color=colors[j], alpha=0.9, label=None if j else "Uncertainty bands")

#         ax_main.axhline(y=threshold_value, color='black', linestyle=':', linewidth=1, 
#                         label=f"Top {peak_threshold}% Threshold ({threshold_value:.2f})")
#         ax_main.set_ylabel("SLA")
#         ax_main.set_title(f"LSTM Model Predictions vs HBM SLA (Points {start_idx} to {end_idx})")
#         ax_main.legend()
#         ax_main.grid(True)

#         # ---- Error panel (q50 - actual) ----
#         err = median_predictions_inverse[start_idx:end_idx] - actuals_inverse[start_idx:end_idx]
#         ax_err.axhline(0.0, color='k', linestyle=':', linewidth=1)
#         ax_err.plot(x, err, color='tab:red', label="Prediction − HBM", linewidth=1.2)
#         ax_err.set_ylabel("Error (m)")
#         ax_err.grid(True, alpha=0.6)
#         ax_err.legend(loc="upper right")

#         # ---- X-axis formatting ----
#         if timestamps is not None:
#             ax_err.set_xlabel("Date")
#             # Format each timestamp as "M-YY" (e.g., "J-61" for January 1961).
#             formatted_labels = [f"{pd.to_datetime(t).strftime('%b')[0]}-{pd.to_datetime(t).strftime('%y')}" for t in x]
#             tick_spacing = max(1, len(x) // 10)
#             ax_err.set_xticks(x[::tick_spacing])
#             ax_err.set_xticklabels(formatted_labels[::tick_spacing], rotation=45)
#         else:
#             ax_err.set_xlabel("Time")

#         fig.tight_layout()

#         if save_plots:
#             os.makedirs(plots_dir, exist_ok=True)
#             plot_path = os.path.join(plots_dir, f"predictions_vs_actual_{i+1}_w_error.png")
#             plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        
#         plt.show()












import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_zoomed_predictions_wUncertainty(
        actuals_inverse, predictions_inverse, quantiles, 
        peak_threshold, points_per_plot, 
        save_plots, plots_dir, color="red", timestamps=None):
    
    plt.rcParams.update({
        "font.size": 16,          # default text size
        "axes.titlesize": 16,     # title
        "axes.labelsize": 16,     # x/y labels
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16
    })


    if 0.5 not in quantiles:
        raise ValueError("The quantiles list must include 0.5 for the median.")

    median_index = quantiles.index(0.5)
    median_predictions_inverse = predictions_inverse[:, median_index]

    lower_indices = [i for i, q in enumerate(quantiles) if q < 0.5]
    upper_indices = [i for i, q in enumerate(quantiles) if q > 0.5]
    num_pairs = min(len(lower_indices), len(upper_indices))

    cmap = plt.get_cmap("Blues")
    colors = [cmap(0.4 + 0.4 * (i / max(1, num_pairs))) for i in range(num_pairs)]

    num_plots = int(np.ceil(len(actuals_inverse) / points_per_plot))
    threshold_value = np.percentile(actuals_inverse, peak_threshold)

    for i in range(num_plots):
        start_idx = i * points_per_plot
        end_idx = min((i + 1) * points_per_plot, len(actuals_inverse))

        if timestamps is not None:
            x = pd.to_datetime(timestamps[start_idx:end_idx])
        else:
            x = np.arange(start_idx, end_idx)

        # ---- SINGLE PANEL FIGURE ----
        fig, ax_main = plt.subplots(figsize=(15, 5))

        # Actual
        ax_main.plot(x, actuals_inverse[start_idx:end_idx], 
                     color='black', linestyle="--" ,label="HBM", alpha=0.99)

        # Predicted median
        ax_main.plot(x, median_predictions_inverse[start_idx:end_idx],
                     color=color, label="LSTM Median", alpha=0.9)

        # Uncertainty bands
        for j in range(num_pairs):
            lower_band = predictions_inverse[start_idx:end_idx, lower_indices[j]]
            upper_band = predictions_inverse[start_idx:end_idx, upper_indices[-(j+1)]]
            ax_main.fill_between(x, lower_band, upper_band,
                                 color=colors[j], alpha=1.0, 
                                 label=None if j else "Predictive 10–90% Interval")

        # Threshold
        #ax_main.axhline(y=threshold_value, color='black', linestyle=':', linewidth=1,
        #                label=f"Top {peak_threshold}% Threshold ({threshold_value:.2f})")
        
        ax_main.axhline(y=threshold_value, color='black', linestyle=':', linewidth=1,
                        label=f"Top {peak_threshold}% Threshold")

        ax_main.set_ylabel("SLA [m]")
        #ax_main.set_title(f"LSTM Model Predictions vs HBM SLA (Points {start_idx}–{end_idx})")
        ax_main.grid(True)
        #ax_main.legend(loc="best")
        
        # Legend below the plot (horizontal, single line)
        ax_main.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.35),   # move below x-axis
            ncol=4,                        # put all items on ONE line
            frameon=False,                 # cleaner look
        )
        
        
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.30)


        # ---- X-axis date formatting ----
        if timestamps is not None:
            # Format as MM-YY
            formatted = x.strftime("%d-%m-%y")
            tick_spacing = max(1, len(x) // 10)

            ax_main.set_xticks(x[::tick_spacing])
            ax_main.set_xticklabels(formatted[::tick_spacing], rotation=45)
        else:
            ax_main.set_xlabel("Index")

        fig.tight_layout()

        if save_plots:
            os.makedirs(plots_dir, exist_ok=True)
            fname = os.path.join(plots_dir, f"predictions_vs_actual_{i+1}.png")
            plt.savefig(fname, dpi=300, bbox_inches="tight")

        #plt.show()






























###### SAVE SVG ######

# import os
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import matplotlib as mpl
# from matplotlib.lines import Line2D
# from matplotlib.patches import Patch

# def plot_zoomed_predictions_wUncertainty(
#     actuals_inverse,
#     predictions_inverse,
#     quantiles, 
#     peak_threshold,
#     points_per_plot, 
#     save_plots,
#     plots_dir,
#     color="#a65835ff",           # median curve
#     timestamps=None,
#     save_svg=True,
#     save_png=False,
#     legend_style="opaque",       # "opaque" or "transparent"
# ):
#     mpl.rcParams['svg.fonttype'] = 'none'

#     if 0.5 not in quantiles:
#         raise ValueError("The quantiles list must include 0.5 for the median.")

#     median_index = quantiles.index(0.5)
#     median_predictions_inverse = predictions_inverse[:, median_index]
#     lower_indices = [i for i, q in enumerate(quantiles) if q < 0.5]
#     upper_indices = [i for i, q in enumerate(quantiles) if q > 0.5]
#     num_pairs = min(len(lower_indices), len(upper_indices))

#     band_color = "#5d4b26b3"   # uncertainty fill

#     num_plots = int(np.ceil(len(actuals_inverse) / points_per_plot))
#     threshold_value = np.percentile(actuals_inverse, peak_threshold)

#     for i in range(num_plots):
#         start_idx = i * points_per_plot
#         end_idx   = min((i + 1) * points_per_plot, len(actuals_inverse))
#         x = timestamps[start_idx:end_idx] if timestamps is not None else np.arange(start_idx, end_idx)

#         fig, (ax_main, ax_err) = plt.subplots(
#             2, 1, figsize=(15, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
#         )
#         fig.patch.set_alpha(0)
#         ax_main.patch.set_alpha(0)
#         ax_err.patch.set_alpha(0)

#         # ---- Main panel ----
#         l_hbm, = ax_main.plot(x, actuals_inverse[start_idx:end_idx],
#                               color='black', label="_nolegend_", alpha=0.99, zorder=3)
#         l_med, = ax_main.plot(x, median_predictions_inverse[start_idx:end_idx],
#                               color=color, label="_nolegend_", zorder=4)

#         # Uncertainty bands (no labels to avoid duplicates)
#         for j in range(num_pairs):
#             lower_band = predictions_inverse[start_idx:end_idx, lower_indices[j]]
#             upper_band = predictions_inverse[start_idx:end_idx, upper_indices[-(j+1)]]
#             ax_main.fill_between(x, lower_band, upper_band,
#                                  color=band_color, label="_nolegend_", zorder=2)

#         # Threshold line (no legend entry; we’ll add a proxy)
#         ax_main.axhline(y=threshold_value, color='black', linestyle=':', linewidth=1,
#                         label="_nolegend_", zorder=1)

#         ax_main.set_ylabel("SLA")
#         ax_main.set_title(f"LSTM Model Predictions vs HBM SLA (Points {start_idx} to {end_idx})")
#         ax_main.grid(True)

#         # ---- Build a clean legend with proxies ----
#         handles = [
#             Line2D([], [], color='black', lw=1.5, label="SLA HBM"),
#             Line2D([], [], color=color, lw=1.5, label="Predicted Median SLA"),
#             Patch(facecolor=band_color, edgecolor='none', label="Uncertainty bands"),
#             Line2D([], [], color='black', linestyle=':', lw=1, label=f"Top {peak_threshold}% Threshold ({threshold_value:.2f})"),
#         ]
#         if legend_style == "transparent":
#             leg = ax_main.legend(handles=handles, frameon=False, loc="best")
#         else:  # opaque white legend box (stops color showing through)
#             leg = ax_main.legend(handles=handles, frameon=True, facecolor='white',
#                                  edgecolor='none', framealpha=1.0, loc="best")

#         # ---- Error panel ----
#         err = median_predictions_inverse[start_idx:end_idx] - actuals_inverse[start_idx:end_idx]
#         ax_err.axhline(0.0, color='k', linestyle=':', linewidth=1)
#         ax_err.plot(x, err, color='#a65835ff', label="Prediction − HBM", linewidth=1.2)
#         ax_err.set_ylabel("Error (m)")
#         ax_err.grid(True, alpha=0.6)
#         # Match legend style for error panel
#         if legend_style == "transparent":
#             ax_err.legend(loc="upper right", frameon=False)
#         else:
#             ax_err.legend(loc="upper right", frameon=True, facecolor='white', edgecolor='none', framealpha=1.0)

#         # ---- X-axis formatting ----
#         if timestamps is not None:
#             ax_err.set_xlabel("Date")
#             formatted_labels = [f"{pd.to_datetime(t).strftime('%b')[0]}-{pd.to_datetime(t).strftime('%y')}" for t in x]
#             tick_spacing = max(1, len(x) // 10)
#             ax_err.set_xticks(x[::tick_spacing])
#             ax_err.set_xticklabels(formatted_labels[::tick_spacing], rotation=45)
#         else:
#             ax_err.set_xlabel("Time")

#         fig.tight_layout()

#         if save_plots:
#             os.makedirs(plots_dir, exist_ok=True)
#             base = os.path.join(plots_dir, f"predictions_vs_actual_{i+1}_w_error")
#             if save_svg:
#                 plt.savefig(base + ".svg", format="svg",
#                             facecolor="none", edgecolor="none",
#                             bbox_inches="tight", pad_inches=0.05)
#             if save_png:
#                 plt.savefig(base + ".png", dpi=300, bbox_inches="tight")

#         plt.show()

