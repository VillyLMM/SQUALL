import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
from scipy.stats import gaussian_kde

def plot_predicted_actual_density(actuals, predictions,
                                  left_percentile=5, right_percentile=95,
                                  left_ylim=3.5, right_ylim=3.5,
                                  figsize=(10, 10),
                                  save_plots=False, save_dir=None):

    # ----------------------------------------------------
    # GLOBAL STYLE SETTINGS
    # ----------------------------------------------------
    plt.rcParams.update({
        "font.size": 16,
        "axes.titlesize": 16,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16
    })

    # ----------------------------------------------------
    # KDE + Percentile Prep
    # ----------------------------------------------------
    x_min = np.min(actuals)
    x_max = np.max(actuals)

    x_left_max = np.percentile(actuals, left_percentile)
    x_right_min = np.percentile(actuals, right_percentile)

    kde = gaussian_kde(actuals)
    density_5th = kde(x_left_max)[0]
    density_95th = kde(x_right_min)[0]

    # ----------------------------------------------------
    # FIGURE LAYOUT
    # ----------------------------------------------------
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(nrows=2, ncols=2, height_ratios=[2, 1])

    ax_main = fig.add_subplot(gs[0, :])
    ax_left = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])

    # ----------------------------------------------------
    # MAIN PANEL — FULL RANGE (NO FILL)
    # ----------------------------------------------------
    sns.kdeplot(actuals, ax=ax_main, color='black', fill=False, linewidth=3, label="HBM")
    sns.kdeplot(predictions, ax=ax_main, color='red', fill=False, linewidth=3, label="LSTM")

    ax_main.set_xlabel("Water Level [m]")
    ax_main.set_ylabel("Density")
    ax_main.legend()
    ax_main.grid(True)

    # ----------------------------------------------------
    # LOWER TAIL PANEL
    # ----------------------------------------------------
    sns.kdeplot(actuals, ax=ax_left, color='black', fill=False, linewidth=2)
    sns.kdeplot(predictions, ax=ax_left, color='red', fill=False, linewidth=2)

    ax_left.set_xlim(x_min, x_left_max)
    ax_left.set_ylim(0, density_5th)
    ax_left.set_title(f"Lower Tail (≤ {left_percentile}th percentile)")
    ax_left.grid(True)
    ax_left.set_ylabel("")
    ax_right.set_ylabel("")


    # ----------------------------------------------------
    # UPPER TAIL PANEL
    # ----------------------------------------------------
    sns.kdeplot(actuals, ax=ax_right, color='black', fill=False, linewidth=2)
    sns.kdeplot(predictions, ax=ax_right, color='red', fill=False, linewidth=1)

    ax_right.set_xlim(x_right_min, x_max)
    ax_right.set_ylim(0, density_95th)
    ax_right.set_title(f"Upper Tail (≥ {right_percentile}th percentile)")
    ax_right.grid(True)
    ax_left.set_ylabel("")
    ax_right.set_ylabel("")

    plt.tight_layout()

    # ----------------------------------------------------
    # SAVE FIGURE
    # ----------------------------------------------------
    if save_plots and save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, "predicted_actual_density.png"),
                    dpi=300, bbox_inches="tight")

    #plt.show()
    return fig, ax_main, ax_left, ax_right


def plot_predicted_actual_density_simple(actuals, predictions,
                                         figsize=(6, 6),
                                         save_plots=False, save_dir=None):

    # Global style
    plt.rcParams.update({
        "font.size": 16,
        "axes.titlesize": 16,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16
    })

    # KDE object
    kde = gaussian_kde(actuals)

    # x-limits
    x_min = np.min(actuals)
    x_max = np.max(actuals)

    fig, ax = plt.subplots(figsize=figsize)

    # KDE curves — no fill
    sns.kdeplot(actuals, ax=ax, color='black', fill=False, linewidth=3, label="HBM")
    sns.kdeplot(predictions, ax=ax, color='red', fill=False, linewidth=2, label="LSTM")

    ax.set_xlabel("Water Level [m]")
    ax.set_ylabel("Density")
    ax.grid(True)
    ax.legend()

    plt.tight_layout()

    # Save
    if save_plots and save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, "predicted_actual_density_simple.png"),
                    dpi=300, bbox_inches="tight")

    #plt.show()
    return fig, ax








