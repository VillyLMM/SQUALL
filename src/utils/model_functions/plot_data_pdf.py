import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def plot_data_pdf(y_train, y_val, y_test,
                        left_percentile=10, right_percentile=90,
                        left_ylim=3.5, right_ylim=3.5,
                        figsize=(8, 8)):
    """
    Plots the KDE density curves for the train, validation, and test target values.
    
    The figure includes:
      - A main plot showing the full range of the density.
      - A left subplot zooming in on the lower tail (up to left_percentile).
      - A right subplot zooming in on the upper tail (from right_percentile).
    
    Parameters:
      y_train, y_val, y_test: Target values (as PyTorch tensors or NumPy arrays).
      left_percentile (int): Percentile for the upper x-axis limit of the left tail plot (default 10).
      right_percentile (int): Percentile for the lower x-axis limit of the right tail plot (default 90).
      left_ylim (float): Upper y-axis limit for the left tail plot (default 3.5).
      right_ylim (float): Upper y-axis limit for the right tail plot (default 3.5).
      figsize (tuple): Figure size (default (8, 8)).
      
    Returns:
      fig, ax_main, ax_left, ax_right: The figure and axes handles.
    """
    # Convert to NumPy arrays (if they are tensors, move to CPU and flatten)
    if hasattr(y_train, 'cpu'):
        y_train_np = y_train.cpu().numpy().flatten()
    else:
        y_train_np = np.array(y_train).flatten()
        
    if hasattr(y_val, 'cpu'):
        y_val_np = y_val.cpu().numpy().flatten()
    else:
        y_val_np = np.array(y_val).flatten()
        
    if hasattr(y_test, 'cpu'):
        y_test_np = y_test.cpu().numpy().flatten()
    else:
        y_test_np = np.array(y_test).flatten()
    
    # Combine all data to compute overall statistics for x-axis limits
    all_data = np.concatenate([y_train_np, y_val_np, y_test_np])
    x_left_min = np.min(all_data)
    x_left_max = np.percentile(all_data, left_percentile)
    x_right_min = np.percentile(all_data, right_percentile)
    x_right_max = np.max(all_data)
    
    # Create figure and gridspec layout
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(nrows=2, ncols=2, height_ratios=[2, 1])
    
    ax_main = fig.add_subplot(gs[0, :])  # Main plot spanning both columns
    ax_left = fig.add_subplot(gs[1, 0])    # Left tail plot
    ax_right = fig.add_subplot(gs[1, 1])   # Right tail plot
    
    # Main density plot (full range)
    sns.kdeplot(y_train_np, label='Train', fill=True, ax=ax_main)
    sns.kdeplot(y_val_np, label='Validation', fill=True, ax=ax_main)
    sns.kdeplot(y_test_np, label='Test', fill=True, ax=ax_main)
    ax_main.set_xlabel("Target Value")
    ax_main.set_ylabel("Density")
    ax_main.set_title("PDF of Target Values in Train, Validation, and Test Sets")
    ax_main.legend()
    ax_main.grid(True)
    
    # Left tail plot: zoom in on the lower tail (up to left_percentile)
    sns.kdeplot(y_train_np, label='Train', fill=True, ax=ax_left)
    sns.kdeplot(y_val_np, label='Validation', fill=True, ax=ax_left)
    sns.kdeplot(y_test_np, label='Test', fill=True, ax=ax_left)
    ax_left.set_xlim(x_left_min, x_left_max)
    ax_left.set_xlabel("Target Value")
    ax_left.set_ylabel("Density")
    ax_left.set_title(f"Left {left_percentile}% Tail")
    ax_left.set_ylim(0, left_ylim)
    ax_left.grid(True)
    
    # Right tail plot: zoom in on the upper tail (from right_percentile)
    sns.kdeplot(y_train_np, label='Train', fill=True, ax=ax_right)
    sns.kdeplot(y_val_np, label='Validation', fill=True, ax=ax_right)
    sns.kdeplot(y_test_np, label='Test', fill=True, ax=ax_right)
    ax_right.set_xlim(x_right_min, x_right_max)
    ax_right.set_xlabel("Target Value")
    ax_right.set_ylabel("Density")
    ax_right.set_title(f"Right {right_percentile}% Tail")
    ax_right.set_ylim(0, right_ylim)
    ax_right.grid(True)
    
    plt.tight_layout()
    #plt.show()
    
    return fig, ax_main, ax_left, ax_right
