import os
import matplotlib.pyplot as plt


def plot_loss_curves_wQuantiles(train_loss, val_loss, train_quantile_losses, val_quantile_losses,
                                quantile_labels, num_epochs, save_plots, plots_dir):
    import matplotlib.pyplot as plt
    import os

    epochs = list(range(1, num_epochs + 1))
    fig, ax_loss = plt.subplots(figsize=(10, 5))
    ax_loss.plot(epochs, train_loss, label="Train Loss", marker="o")
    ax_loss.plot(epochs, val_loss, label="Validation Loss", marker="x")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss Curves")
    ax_loss.legend()
    
    # Check if quantile loss lists are provided and non-empty.
    if train_quantile_losses and val_quantile_losses and len(train_quantile_losses) == len(quantile_labels):
        fig2, ax_quant = plt.subplots(figsize=(10, 5))
        for i, q in enumerate(quantile_labels):
            # Only plot if the individual quantile lists are not empty.
            if train_quantile_losses[i] and val_quantile_losses[i]:
                ax_quant.plot(epochs, train_quantile_losses[i], label=f"Train q{q}", marker="o")
                ax_quant.plot(epochs, val_quantile_losses[i], label=f"Validation q{q}", marker="x")
        ax_quant.set_xlabel("Epoch")
        ax_quant.set_ylabel("Quantile Loss")
        ax_quant.set_title("Quantile Loss Curves")
        ax_quant.legend()
        if save_plots:
            fig2.savefig(os.path.join(plots_dir, "quantile_loss_curves.png"))
    else:
        print("Quantile loss lists are empty, skipping quantile plots.")
    
    if save_plots:
        fig.savefig(os.path.join(plots_dir, "loss_curves.png"))
    #plt.show()
