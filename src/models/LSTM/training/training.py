import time
import copy
import torch
import logging

def train_model(
    model,
    criterion,
    optimizer,
    train_loader,
    val_loader,
    max_epochs=100,
    patience=10,
    logger=None,
):
    # trains with early stopping; returns best state dict, loss curves, and best epoch
    tic = time.time()
    train_losses, val_losses = [], []
    
    device = next(model.parameters()).device
    
    
    best_val_loss = float("inf")
    best_model_state = None
    best_epoch = -1
    epochs_without_improvement = 0
    
    
    for epoch in range(max_epochs):
        # training
        model.train()
        total_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
    
        # validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                preds = model(X_batch)
                total_val_loss += criterion(preds, y_batch).item()
        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        if logger is not None:
            logger.info(
                f"Epoch [{epoch+1}/{max_epochs}]  "
                f"Train Loss: {avg_train_loss:.6f}  Val Loss: {avg_val_loss:.6f}"
            )
    
        # early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            epochs_without_improvement += 1
    
        if epochs_without_improvement >= patience:
            if logger is not None:
                logger.info(
                    f"Early stopping triggered at epoch {epoch+1}. "
                    f"Best epoch was {best_epoch} with Val Loss = {best_val_loss:.6f}"
                )
            break
    
    toc = time.time()
    if logger is not None:
        logging.info(
            f"Training completed in {(toc - tic):.2f} seconds. "
            f"Best Val Loss: {best_val_loss:.6f} at epoch {best_epoch}."
        )


    return best_model_state, train_losses, val_losses, best_val_loss, best_epoch
