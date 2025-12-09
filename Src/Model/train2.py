import torch.nn as nn
import torch.optim as optim
import math
import pandas as pd
import yaml
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
import time
import sys
import os
import random
import numpy as np
import torch
from HAR import VectorizedHARModel  # Import the new HAR model
from cnn import CNN
from cnn2 import CNN2


def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Add parent directories to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "Data"))
sys.path.append(os.path.dirname(__file__))


class MAPELoss(nn.Module):
    """Mean Absolute Percentage Error Loss"""

    def __init__(self, epsilon=0.00000001):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        y_pred = y_pred.float()
        y_true = y_true.float()
        eps = torch.tensor(self.epsilon, device=y_true.device, dtype=y_true.dtype)
        denom = torch.clamp(torch.abs(y_true) + eps, min=self.epsilon)
        percentage_error = torch.abs(y_true - y_pred) / denom
        return torch.mean(percentage_error) * 100


class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience=10, min_delta=0.0001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = math.inf
        self.counter = 0
        self.best_state = None

    def __call__(self, val_loss, model):
        improved = val_loss < (self.best_loss - self.min_delta)
        if improved:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights and hasattr(model, "state_dict"):
                self.best_state = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
            return False  # do not stop
        else:
            self.counter += 1
            if self.counter >= self.patience:
                if (
                    self.restore_best_weights
                    and self.best_state is not None
                    and hasattr(model, "load_state_dict")
                ):
                    model.load_state_dict(self.best_state)
                return True  # stop
            return False


def initialize_weights(model, init_type="xavier_uniform", gain=1.0):
    """Initialize model weights based on configuration"""
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if init_type == "xavier_uniform":
                nn.init.xavier_uniform_(module.weight, gain=gain)
            elif init_type == "xavier_normal":
                nn.init.xavier_normal_(module.weight, gain=gain)
            elif init_type == "kaiming_uniform":
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            elif init_type == "kaiming_normal":
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif init_type == "normal":
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif init_type == "uniform":
                nn.init.uniform_(module.weight, a=-0.05, b=0.05)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def train_epoch(model, loader, optimizer, criterion, device, gradient_clip_value=None):
    model.train()
    running_loss = 0.0
    num_batches = len(loader)

    for batch_idx, (X_batch, y_batch) in enumerate(loader):
        X_batch = X_batch.to(device).float()
        y_batch = y_batch.to(device).float()

        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        if gradient_clip_value is not None:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_value)
        optimizer.step()

        running_loss += loss.item()

    return running_loss / max(1, num_batches)


def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    num_batches = len(loader)

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device).float()
            y_batch = y_batch.to(device).float()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            running_loss += loss.item()

    return running_loss / max(1, num_batches)


def load_split_data(config):
    """Load pre-split training data from config paths"""
    split_config = config["data_split"]
    output_dir = split_config["output_dir"]

    # Load training data
    train_x_path = os.path.join(output_dir, split_config["train_x_path"])
    train_y_path = os.path.join(output_dir, split_config["train_y_path"])

    # Load validation data
    val_x_path = os.path.join(output_dir, split_config["val_x_path"])
    val_y_path = os.path.join(output_dir, split_config["val_y_path"])

    # Check if files exist
    for path in [train_x_path, train_y_path, val_x_path, val_y_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing data split file: {path}")

    # Load tensors
    X_train = torch.load(train_x_path)
    y_train = torch.load(train_y_path)
    X_val = torch.load(val_x_path)
    y_val = torch.load(val_y_path)

    return X_train, y_train, X_val, y_val


def load_har_df_data(config):
    """Load HAR data from pickled DataFrames and convert to numpy arrays"""
    split_config = config["data_split"]
    har_dir = split_config["har_df_dir"]

    # Load DataFrames
    X_train_df = pd.read_pickle(
        os.path.join(har_dir, split_config["har_df_train_x_name"])
    )
    y_train_df = pd.read_pickle(
        os.path.join(har_dir, split_config["har_df_train_y_name"])
    )
    X_val_df = pd.read_pickle(os.path.join(har_dir, split_config["har_df_val_x_name"]))
    y_val_df = pd.read_pickle(os.path.join(har_dir, split_config["har_df_val_y_name"]))

    # Convert to numpy arrays for HAR model
    X_train = X_train_df.values.astype(np.float32)
    y_train = y_train_df.values.astype(np.float32)
    X_val = X_val_df.values.astype(np.float32)
    y_val = y_val_df.values.astype(np.float32)

    # Convert to tensors for consistency with other models
    X_train = torch.from_numpy(X_train)
    y_train = torch.from_numpy(y_train)
    X_val = torch.from_numpy(X_val)
    y_val = torch.from_numpy(y_val)

    return X_train, y_train, X_val, y_val


def create_data_loaders(X_train, y_train, X_val, y_val, batch_size=32):
    """Create PyTorch data loaders"""
    # Create datasets
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def log_message_top(message, log_file_path):
    """Log message to the top of the file (newest entries first)"""
    # Read existing content
    existing_content = ""
    if os.path.exists(log_file_path):
        with open(log_file_path, "r", encoding="utf-8") as f:
            existing_content = f.read()

    # Write new message at the top
    with open(log_file_path, "w", encoding="utf-8") as f:
        f.write(message + "\n")
        if existing_content:
            f.write(existing_content)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def create_timestamped_model_folder(base_output_dir):
    """Create a timestamped folder"""
    # Get current timestamp in the specified format
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create the timestamped folder path
    timestamped_folder = os.path.join(base_output_dir, timestamp)

    # Create the directory if it doesn't exist
    os.makedirs(timestamped_folder, exist_ok=True)

    return timestamped_folder


def calculate_tensor_r2(y_true, y_pred):
    """Calculate R² for tensor outputs using erklärte Variation / Gesamtvariation"""
    # Convert to numpy and flatten
    y_true_flat = y_true.detach().cpu().numpy().flatten()
    y_pred_flat = y_pred.detach().cpu().numpy().flatten()

    # Remove any NaN or infinite values
    mask = np.isfinite(y_true_flat) & np.isfinite(y_pred_flat)
    if mask.sum() == 0:
        return 0.0

    y_true_clean = y_true_flat[mask]
    y_pred_clean = y_pred_flat[mask]

    y_mean = np.mean(y_true_clean)
    gesamtvariation = np.sum((y_true_clean - y_mean) ** 2)  # Total variation
    nicht_erklaerte_variation = np.sum(
        (y_true_clean - y_pred_clean) ** 2
    )  # Residual variation

    # Avoid division by zero
    if gesamtvariation == 0:
        return 1.0 if np.isclose(nicht_erklaerte_variation, 0.0) else 0.0

    r2 = 1 - (nicht_erklaerte_variation / gesamtvariation)
    return float(r2)


def calculate_tensor_qlike(y_true, y_pred, epsilon=1e-8):
    """Calculate QLIKE for tensor outputs (pixel-wise)"""
    y_true = torch.clamp(y_true, min=epsilon)
    y_pred = torch.clamp(y_pred, min=epsilon)

    ratio = y_true / y_pred
    qlike = ratio - torch.log(ratio) - 1

    return torch.mean(qlike).item()


def calculate_tensor_mae(y_true, y_pred):
    """Calculate MAE for tensor outputs (pixel-wise)"""
    return torch.mean(torch.abs(y_true - y_pred)).item()


def calculate_final_metrics(model, val_loader, device):
    """Calculate comprehensive metrics for the final model"""
    model.eval() if hasattr(model, "eval") else None
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device).float()
            y_batch = y_batch.to(device).float()

            if hasattr(model, "__call__") and not hasattr(model, "forward"):
                # HAR model - convert to numpy, predict, convert back
                X_np = X_batch.cpu().numpy()
                preds_np = model.predict(X_np)
                preds = torch.from_numpy(preds_np).to(device)
            else:
                # Neural network model
                preds = model(X_batch)

            all_predictions.append(preds.detach().cpu())
            all_targets.append(y_batch.detach().cpu())

    # Concatenate all data
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Calculate all metrics on complete validation set
    mse = torch.mean((all_targets - all_predictions) ** 2).item()
    mae = calculate_tensor_mae(all_targets, all_predictions)
    qlike = calculate_tensor_qlike(all_targets, all_predictions)
    r2 = calculate_tensor_r2(all_targets, all_predictions)

    return mse, mae, qlike, r2


def calculate_har_metrics(model, X_val, y_val):
    """Calculate metrics specifically for HAR model"""
    # Convert tensors to numpy arrays
    X_np = X_val.numpy() if hasattr(X_val, "numpy") else X_val
    y_np = y_val.numpy() if hasattr(y_val, "numpy") else y_val

    # Make predictions
    y_pred_np = model.predict(X_np)

    # Convert to tensors for metric calculation
    y_true_tensor = torch.from_numpy(y_np).float()
    y_pred_tensor = torch.from_numpy(y_pred_np).float()

    # Calculate metrics
    mse = torch.mean((y_true_tensor - y_pred_tensor) ** 2).item()
    mae = calculate_tensor_mae(y_true_tensor, y_pred_tensor)
    qlike = calculate_tensor_qlike(y_true_tensor, y_pred_tensor)
    r2 = calculate_tensor_r2(y_true_tensor, y_pred_tensor)

    return mse, mae, qlike, r2


def train_model(config_path):
    """Main training function"""
    start_time = time.time()

    # Get current date and time for logging
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Load configuration
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Extract training configuration
    train_config = config.get("training", {})
    model_config = config.get("model", {})
    output_config = config.get("output", {})

    # Setup logging
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Get output directory from config or use script directory as default
    output_dir = output_config.get("model_dir", script_dir)
    os.makedirs(output_dir, exist_ok=True)  # Create directory if it doesn't exist

    # Get log file path (stays in original location)
    log_file_name = output_config.get("logs_name", "training_logger.log")
    log_file_path = os.path.join(output_dir, log_file_name)

    # Create timestamped folder for model and results
    timestamped_folder = create_timestamped_model_folder(output_dir)

    # Get model save paths from config - save in timestamped folder
    best_model_name = output_config.get("best_model_name", "best_model.pth")
    results_name = output_config.get("results_name", "training_results.pth")
    model_save_path = os.path.join(timestamped_folder, best_model_name)
    results_path = os.path.join(timestamped_folder, results_name)

    # Training hyperparameters with defaults
    epochs = train_config.get("epochs", 100)
    batch_size = train_config.get("batch_size", 32)
    learning_rate = train_config.get("learning_rate", 0.001)
    patience = train_config.get("patience", 15)
    min_delta = train_config.get("min_delta", 0.0001)

    # NEW: Gradient clipping configuration
    gradient_clip_value = train_config.get("gradient_clip_value", None)

    # NEW: Weight initialization configuration
    weight_init_config = train_config.get("weight_initialization", {})
    init_type = weight_init_config.get("type", "xavier_uniform")
    init_gain = weight_init_config.get("gain", 1.0)

    # NEW: Model selection from config
    model_type = model_config.get("type", "cnn").lower()
    # HAR method label (for logging)
    har_use_ols = bool(model_config.get("use_ols", False))
    har_method_label = "HAR Vectorized"

    # Collect all log messages for this training session
    log_messages = []

    # Print and log initial messages
    start_msg = "🚀 STARTING IV FORECASTING MODEL TRAINING"
    print(start_msg)
    log_messages.append(start_msg)

    datetime_msg = f"Training started: {start_datetime}"
    print(datetime_msg)
    log_messages.append(datetime_msg)

    # Log the timestamped folder location
    folder_msg = f"Model folder: {timestamped_folder}"
    print(folder_msg)
    log_messages.append(folder_msg)

    config_msg = f"Config: {os.path.basename(config_path)}"
    print(config_msg)
    log_messages.append(config_msg)

    # Log model type
    if model_type == "har":
        model_type_msg = f"Model type: HAR Vectorized (Analytical OLS)"
    else:
        model_type_msg = f"Model type: {model_type.upper()}"
    print(model_type_msg)
    log_messages.append(model_type_msg)

    # Hyperparameter logging (make it model-aware)
    if model_type == "har":
        params_msg = "HAR (Vectorized): Uses analytical OLS solution - epochs/LR/batch size not applicable"
        print(params_msg)
        log_messages.append(params_msg)
    else:
        params_msg = f"Epochs: {epochs}, Batch size: {batch_size}, LR: {learning_rate}"
        print(params_msg)
        log_messages.append(params_msg)

        # Only relevant for neural nets
        if gradient_clip_value:
            gc_msg = f"Gradient clipping: {gradient_clip_value}"
            print(gc_msg)
            log_messages.append(gc_msg)

        weight_init_msg = f"Weight initialization: {init_type} (gain: {init_gain})"
        print(weight_init_msg)
        log_messages.append(weight_init_msg)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_msg = f"Device: {device}"
    print(device_msg)
    log_messages.append(device_msg)

    # Set all seeds for reproducibility
    set_all_seeds(config.get("data_split", {}).get("seed", 42))

    # Load data
    load_msg = "Loading pre-split data..."
    print(load_msg)
    log_messages.append(load_msg)

    if model_type == "har":
        X_train, y_train, X_val, y_val = load_har_df_data(config)
    else:
        X_train, y_train, X_val, y_val = load_split_data(config)

    train_data_msg = f"Training data: X{list(X_train.shape)}, y{list(y_train.shape)}"
    val_data_msg = f"Validation data: X{list(X_val.shape)}, y{list(y_val.shape)}"

    print(train_data_msg)
    log_messages.append(train_data_msg)
    print(val_data_msg)
    log_messages.append(val_data_msg)

    # Create data loaders (used for all models now)
    train_loader, val_loader = create_data_loaders(
        X_train, y_train, X_val, y_val, batch_size
    )

    # Initialize model based on config
    if model_type == "har":
        print_summary = bool(model_config.get("print_ols_summary", False))
        model = VectorizedHARModel(print_summary=print_summary)
        model_msg = f"HAR Vectorized model initialized"
        print(model_msg)
        log_messages.append(model_msg)
    elif model_type == "cnn2":
        model = CNN2().to(device)
    else:
        model = CNN().to(device)

    # NEW: Apply weight initialization (skip for HAR)
    if model_type != "har":
        initialize_weights(model, init_type=init_type, gain=init_gain)

    # Select loss function based on config
    loss_function = train_config.get("loss_function", "mse").lower()
    if loss_function == "mape":
        epsilon = train_config.get("mape_epsilon", 1e-8)
        criterion = MAPELoss(epsilon=epsilon)
        loss_msg = f"Loss: MAPE (epsilon={epsilon})"
    elif loss_function == "mae":
        criterion = nn.L1Loss()
        loss_msg = "Loss: MAE"
    else:
        criterion = nn.MSELoss()
        loss_msg = "Loss: MSE"

    print(loss_msg)
    log_messages.append(loss_msg)

    # --- HAR training path ---
    if model_type == "har":
        # Convert tensors to numpy for HAR model
        X_train_np = X_train.numpy()
        y_train_np = y_train.numpy()
        X_val_np = X_val.numpy()
        y_val_np = y_val.numpy()

        # Train the HAR model
        training_msg = "Training HAR model..."
        print(training_msg)
        log_messages.append(training_msg)

        model.fit(X_train_np, y_train_np)

        trained_msg = "HAR model trained successfully!"
        print(trained_msg)
        log_messages.append(trained_msg)

        # Calculate validation metrics
        val_metrics_msg = "Calculating validation metrics..."
        print(val_metrics_msg)
        log_messages.append(val_metrics_msg)

        mse, mae, qlike, r2 = calculate_har_metrics(model, X_val, y_val)

        # Log validation metrics
        metrics_msg = f"{har_method_label} | VAL -> MSE: {mse:.6f}, MAE: {mae:.6f}, QLIKE: {qlike:.6f}, R²: {r2:.4f}"
        print(metrics_msg)
        log_messages.append(metrics_msg)

        # Retrain on combined data for final model
        retrain_msg = (
            "Retraining HAR on combined train+validation data for final model..."
        )
        print(retrain_msg)
        log_messages.append(retrain_msg)

        # Combine training and validation data
        X_combined = np.concatenate([X_train_np, X_val_np], axis=0)
        y_combined = np.concatenate([y_train_np, y_val_np], axis=0)

        # Create new HAR model for final training
        final_model = VectorizedHARModel(
            print_summary=bool(model_config.get("print_ols_summary", False))
        )
        final_model.fit(X_combined, y_combined)

        final_msg = f"Final HAR model trained on {len(X_combined)} combined samples"
        print(final_msg)
        log_messages.append(final_msg)

        # Save model and coefficients
        coefficients = final_model.get_coefficients()

        checkpoint = {
            "model_type": "har_vectorized",
            "coefficients": {
                "beta_0": coefficients["beta_0"].tolist(),
                "beta_d": coefficients["beta_d"].tolist(),
                "beta_w": coefficients["beta_w"].tolist(),
                "beta_m": coefficients["beta_m"].tolist(),
            },
            "grid_shape": final_model.grid_shape,
            "n_grid_points": final_model.n_grid_points,
            "config": config,
            "val_metrics": {
                "mse": mse,
                "mae": mae,
                "qlike": qlike,
                "r2": r2,
            },
            "retrained_on_train_val": True,
            "train_samples": len(X_train_np),
            "val_samples": len(X_val_np),
            "combined_samples": len(X_combined),
        }
        torch.save(checkpoint, model_save_path)

        # Save results
        results = {
            "model_type": "har",
            "har_method": har_method_label,
            "val_metrics": {"mse": mse, "mae": mae, "qlike": qlike, "r2": r2},
            "final_model_samples": len(X_combined),
            "retrained_on_train_val": True,
            "timestamped_folder": timestamped_folder,
            "config": config,
        }
        torch.save(results, results_path)

        total_time = time.time() - start_time
        completed_msg = f"✅ {har_method_label} training completed in {total_time:.2f}s"
        print(completed_msg)
        log_messages.append(completed_msg)

        # Write log
        log_messages.append(
            "________________________________________________________________________"
        )
        log_content = "\n".join(log_messages)
        log_message_top(log_content, log_file_path)
        return results

    # --- CNN/CNN2 training path ---
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    # Early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)

    params_count_msg = (
        f"Model parameters: {sum(p.numel() for p in model.parameters()):,}"
    )
    print(params_count_msg)
    log_messages.append(params_count_msg)

    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")

    training_start_msg = "Starting training loop..."
    print(training_start_msg)
    log_messages.append(training_start_msg)

    for epoch in range(epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device, gradient_clip_value
        )
        val_loss = validate_epoch(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        epoch_msg = f"Epoch {epoch+1:03d}/{epochs} | train: {train_loss:.6f} | val: {val_loss:.6f}"
        print(epoch_msg)
        log_messages.append(epoch_msg)

        # Save best model
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_loss": best_val_loss,
                    "config": config,
                },
                model_save_path,
            )

        # Early stopping
        if early_stopping(val_loss, model):
            es_msg = f"Early stopping at epoch {epoch+1}"
            print(es_msg)
            log_messages.append(es_msg)
            break

    # Training completed
    total_time = time.time() - start_time
    completed_msg = f"✅ Training completed in {total_time:.2f}s"
    print(completed_msg)
    log_messages.append(completed_msg)

    best_loss_msg = f"Best validation loss: {best_val_loss:.6f}"
    print(best_loss_msg)
    log_messages.append(best_loss_msg)

    # NEW: Calculate comprehensive metrics for the best model
    print("Calculating final metrics for best model...")

    # Load the best model
    checkpoint = torch.load(model_save_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Calculate all metrics
    final_mse, final_mae, final_qlike, final_r2 = calculate_final_metrics(
        model, val_loader, device
    )

    # Save results
    results = {
        "model_type": model_type,
        "best_val_loss": best_val_loss,
        "final_metrics": {
            "mse": final_mse,
            "mae": final_mae,
            "qlike": final_qlike,
            "r2": final_r2,
        },
        "train_losses": train_losses,
        "val_losses": val_losses,
        "timestamped_folder": timestamped_folder,
        "config": config,
    }
    torch.save(results, results_path)

    final_metrics_msg = f"VAL -> MSE: {final_mse:.6f}, MAE: {final_mae:.6f}, QLIKE: {final_qlike:.6f}, R²: {final_r2:.4f}"
    print(final_metrics_msg)
    log_messages.append(final_metrics_msg)

    log_messages.append(
        "________________________________________________________________________"
    )
    log_content = "\n".join(log_messages)
    log_message_top(log_content, log_file_path)

    return results


if __name__ == "__main__":
    # Default to project config.yaml if no CLI arg is provided
    default_cfg = r"C:\Users\vince\Desktop\Lernumgebung\UR\Masterarbeit\config.yaml"
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else default_cfg
    train_model(cfg_path)
