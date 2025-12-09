import torch
import torch.nn as nn
import yaml
import os
import sys
import time
from datetime import datetime
from torch.utils.data import DataLoader, TensorDataset
from cnn import CNN
from cnn2 import CNN2
from HAR import VectorizedHARModel  # Import the new HAR model
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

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
        epsilon_tensor = torch.tensor(
            self.epsilon, device=y_true.device, dtype=y_true.dtype
        )
        denominator = torch.clamp(torch.abs(y_true) + epsilon_tensor, min=self.epsilon)
        percentage_error = torch.abs(y_true - y_pred) / denominator
        return torch.mean(percentage_error) * 100


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def get_available_model_folders(base_output_dir):
    """Get list of available trained model folders"""
    if not os.path.exists(base_output_dir):
        return []

    folders = []
    for item in os.listdir(base_output_dir):
        item_path = os.path.join(base_output_dir, item)
        if os.path.isdir(item_path) and item.replace("_", "").isdigit():
            # Check if folder contains a model file
            model_files = [
                f for f in os.listdir(item_path) if f.endswith(".pth") and "model" in f
            ]
            if model_files:
                folders.append(item)

    return sorted(folders)


def select_model_folder(config, preselected_folder=None):
    output_config = config.get("output", {})
    base_output_dir = output_config.get("model_dir", "Results/models")
    available_folders = get_available_model_folders(base_output_dir)

    # Check for interactive flag in config
    interactive = config.get("interactive", True)

    if preselected_folder is not None:
        # Use the folder directly if provided
        return os.path.join(base_output_dir, preselected_folder)

    if not available_folders:
        print(f"❌ No trained model folders found in {base_output_dir}")
        return None

    if not interactive:
        # Non-interactive mode: pick the first folder if only one, else error or pick first
        if len(available_folders) == 1:
            return os.path.join(base_output_dir, available_folders[0])
        else:
            print(
                f"⚠️  Non-interactive mode: Multiple model folders found. Using the first: {available_folders[0]}"
            )
            return os.path.join(base_output_dir, available_folders[0])

    if len(available_folders) == 1:
        return os.path.join(base_output_dir, available_folders[0])

    # Get available folders
    available_folders = get_available_model_folders(base_output_dir)

    if not available_folders:
        print(f"❌ No trained model folders found in {base_output_dir}")
        return None

    print("\n📂 Available trained model folders:")
    print("-" * 50)
    for i, folder in enumerate(available_folders, 1):
        folder_path = os.path.join(base_output_dir, folder)
        model_files = [f for f in os.listdir(folder_path) if f.endswith(".pth")]
        print(f"{i:2d}. {folder} ({len(model_files)} files)")

    print("-" * 50)

    while True:
        try:
            choice = input(
                f"\nSelect folder (1-{len(available_folders)}) or enter folder name directly: "
            ).strip()

            # Check if it's a number
            if choice.isdigit():
                choice_idx = int(choice) - 1
                if 0 <= choice_idx < len(available_folders):
                    selected_folder = available_folders[choice_idx]
                    break
                else:
                    print(
                        f"❌ Please enter a number between 1 and {len(available_folders)}"
                    )
                    continue

            # Check if it's a direct folder name
            if choice in available_folders:
                selected_folder = choice
                break

            # Check if folder exists in directory
            folder_path = os.path.join(base_output_dir, choice)
            if os.path.exists(folder_path):
                model_files = [
                    f
                    for f in os.listdir(folder_path)
                    if f.endswith(".pth") and "model" in f
                ]
                if model_files:
                    selected_folder = choice
                    break
                else:
                    print(f"❌ No model files found in folder: {choice}")
                    continue

            print(f"❌ Folder '{choice}' not found. Please try again.")

        except ValueError:
            print("❌ Invalid input. Please enter a number or folder name.")

    return os.path.join(base_output_dir, selected_folder)


def load_test_data(config):
    """Load test data from config paths"""
    split_config = config["data_split"]
    output_dir = split_config["output_dir"]

    # Load test data
    test_x_path = os.path.join(output_dir, split_config["test_x_path"])
    test_y_path = os.path.join(output_dir, split_config["test_y_path"])

    # Check if files exist
    for path in [test_x_path, test_y_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Test data file not found: {path}")

    # Load tensors
    X_test = torch.load(test_x_path)
    y_test = torch.load(test_y_path)

    return X_test, y_test


def load_har_test_data(config):
    """Load HAR test data from pickled DataFrames and convert to numpy arrays"""
    split_config = config["data_split"]
    har_dir = split_config["har_df_dir"]

    # Load test DataFrames
    X_test_df = pd.read_pickle(
        os.path.join(har_dir, split_config["har_df_test_x_name"])
    )
    y_test_df = pd.read_pickle(
        os.path.join(har_dir, split_config["har_df_test_y_name"])
    )

    # Convert to numpy arrays for HAR model
    X_test = X_test_df.values.astype(np.float32)
    y_test = y_test_df.values.astype(np.float32)

    # Convert to tensors for consistency with other models
    X_test = torch.from_numpy(X_test)
    y_test = torch.from_numpy(y_test)

    return X_test, y_test


def create_test_data_loader(X_test, y_test, batch_size=32):
    """Create PyTorch data loader for test data"""
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader


def calculate_tensor_r2_torch(y_true, y_pred):
    y_true_flat = y_true.view(-1)
    y_pred_flat = y_pred.view(-1)
    mask = torch.isfinite(y_true_flat) & torch.isfinite(y_pred_flat)
    if mask.sum() == 0:
        return 0.0
    y_true_clean = y_true_flat[mask]
    y_pred_clean = y_pred_flat[mask]
    y_mean = torch.mean(y_true_clean)
    tot = torch.sum((y_true_clean - y_mean) ** 2)
    res = torch.sum((y_true_clean - y_pred_clean) ** 2)
    if tot == 0:
        return 1.0 if res == 0 else 0.0
    return (1 - res / tot).item()


def calculate_tensor_qlike(y_true, y_pred, epsilon=1e-8):
    y_true = torch.clamp(y_true, min=epsilon)
    y_pred = torch.clamp(y_pred, min=epsilon)
    ratio = y_true / y_pred
    qlike = ratio - torch.log(ratio) - 1
    return torch.mean(qlike).item()


def calculate_tensor_mae(y_true, y_pred):
    return torch.mean(torch.abs(y_true - y_pred)).item()


def reconstruct_har_model_from_checkpoint(checkpoint):
    """Reconstruct VectorizedHARModel from saved coefficients (always ravel to 1D)."""
    if str(checkpoint.get("model_type", "")).lower() in {"har", "har_vectorized"}:
        coeffs = checkpoint["coefficients"]
        model = VectorizedHARModel(print_summary=False)
        model.beta_0 = np.asarray(coeffs["beta_0"]).ravel().astype(np.float64)
        model.beta_d = np.asarray(coeffs["beta_d"]).ravel().astype(np.float64)
        model.beta_w = np.asarray(coeffs["beta_w"]).ravel().astype(np.float64)
        model.beta_m = np.asarray(coeffs["beta_m"]).ravel().astype(np.float64)
        model.n_grid_points = model.beta_0.size
        model.grid_shape = tuple(checkpoint.get("grid_shape", (8, 11)))
        model.is_fitted = True
        return model
    else:
        raise ValueError("Unsupported HAR checkpoint format")


def log_message_top(content: str, logfile_path: str):
    os.makedirs(os.path.dirname(logfile_path), exist_ok=True)
    try:
        prev = ""
        if os.path.exists(logfile_path):
            with open(logfile_path, "r", encoding="utf-8") as f:
                prev = f.read()
        with open(logfile_path, "w", encoding="utf-8") as f:
            f.write(content.rstrip() + "\n")
            if prev:
                f.write(prev)
    except Exception:
        with open(logfile_path, "a", encoding="utf-8") as f:
            f.write(content.rstrip() + "\n")


def calculate_comprehensive_test_metrics(model, data_loader, device, config):
    """
    Evaluate a model on the given DataLoader and return common metrics.
    Works for both neural networks and HAR models.
    """
    all_predictions = []
    all_targets = []

    if hasattr(model, "predict") and not hasattr(model, "forward"):
        # HAR model
        for X_batch, y_batch in data_loader:
            X_np = X_batch.numpy()
            y_np = y_batch.numpy()
            pred_np = model.predict(X_np)
            all_predictions.append(torch.from_numpy(pred_np))
            all_targets.append(torch.from_numpy(y_np))
    else:
        # Neural network model
        model.eval()
        with torch.no_grad():
            for X_batch, y_batch in data_loader:
                X_batch = X_batch.to(device).float()
                y_batch = y_batch.to(device).float()
                pred = model(X_batch).float()
                all_predictions.append(pred.detach().cpu())
                all_targets.append(y_batch.detach().cpu())

    y_true = torch.cat(all_targets, dim=0)
    y_pred = torch.cat(all_predictions, dim=0)

    # Always flatten for metric calculation
    y_true = y_true.view(y_true.size(0), -1).float()
    y_pred = y_pred.view(y_pred.size(0), -1).float()

    # Debug: print shapes
    print(f"[DEBUG] y_true shape: {y_true.shape}, y_pred shape: {y_pred.shape}")

    # Calculate metrics
    train_cfg = config.get("training", {})
    loss_name = str(train_cfg.get("loss_function", "mse")).lower()
    mape_eps = float(train_cfg.get("mape_epsilon", 1e-8))

    # Choose primary loss
    if loss_name == "mae":
        primary_loss_fn = nn.L1Loss(reduction="mean")
    elif loss_name == "mape":
        primary_loss_fn = MAPELoss(epsilon=mape_eps)
    else:
        loss_name = "mse"
        primary_loss_fn = nn.MSELoss(reduction="mean")

    # Primary loss
    loss = primary_loss_fn(y_pred, y_true).item()

    # Secondary metrics
    mse = torch.mean((y_true - y_pred) ** 2).item()
    mae = torch.mean(torch.abs(y_true - y_pred)).item()
    r2 = calculate_tensor_r2_torch(y_true, y_pred)
    qlike = calculate_tensor_qlike(y_true, y_pred)

    return {
        "loss_function": loss_name,
        "loss": loss,
        "mse": mse,
        "mae": mae,
        "qlike": qlike,
        "r2": r2,
    }


def detect_model_type_from_checkpoint(checkpoint):
    """Try to infer model type from checkpoint keys or structure"""
    if "model_type" in checkpoint:
        return checkpoint["model_type"]
    if "coefficients" in checkpoint:
        return "har"
    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
        # Better heuristic: check for specific layer names
        layer_names = list(state.keys())

        # Check for CNN2 specific layers (encoder-decoder structure)
        if any(
            "enc1_conv" in k or "dec1_conv" in k or "bottleneck" in k
            for k in layer_names
        ):
            return "cnn2"
        # Check for basic CNN layers
        elif any("conv" in k for k in layer_names):
            return "cnn"

        # Default fallback
        return "cnn"
    return "unknown"


def test_model(config_path, preselected_folder=None, model_folder=None):
    """Main testing function"""
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Load configuration
    config = load_config(config_path)
    output_config = config.get("output", {})
    train_config = config.get("training", {})
    model_config = config.get("model", {})

    # Collect log messages
    log_messages = []

    # Start messages
    start_msg = "🧪 STARTING IV FORECASTING MODEL TESTING"
    print(start_msg)
    log_messages.append(start_msg)

    datetime_msg = f"Testing started: {start_datetime}"
    print(datetime_msg)
    log_messages.append(datetime_msg)

    config_msg = f"Config: {os.path.basename(config_path)}"
    print(config_msg)
    log_messages.append(config_msg)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_msg = f"Device: {device}"
    print(device_msg)
    log_messages.append(device_msg)

    # Select model folder
    interactive = config.get("interactive", True)
    if not interactive and model_folder is not None:
        model_folder_path = model_folder
    else:
        model_folder_path = select_model_folder(config, preselected_folder)
    if model_folder_path is None:
        error_msg = "❌ No model folder selected. Exiting."
        print(error_msg)
        log_messages.append(error_msg)
        return

    folder_msg = f"Selected model folder: {os.path.basename(model_folder_path)}"
    print(folder_msg)
    log_messages.append(folder_msg)

    # Find model file in selected folder
    best_model_name = output_config.get("best_model_name", "best_model.pth")
    model_path = os.path.join(model_folder_path, best_model_name)

    if not os.path.exists(model_path):
        # Try to find any model file
        model_files = [
            f
            for f in os.listdir(model_folder_path)
            if f.endswith(".pth") and "model" in f
        ]
        if model_files:
            model_path = os.path.join(model_folder_path, model_files[0])
            model_msg = f"Using model file: {model_files[0]}"
        else:
            error_msg = f"❌ No model file found in {model_folder_path}"
            print(error_msg)
            log_messages.append(error_msg)
            return
    else:
        model_msg = f"Using model file: {best_model_name}"

    print(model_msg)
    log_messages.append(model_msg)

    # Load checkpoint first to detect model type
    try:
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(model_path, map_location=device)

        # Detect model type
        if "model_type" in checkpoint and checkpoint["model_type"] == "har_vectorized":
            model_type = "har"
            detection_msg = "Model type detected: HAR Vectorized"
        elif "model_type" in checkpoint:
            model_type = checkpoint["model_type"]
            detection_msg = f"Model type from checkpoint: {model_type.upper()}"
        else:
            model_type = detect_model_type_from_checkpoint(checkpoint)
            detection_msg = f"Model type detected from checkpoint: {model_type.upper()}"

        print(detection_msg)
        log_messages.append(detection_msg)

    except Exception as e:
        error_msg = f"❌ Error loading checkpoint for model type detection: {e}"
        print(error_msg)
        log_messages.append(error_msg)
        return

    # Load test data based on model type
    load_msg = "Loading test data..."
    print(load_msg)
    log_messages.append(load_msg)

    try:
        if model_type == "har":
            X_test, y_test = load_har_test_data(config)
        else:
            X_test, y_test = load_test_data(config)

        test_data_msg = f"Test data: X{list(X_test.shape)}, y{list(y_test.shape)}"
        print(test_data_msg)
        log_messages.append(test_data_msg)
    except FileNotFoundError as e:
        error_msg = f"❌ {e}"
        print(error_msg)
        log_messages.append(error_msg)
        return

    # Create test data loader
    batch_size = train_config.get("batch_size", 32)
    test_loader = create_test_data_loader(X_test, y_test, batch_size)

    # Load model
    load_model_msg = "Loading trained model..."
    print(load_model_msg)
    log_messages.append(load_model_msg)

    try:
        # Initialize model based on detected type
        if model_type == "har":
            model = reconstruct_har_model_from_checkpoint(checkpoint)
            model_init_msg = "Initialized HAR Vectorized model from checkpoint"
        elif model_type == "cnn2":
            model = CNN2().to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model_init_msg = "Initialized CNN2 model"
        else:  # Default to CNN
            model = CNN().to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model_init_msg = "Initialized CNN model"

        print(model_init_msg)
        log_messages.append(model_init_msg)

        # Log training info from checkpoint
        if model_type != "har":
            if "epoch" in checkpoint:
                checkpoint_msg = (
                    f"Model trained for {checkpoint.get('epoch', 0)} epochs"
                )
                print(checkpoint_msg)
                log_messages.append(checkpoint_msg)

            if "best_val_loss" in checkpoint:
                val_loss_msg = (
                    f"Best validation loss: {checkpoint['best_val_loss']:.6f}"
                )
                print(val_loss_msg)
                log_messages.append(val_loss_msg)
        else:
            # HAR specific info
            if (
                "retrained_on_train_val" in checkpoint
                and checkpoint["retrained_on_train_val"]
            ):
                retrain_msg = f"HAR model was retrained on {checkpoint.get('combined_samples', 'unknown')} combined samples"
                print(retrain_msg)
                log_messages.append(retrain_msg)

    except Exception as e:
        error_msg = f"❌ Error loading model: {e}"
        print(error_msg)
        log_messages.append(error_msg)
        return

    # Model info
    if model_type != "har":
        params_count_msg = (
            f"Model parameters: {sum(p.numel() for p in model.parameters()):,}"
        )
        print(params_count_msg)
        log_messages.append(params_count_msg)
    else:
        coeffs_msg = f"HAR model coefficients: {model.n_grid_points * 4:,} total"
        print(coeffs_msg)
        log_messages.append(coeffs_msg)

    # Run testing
    testing_msg = "Running model evaluation on test data..."
    print(testing_msg)
    log_messages.append(testing_msg)

    # Calculate comprehensive metrics
    test_metrics = calculate_comprehensive_test_metrics(
        model, test_loader, device, config
    )

    # Log test results
    results_msg = "📊 TEST RESULTS:"
    print(results_msg)
    log_messages.append(results_msg)

    loss_type = test_metrics["loss_function"].upper()
    test_loss_msg = f"{loss_type} Loss: {test_metrics['loss']:.6f}"
    print(test_loss_msg)
    log_messages.append(test_loss_msg)

    mse_msg = f"MSE: {test_metrics['mse']:.6f}"
    print(mse_msg)
    log_messages.append(mse_msg)

    mae_msg = f"MAE: {test_metrics['mae']:.6f}"
    print(mae_msg)
    log_messages.append(mae_msg)

    qlike_msg = f"QLIKE: {test_metrics['qlike']:.6f}"
    print(qlike_msg)
    log_messages.append(qlike_msg)

    r2_msg = f"R²: {test_metrics['r2']:.4f}"
    print(r2_msg)
    log_messages.append(r2_msg)

    # Save test results
    test_results = {
        "model_folder": os.path.basename(model_folder_path),
        "model_path": model_path,
        "model_type": model_type,
        "test_metrics": test_metrics,
        "test_data_shape": {"X_test": list(X_test.shape), "y_test": list(y_test.shape)},
        "config": config,
        "test_datetime": start_datetime,
        "test_duration": time.time() - start_time,
    }

    # Save to model folder
    test_results_path = os.path.join(model_folder_path, "test_results.pth")
    torch.save(test_results, test_results_path)

    results_saved_msg = f"Test results saved to: {test_results_path}"
    print(results_saved_msg)
    log_messages.append(results_saved_msg)

    # Create test logger in the base output directory
    base_output_dir = output_config.get("model_dir", "Results/models")
    test_log_path = os.path.join(base_output_dir, "test_logger.log")

    # Completion message
    total_time = time.time() - start_time
    completed_msg = f"✅ Testing completed in {total_time:.2f}s"
    print(completed_msg)
    log_messages.append(completed_msg)

    log_messages.append(
        "________________________________________________________________________"
    )

    # Write all log messages to test logger
    log_content = "\n".join(log_messages)
    log_message_top(log_content, test_log_path)

    test_log_msg = f"Test log saved to: {test_log_path}"
    print(test_log_msg)

    return test_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to config YAML file"
    )
    parser.add_argument(
        "--model-folder", type=str, default=None, help="Path to trained model folder"
    )
    args = parser.parse_args()

    try:
        # Load config to check interactive mode
        config = load_config(args.config)
        interactive = config.get("interactive", True)
        # If interactive is false and model-folder is provided, use it directly
        if not interactive and args.model_folder is not None:
            results = test_model(args.config, model_folder=args.model_folder)
        else:
            results = test_model(args.config, preselected_folder=args.model_folder)
        print("")  # Empty line for separation
    except Exception as e:
        print(f"❌ Testing failed: {e}")
        sys.exit(1)
