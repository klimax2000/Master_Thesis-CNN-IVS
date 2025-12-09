import random
import torch
import yaml
import os
import sys
import datetime
import time


def load_tensor_from_config(config_path):
    """Load IV tensor and create time-shifted forecasting pairs from config"""
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Get X path from iv_surface section
    x_path = config["iv_surface"]["x_path"]

    # Get target configuration
    target_config = config["target"]
    forecast_horizon = target_config.get("forecast_horizon", "1_month")

    if not os.path.exists(x_path):
        raise FileNotFoundError(f"IV tensor file not found: {x_path}")

    print(f"Loading IV tensor from: {x_path}")

    # Load the data (could be tensor or dict)
    loaded_data = torch.load(x_path)

    # Handle different data formats
    if isinstance(loaded_data, dict):
        print(f"Loaded data is a dictionary with keys: {list(loaded_data.keys())}")

        # Try common key names for the tensor data
        possible_keys = ["tensor", "data", "iv_tensor", "X", "iv_surface", "surfaces"]
        iv_tensor = None

        for key in possible_keys:
            if key in loaded_data:
                iv_tensor = loaded_data[key]
                print(f"Found tensor data under key: '{key}'")
                break

        if iv_tensor is None:
            raise ValueError(
                f"No tensor found in the loaded dictionary. Available keys: {list(loaded_data.keys())}"
            )

        dates = loaded_data.get("dates", None)
        if dates is not None:
            print(f"Found {len(dates)} date entries for time alignment")

    elif isinstance(loaded_data, torch.Tensor):
        iv_tensor = loaded_data
        dates = None
        print(f"Loaded data is a tensor")
    else:
        raise ValueError(
            f"Unexpected data type: {type(loaded_data)}. Expected torch.Tensor or dict."
        )

    print(f"IV tensor shape: {iv_tensor.shape}")
    print(f"Creating forecasting pairs with horizon: {forecast_horizon}")

    # Define time shift based on forecast horizon from config
    time_shift_map = {"1_day": 1, "1_week": 7, "1_month": 22}

    if forecast_horizon not in time_shift_map:
        raise ValueError(
            f"Unsupported forecast horizon: {forecast_horizon}. Options: {list(time_shift_map.keys())}"
        )

    time_shift = time_shift_map[forecast_horizon]

    # Create time-shifted pairs for forecasting
    total_samples = iv_tensor.shape[0]
    valid_samples = total_samples - time_shift

    if valid_samples <= 0:
        raise ValueError(
            f"Not enough data for time shift {time_shift}. Need at least {time_shift + 1} samples, got {total_samples}"
        )

    print(f"Creating {valid_samples} forecasting pairs:")
    print(f"  - Time shift: {time_shift} steps ({forecast_horizon})")
    print(f"  - Original samples: {total_samples}")
    print(f"  - Valid pairs: {valid_samples}")

    # Create X (current) and y (future) pairs
    X = iv_tensor[:-time_shift].clone()
    y = iv_tensor[time_shift:].clone()

    print(f"\nForecasting pair shapes:")
    print(f"X (current IV): {X.shape}")
    print(f"y (future IV): {y.shape}")

    return X, y


def train_val_test_split_tensor(
    X, y, test_ratio=0.3, val_ratio=0.2, seed=42, method="random"
):
    """
    Split tensor data for train/val/test with different methods

    Args:
        X, y: Input and target tensors
        test_ratio: Fraction for test set
        val_ratio: Fraction for validation set (from remaining after test)
        seed: Random seed for reproducibility
        method: "random" or "temporal" splitting strategy

    Returns:
        train_idx, val_idx, test_idx: Index arrays for each split
    """
    N = len(X)

    if method == "random":
        # Original random shuffling approach
        indices = list(range(N))
        random.seed(seed)
        random.shuffle(indices)

        test_size = int(N * test_ratio)
        val_size = int((N - test_size) * val_ratio)

        test_idx = indices[:test_size]
        val_idx = indices[test_size : test_size + val_size]
        train_idx = indices[test_size + val_size :]

    elif method == "temporal":
        # Chronological splitting: train on oldest, test on newest
        test_size = int(N * test_ratio)
        val_size = int((N - test_size) * val_ratio)

        # Sequential order: oldest → newest
        train_idx = list(range(0, N - test_size - val_size))  # Oldest data
        val_idx = list(range(N - test_size - val_size, N - test_size))  # Middle period
        test_idx = list(range(N - test_size, N))  # Newest data

    else:
        raise ValueError(f"Unknown split method: {method}. Use 'random' or 'temporal'")

    return train_idx, val_idx, test_idx


def log_message(message, log_file_path=None):
    """Helper function to print and log messages"""
    print(message)
    if log_file_path:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")


def excel_to_date(excel_date):
    """Convert Excel date number to readable date string"""
    from datetime import datetime, timedelta

    return (datetime(1900, 1, 1) + timedelta(days=excel_date - 2)).strftime("%Y-%m-%d")


def get_split_date_ranges(indices_path, original_data_path):
    """Extract actual date ranges from saved split indices and original data"""
    try:
        # Load split indices
        indices_dict = torch.load(indices_path)
        train_idx = indices_dict["train_idx"]
        val_idx = indices_dict["val_idx"]
        test_idx = indices_dict["test_idx"]

        # Load original data with dates
        loaded_data = torch.load(original_data_path)
        dates = (
            loaded_data.get("dates", None) if isinstance(loaded_data, dict) else None
        )

        if dates is None:
            return None

        # Get date ranges for each split
        train_dates = [
            excel_to_date(dates[i]) for i in [min(train_idx), max(train_idx)]
        ]
        val_dates = [excel_to_date(dates[i]) for i in [min(val_idx), max(val_idx)]]
        test_dates = [excel_to_date(dates[i]) for i in [min(test_idx), max(test_idx)]]

        return {
            "train": f"{train_dates[0]} to {train_dates[1]}",
            "val": f"{val_dates[0]} to {val_dates[1]}",
            "test": f"{test_dates[0]} to {test_dates[1]}",
        }
    except Exception as e:
        print(f"Warning: Could not extract date ranges: {e}")
        return None


def prepend_log_entry(
    config,
    split_time,
    output_files,
    log_file_path,
    date_ranges=None,
    X=None,
    y=None,
    train_idx=None,
    val_idx=None,
    test_idx=None,
    total_memory_mb=None,
):
    """Prepend complete operation summary followed by process details"""
    now = datetime.datetime.now()
    time_str = now.strftime("%Y-%m-%d %H:%M:%S")
    date_str = now.strftime("%Y%m%d")

    # Get split configuration for logging
    split_config = config["data_split"]
    target_config = config["target"]
    iv_config = config["iv_surface"]

    # Create detailed file list
    files_summary = "\n".join(
        [f"  - {os.path.basename(path)}: {path}" for path in output_files]
    )

    # Essential config only (not full config file)
    essential_config = (
        f"iv_surface:\n"
        f"  csv_path: \"{iv_config.get('csv_path', 'N/A')}\"\n"
        f"  x_path: \"{iv_config.get('x_path', 'N/A')}\"\n"
    )

    # Add tensor shapes and split details
    tensor_info = ""
    if X is not None and y is not None:
        tensor_info = (
            f"X (current IV): {X.shape}\n"
            f"y (future IV): {y.shape}\n"
            f"Data: X{list(X.shape)}, y{list(y.shape)} - {X.shape[0]} IV pairs\n"
        )

    # Add split statistics
    split_stats = ""
    if (
        train_idx is not None
        and val_idx is not None
        and test_idx is not None
        and X is not None
    ):
        total_samples = len(X)
        if date_ranges:
            split_stats = (
                f"Train: {len(train_idx):4d} pairs ({len(train_idx)/total_samples*100:4.1f}%) | {date_ranges['train']}\n"
                f"Val:   {len(val_idx):4d} pairs ({len(val_idx)/total_samples*100:4.1f}%) | {date_ranges['val']}\n"
                f"Test:  {len(test_idx):4d} pairs ({len(test_idx)/total_samples*100:4.1f}%) | {date_ranges['test']}\n"
            )
        else:
            split_stats = (
                f"Train: {len(train_idx):4d} pairs ({len(train_idx)/total_samples*100:4.1f}%)\n"
                f"Val:   {len(val_idx):4d} pairs ({len(val_idx)/total_samples*100:4.1f}%)\n"
                f"Test:  {len(test_idx):4d} pairs ({len(test_idx)/total_samples*100:4.1f}%)\n"
            )

    # Add completion summary
    completion_summary = ""
    if total_memory_mb is not None and output_files is not None:
        completion_summary = f"✅ Split completed | {split_time:.2f}s | {total_memory_mb:.1f}MB | {len(output_files)} files\n"

    # COMPLETE OPERATION SUMMARY at top
    operation_summary = (
        f"Data Split Operation\n"
        f"Time step: {date_str}\n"
        f"Split time (seconds): {split_time:.2f}\n"
        f"Timestamp: {time_str}\n"
        f"Split method: {split_config.get('split_method', 'random')}\n"
        f"Forecast horizon: {target_config.get('forecast_horizon', 'N/A')}\n"
        f"Test ratio: {split_config.get('test_ratio', 'N/A')}\n"
        f"Val ratio: {split_config.get('val_ratio', 'N/A')}\n"
        f"Random seed: {split_config.get('seed', 'N/A')}\n"
        f"Output files:\n{files_summary}\n"
        f"Config used:\n{essential_config}"
        f"{tensor_info}"
        f"{split_stats}"
        f"{completion_summary}" + "_" * 72 + "\n"
    )

    # Read existing content if file exists
    old_content = ""
    if os.path.exists(log_file_path):
        with open(log_file_path, "r", encoding="utf-8") as f:
            old_content = f.read()

    # Write: Complete Operation Summary + Old Content (which contains process details)
    with open(log_file_path, "w", encoding="utf-8") as f:
        f.write(operation_summary + old_content)


def split_data_from_config(config_path):
    """Load IV surface data and perform train/val/test split for IV forecasting task"""
    start_time = time.time()

    # Setup logging
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_file_path = os.path.join(script_dir, "data_split_logger.log")

    # Load configuration
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Extract split configuration
    split_config = config["data_split"]
    target_config = config["target"]

    # Get split method from config (default to random for backward compatibility)
    split_method = split_config.get("split_method", "random")

    log_message("IV SURFACE DATA SPLITTING", log_file_path)
    log_message(f"Split method: {split_method}", log_file_path)
    log_message(
        f"Forecast horizon: {target_config.get('forecast_horizon', '1_month')}",
        log_file_path,
    )

    # Load the tensor data using existing load function
    X, y = load_tensor_from_config(config_path)

    # Add forecasting pair shapes to log
    log_message(f"Forecasting pair shapes:", log_file_path)
    log_message(f"X (current IV): {X.shape}", log_file_path)
    log_message(f"y (future IV): {y.shape}", log_file_path)

    log_message(
        f"Data: X{list(X.shape)}, y{list(y.shape)} - {X.shape[0]} IV pairs",
        log_file_path,
    )

    # Perform split using config parameters with method selection
    train_idx, val_idx, test_idx = train_val_test_split_tensor(
        X,
        y,
        test_ratio=split_config["test_ratio"],
        val_ratio=split_config["val_ratio"],
        seed=split_config["seed"],
        method=split_method,  # ← Added method parameter
    )

    # Create the actual splits
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Save splits according to config paths
    output_dir = split_config["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    # Track all output file paths for logging
    output_files = []

    # Save training data
    train_x_path = os.path.join(output_dir, split_config["train_x_path"])
    train_y_path = os.path.join(output_dir, split_config["train_y_path"])
    torch.save(X_train, train_x_path)
    torch.save(y_train, train_y_path)
    output_files.extend([train_x_path, train_y_path])

    # Save validation data
    val_x_path = os.path.join(output_dir, split_config["val_x_path"])
    val_y_path = os.path.join(output_dir, split_config["val_y_path"])
    torch.save(X_val, val_x_path)
    torch.save(y_val, val_y_path)
    output_files.extend([val_x_path, val_y_path])

    # Save test data
    test_x_path = os.path.join(output_dir, split_config["test_x_path"])
    test_y_path = os.path.join(output_dir, split_config["test_y_path"])
    torch.save(X_test, test_x_path)
    torch.save(y_test, test_y_path)
    output_files.extend([test_x_path, test_y_path])

    # Save indices if requested
    indices_path = None
    if split_config.get("save_indices", False):
        indices_dict = {
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
            "split_method": split_method,  # Save split method for reference
            "config": split_config,
            "target_info": target_config,
            "split_timestamp": datetime.datetime.now().isoformat(),
            "total_samples": len(X),
            "original_tensor_shape": X.shape,
        }
        indices_path = os.path.join(output_dir, split_config["indices_path"])
        torch.save(indices_dict, indices_path)
        output_files.append(indices_path)

    # Extract date ranges from saved files
    date_ranges = None
    if indices_path:
        date_ranges = get_split_date_ranges(
            indices_path, config["iv_surface"]["x_path"]
        )

    # Print compact split statistics with date ranges
    total_samples = len(X)
    if date_ranges:
        log_message(
            f"Train: {len(train_idx):4d} pairs ({len(train_idx)/total_samples*100:4.1f}%) | {date_ranges['train']}",
            log_file_path,
        )
        log_message(
            f"Val:   {len(val_idx):4d} pairs ({len(val_idx)/total_samples*100:4.1f}%) | {date_ranges['val']}",
            log_file_path,
        )
        log_message(
            f"Test:  {len(test_idx):4d} pairs ({len(test_idx)/total_samples*100:4.1f}%) | {date_ranges['test']}",
            log_file_path,
        )
    else:
        log_message(
            f"Train: {len(train_idx):4d} pairs ({len(train_idx)/total_samples*100:4.1f}%)",
            log_file_path,
        )
        log_message(
            f"Val:   {len(val_idx):4d} pairs ({len(val_idx)/total_samples*100:4.1f}%)",
            log_file_path,
        )
        log_message(
            f"Test:  {len(test_idx):4d} pairs ({len(test_idx)/total_samples*100:4.1f}%)",
            log_file_path,
        )

    # Calculate timing and memory
    split_time = time.time() - start_time
    total_memory_mb = sum(
        [
            X_train.element_size() * X_train.nelement(),
            y_train.element_size() * y_train.nelement(),
            X_val.element_size() * X_val.nelement(),
            y_val.element_size() * y_val.nelement(),
            X_test.element_size() * X_test.nelement(),
            y_test.element_size() * y_test.nelement(),
        ]
    ) / (1024 * 1024)

    log_message(
        f"✅ Split completed | {split_time:.2f}s | {total_memory_mb:.1f}MB | {len(output_files)} files",
        log_file_path,
    )

    # Prepend summary log entry with all the details
    prepend_log_entry(
        config,
        split_time,
        output_files,
        log_file_path,
        date_ranges,
        X,
        y,
        train_idx,
        val_idx,
        test_idx,
        total_memory_mb,
    )

    return {
        "train": {"X": X_train, "y": y_train, "indices": train_idx},
        "val": {"X": X_val, "y": y_val, "indices": val_idx},
        "test": {"X": X_test, "y": y_test, "indices": test_idx},
        "config": config,
        "task_type": "iv_forecasting",
        "split_time": split_time,
        "total_samples": total_samples,
        "memory_usage_mb": total_memory_mb,
        "date_ranges": date_ranges,
        "split_method": split_method,
        "paths": {
            "train_x": train_x_path,
            "train_y": train_y_path,
            "val_x": val_x_path,
            "val_y": val_y_path,
            "test_x": test_x_path,
            "test_y": test_y_path,
        },
    }


if __name__ == "__main__":
    # Get config path from command line argument or auto-detect
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        # Try to find config.yaml in current directory or parent directories
        current_dir = os.path.dirname(os.path.abspath(__file__))
        possible_paths = [
            os.path.join(current_dir, "config.yaml"),
            os.path.join(current_dir, "..", "config.yaml"),
        ]

        config_path = None
        for path in possible_paths:
            if os.path.exists(path):
                config_path = path
                break

        if config_path is None:
            print("Error: No config.yaml found!")
            print("Usage: python split.py [path_to_config.yaml]")
            sys.exit(1)

    print(f"Using config file: {config_path}")
    data_splits = split_data_from_config(config_path)
    print(f"\n🎯 Split operation completed in {data_splits['split_time']:.2f} seconds")
    print(f"📋 Check 'data_split_logger.log' for detailed logs")
