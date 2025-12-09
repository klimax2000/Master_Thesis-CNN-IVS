import os
import yaml
import pandas as pd
import numpy as np
import time


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _temporal_split_indices(N, test_ratio, val_ratio):
    n_test = int(round(N * test_ratio))
    n_trainval = N - n_test
    n_val = int(round(n_trainval * val_ratio))
    n_train = N - n_test - n_val
    train_idx = np.arange(0, n_train, dtype=int)
    val_idx = np.arange(n_train, n_train + n_val, dtype=int)
    test_idx = np.arange(n_train + n_val, N, dtype=int)
    return train_idx, val_idx, test_idx


def log_df_split_operation(
    df_paths,
    output_files,
    config_path,
    elapsed_sec=None,
    log_file="data_splits_df_logger.log",
):
    from datetime import datetime

    now = datetime.now()
    time_str = now.strftime("%Y-%m-%d %H:%M:%S")
    date_str = now.strftime("%Y%m%d")
    op_time = f"{elapsed_sec:.2f}" if isinstance(elapsed_sec, (int, float)) else "0.00"

    header = "DataFrame Split Operation (matching tensor split)"
    lines = [
        header,
        f"Time step: {date_str}",
        f"Operation time (seconds): {op_time}",
        f"Timestamp: {time_str}",
        f"Source DataFrames:",
    ]
    for label, path in df_paths.items():
        lines.append(f"  - {label}: {path}")
    lines.append("Output files:")
    for item in output_files or []:
        label = item.get("label", "file")
        path = item.get("path", "")
        shape = item.get("shape")
        shape_str = f"{tuple(shape)}" if shape is not None else "n/a"
        lines.append(f"  - {label}: {path} | shape: {shape_str}")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_text = f.read()
    except Exception as e:
        cfg_text = f"(could not read config: {e})"

    lines += [
        "Config used:",
        cfg_text,
        "",
        "_" * 60,
        "",
    ]
    entry = "\n".join(lines)

    # Write to output_dir and har_df_dir if different
    output_dir = os.path.dirname(output_files[0]["path"])
    log_path = os.path.join(output_dir, log_file)
    old = ""
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            old = f.read()
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(entry + ("\n" if entry and not entry.endswith("\n") else "") + old)


def main():
    t0 = time.time()
    # Fixed config path - go up one level from Data folder to reach config.yaml
    config_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    )
    cfg = load_config(config_path)
    ds_cfg = cfg["data_split"]
    iv_cfg = cfg["iv_surface"]

    # Load DataFrames
    y_path = iv_cfg["y_target_df"]
    X_path = iv_cfg["X_features_df"]
    y_df = pd.read_pickle(y_path)
    X_df = pd.read_pickle(X_path)

    # Check that both DataFrames have the same number of rows
    if len(y_df) != len(X_df):
        raise ValueError(
            f"DataFrames have different lengths: y_df={len(y_df)}, X_df={len(X_df)}"
        )

    N = len(y_df)
    print(f"[Split_DF] Total observations: {N}")

    # Temporal split indices (same as tensor split)
    test_ratio = float(ds_cfg.get("test_ratio", 0.3))
    val_ratio = float(ds_cfg.get("val_ratio", 0.2))
    train_idx, val_idx, test_idx = _temporal_split_indices(N, test_ratio, val_ratio)

    print(
        f"[Split_DF] Train: {len(train_idx)} rows (indices {train_idx[0]}-{train_idx[-1]})"
    )
    print(f"[Split_DF] Val: {len(val_idx)} rows (indices {val_idx[0]}-{val_idx[-1]})")
    print(
        f"[Split_DF] Test: {len(test_idx)} rows (indices {test_idx[0]}-{test_idx[-1]})"
    )

    # Split DataFrames using iloc for index-based selection
    y_train = y_df.iloc[train_idx]
    y_val = y_df.iloc[val_idx]
    y_test = y_df.iloc[test_idx]
    X_train = X_df.iloc[train_idx]
    X_val = X_df.iloc[val_idx]
    X_test = X_df.iloc[test_idx]

    # Save splits using the exact filenames from config.yaml
    output_dir = ds_cfg["har_df_dir"]
    os.makedirs(output_dir, exist_ok=True)

    files_to_save = [
        ("X_train", os.path.join(output_dir, ds_cfg["har_df_train_x_name"]), X_train),
        ("X_val", os.path.join(output_dir, ds_cfg["har_df_val_x_name"]), X_val),
        ("X_test", os.path.join(output_dir, ds_cfg["har_df_test_x_name"]), X_test),
        ("y_train", os.path.join(output_dir, ds_cfg["har_df_train_y_name"]), y_train),
        ("y_val", os.path.join(output_dir, ds_cfg["har_df_val_y_name"]), y_val),
        ("y_test", os.path.join(output_dir, ds_cfg["har_df_test_y_name"]), y_test),
    ]

    output_meta = []
    for label, path, df in files_to_save:
        df.to_pickle(path)
        output_meta.append({"label": label, "path": path, "shape": df.shape})
        print(f"[Split_DF] Saved {label}: {path} | shape: {df.shape}")

    # Log operation
    log_df_split_operation(
        df_paths={"y_target_df": y_path, "X_features_df": X_path},
        output_files=output_meta,
        config_path=config_path,
        elapsed_sec=time.time() - t0,
    )

    print(f"[Split_DF] Done in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
