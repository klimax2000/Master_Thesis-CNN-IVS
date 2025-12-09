import os
import torch
import numpy as np
import pandas as pd
import yaml
from datetime import datetime
import time
from typing import Tuple, Dict, List


def tensor_to_har_df(tensor, dates, deltas, maturities):
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu().numpy()
    # tensor shape expected: [N, C=1, D, M]
    N, C, D, M = tensor.shape
    assert C == 1, f"Expected single channel, got C={C}"

    # ADD THIS LINE:
    print(
        f"[tensor_to_har_df] N={N}, len(dates)={len(dates)}, len(deltas)={len(deltas)}, len(maturities)={len(maturities)}"
    )

    records = []
    for i, date in enumerate(dates):
        for j, delta in enumerate(deltas):
            for k, mat in enumerate(maturities):
                iv = float(tensor[i, 0, j, k])
                records.append(
                    {
                        "date": int(date),
                        "delta": float(delta),
                        "maturity": float(mat),
                        "iv": iv,
                    }
                )
    df = pd.DataFrame(records)
    df.set_index(["date", "delta", "maturity"], inplace=True)
    return df.sort_index()


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def safe_torch_load(path):
    """
    Load .pt robustly:
    - First try safe mode (PyTorch default in newer versions may be restricted).
    - Fallback to full unpickling for legacy files to migrate them.
    """
    try:
        # Try default (safe) load
        return torch.load(path)
    except Exception:
        # Fallback: allow full pickle (weights_only must be False)
        return torch.load(path, weights_only=False)


def get_iv_surface_axes(iv_cfg, tensor_shape, tensor_blob=None):
    # Prefer saved axes if present
    if (
        tensor_blob is not None
        and "delta_axis" in tensor_blob
        and "maturity_axis" in tensor_blob
    ):
        deltas = np.asarray(tensor_blob["delta_axis"], dtype=float).reshape(-1)
        maturities = np.asarray(tensor_blob["maturity_axis"], dtype=float).reshape(-1)
        return deltas, maturities
    # Fallback: reconstruct (legacy tensors without axes)
    n_delta = tensor_shape[2]
    n_maturity = tensor_shape[3]
    deltas = np.linspace(iv_cfg["delta_range"][0], iv_cfg["delta_range"][1], n_delta)
    maturities = np.linspace(iv_cfg["min_days"], iv_cfg["max_days"], n_maturity)
    return deltas, maturities


def log_tensor_to_df_operation(
    tensor_path,
    har_df_dir,
    output_files,
    config_path,
    log_file="data_splits_tensor_to_df_logger.log",
    elapsed_sec=None,
    new_tensors_created=False,
):
    """
    Write exactly like before into:
      <Data>\data_splits_tensor_to_df_logger.log
    Also mirrors into har_df_dir (if different).
    """
    from datetime import datetime

    # Legacy location (same dir as tensor)
    legacy_dir = os.path.dirname(os.path.abspath(tensor_path))
    legacy_log_path = os.path.join(legacy_dir, log_file)

    # Mirror location (optional)
    os.makedirs(har_df_dir, exist_ok=True)
    mirror_log_path = os.path.join(har_df_dir, log_file)

    now = datetime.now()
    time_str = now.strftime("%Y-%m-%d %H:%M:%S")
    date_str = now.strftime("%Y%m%d")
    op_time = f"{elapsed_sec:.2f}" if isinstance(elapsed_sec, (int, float)) else "0.00"

    header = "Tensor → DataFrame Operation (for linear models like HAR)"
    info_line = (
        "New tensors were created and translated into DataFrames for linear models."
        if new_tensors_created
        else "No new tensors were created. Existing tensor was translated into DataFrames for linear models."
    )

    lines = [
        header,
        f"Time step: {date_str}",
        f"Operation time (seconds): {op_time}",
        f"Timestamp: {time_str}",
        f"Tensor source: {tensor_path}",
        f"Target DataFrame directory: {har_df_dir}",
        info_line,
        "Output files:",
    ]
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

    def _prepend(path: str, content: str):
        old = ""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                old = f.read()
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                content + ("\n" if content and not content.endswith("\n") else "") + old
            )

    # Write to legacy file (as before) and mirror
    _prepend(legacy_log_path, entry)
    if os.path.normcase(mirror_log_path) != os.path.normcase(legacy_log_path):
        _prepend(mirror_log_path, entry)


def migrate_axes_to_lists(pt_path):
    blob = torch.load(
        pt_path, weights_only=False
    )  # trust your own file for one-time migration
    changed = False
    for key in ("delta_axis", "maturity_axis"):
        if key in blob and not isinstance(blob[key], list):
            val = blob[key]
            if hasattr(val, "tolist"):
                blob[key] = val.tolist()
            else:
                blob[key] = list(val)
            changed = True
    if changed:
        torch.save(blob, pt_path)
        print(f"Migrated axes to lists in: {pt_path}")
    else:
        print(f"No migration needed: {pt_path}")


def _temporal_split_indices(
    N: int, test_ratio: float, val_ratio: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Temporal split: train (first), val (middle), test (last)."""
    n_test = int(round(N * test_ratio))
    n_trainval = N - n_test
    n_val = int(round(n_trainval * val_ratio))
    n_train = N - n_test - n_val
    train_idx = np.arange(0, n_train, dtype=int)
    val_idx = np.arange(n_train, n_train + n_val, dtype=int)
    test_idx = np.arange(n_train + n_val, N, dtype=int)
    return train_idx, val_idx, test_idx


def _maybe_load_split_indices(
    ds_cfg: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Try to load saved indices if present; return None if not available."""
    try:
        out_dir = ds_cfg["output_dir"]
        idx_name = ds_cfg.get("indices_path", "split_indices.pt")
        path = os.path.join(out_dir, idx_name)
        if os.path.exists(path):
            pack = safe_torch_load(path)
            tr = np.asarray(pack.get("train_idx"))
            va = np.asarray(pack.get("val_idx"))
            te = np.asarray(pack.get("test_idx"))
            if tr.size and va.size and te.size:
                return tr, va, te
    except Exception:
        pass
    return None


def _maybe_save_split_indices(ds_cfg: dict, train_idx, val_idx, test_idx):
    try:
        if not ds_cfg.get("save_indices", False):
            return
        out_dir = ds_cfg["output_dir"]
        os.makedirs(out_dir, exist_ok=True)
        idx_name = ds_cfg.get("indices_path", "split_indices.pt")
        path = os.path.join(out_dir, idx_name)
        torch.save(
            {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx},
            path,
        )
    except Exception:
        pass


def _slice_tensor_blob(blob: dict, rows: np.ndarray) -> dict:
    """Return a shallow blob with sliced tensor and matching dates."""
    t = blob["tensor"]
    d = np.asarray(blob["dates"])
    sliced = {
        "tensor": t[rows],
        "dates": d[rows].tolist(),
    }
    # keep axes if present
    if "delta_axis" in blob:
        sliced["delta_axis"] = blob["delta_axis"]
    if "maturity_axis" in blob:
        sliced["maturity_axis"] = blob["maturity_axis"]
    return sliced


def _df_from_blob(blob: dict) -> pd.DataFrame:
    tensor = blob["tensor"]
    dates = blob["dates"]
    deltas = np.asarray(blob.get("delta_axis"), dtype=float).reshape(-1)
    maturities = np.asarray(blob.get("maturity_axis"), dtype=float).reshape(-1)
    return tensor_to_har_df(tensor, dates, deltas, maturities)


def main():
    t0 = time.time()
    cfg = load_config("config.yaml")
    iv_cfg = cfg["iv_surface"]
    ds_cfg = cfg["data_split"]
    tgt_cfg = cfg.get("target", {})

    # Load main tensor (X)
    pt_path = iv_cfg.get("output_path", iv_cfg.get("x_path"))
    blob_x = safe_torch_load(pt_path)
    tensor_x = blob_x["tensor"]  # [N, 1, D, M]
    dates_x = np.asarray(blob_x["dates"]).reshape(-1)
    deltas, maturities = get_iv_surface_axes(
        iv_cfg, tensor_x.shape, blob_x
    )  # corrected axes
    N = tensor_x.shape[0]

    # Ensure axes are lists for compatibility
    blob_x["delta_axis"] = list(np.asarray(deltas, float))
    blob_x["maturity_axis"] = list(np.asarray(maturities, float))

    # Try to load Y (optional)
    y_pt = tgt_cfg.get("y_path")
    blob_y = None
    if y_pt and os.path.exists(y_pt):
        try:
            blob_y = safe_torch_load(y_pt)
        except Exception:
            blob_y = None

    # Indices: prefer saved, else compute temporal
    loaded = _maybe_load_split_indices(ds_cfg)
    if loaded is not None:
        train_idx, val_idx, test_idx = loaded
    else:
        train_idx, val_idx, test_idx = _temporal_split_indices(
            N, float(ds_cfg.get("test_ratio", 0.3)), float(ds_cfg.get("val_ratio", 0.2))
        )
        _maybe_save_split_indices(ds_cfg, train_idx, val_idx, test_idx)

    # Slice blobs per split
    train_blob_x = _slice_tensor_blob(blob_x, train_idx)
    val_blob_x = _slice_tensor_blob(blob_x, val_idx)
    test_blob_x = _slice_tensor_blob(blob_x, test_idx)

    if blob_y is not None and "tensor" in blob_y and blob_y["tensor"].shape[0] == N:
        # carry over axes from X to Y if missing
        if "delta_axis" not in blob_y:
            blob_y["delta_axis"] = blob_x["delta_axis"]
        if "maturity_axis" not in blob_y:
            blob_y["maturity_axis"] = blob_x["maturity_axis"]
        train_blob_y = _slice_tensor_blob(blob_y, train_idx)
        val_blob_y = _slice_tensor_blob(blob_y, val_idx)
        test_blob_y = _slice_tensor_blob(blob_y, test_idx)
    else:
        # Fallback: use X also for Y (keeps pipeline running)
        train_blob_y = train_blob_x
        val_blob_y = val_blob_x
        test_blob_y = test_blob_x

    # Build DataFrames (HAR-style: MultiIndex date, delta, maturity -> iv)
    X_train_df = _df_from_blob(train_blob_x)
    X_val_df = _df_from_blob(val_blob_x)
    X_test_df = _df_from_blob(test_blob_x)

    y_train_df = _df_from_blob(train_blob_y)
    y_val_df = _df_from_blob(val_blob_y)
    y_test_df = _df_from_blob(test_blob_y)

    # Save
    har_dir = ds_cfg["har_df_dir"]
    os.makedirs(har_dir, exist_ok=True)

    def _p(name: str) -> str:
        return os.path.join(har_dir, name)

    files_to_save = [
        (
            "X_train_df",
            _p(ds_cfg.get("har_df_train_x_name", "X_train_df.pkl")),
            X_train_df,
        ),
        ("X_val_df", _p(ds_cfg.get("har_df_val_x_name", "X_val_df.pkl")), X_val_df),
        ("X_test_df", _p(ds_cfg.get("har_df_test_x_name", "X_test_df.pkl")), X_test_df),
        (
            "y_train_df",
            _p(ds_cfg.get("har_df_train_y_name", "y_train_df.pkl")),
            y_train_df,
        ),
        ("y_val_df", _p(ds_cfg.get("har_df_val_y_name", "y_val_df.pkl")), y_val_df),
        ("y_test_df", _p(ds_cfg.get("har_df_test_y_name", "y_test_df.pkl")), y_test_df),
    ]

    output_meta: List[Dict] = []
    for label, path, df in files_to_save:
        df.to_pickle(path)
        output_meta.append({"label": label, "path": path, "shape": df.shape})

    # Log
    elapsed = time.time() - t0
    log_tensor_to_df_operation(
        tensor_path=pt_path,
        har_df_dir=har_dir,
        output_files=output_meta,
        config_path="config.yaml",
        elapsed_sec=elapsed,
        new_tensors_created=False,  # we translated existing tensors
    )

    # Console summary
    print(f"[tensor_to_df] Done in {elapsed:.2f}s")
    for m in output_meta:
        print(f"  {m['label']}: {m['path']} | shape: {m['shape']}")


if __name__ == "__main__":
    # Optional one-time migration for legacy files:
    # migrate_axes_to_lists(r"C:\Users\vince\Desktop\Lernumgebung\UR\Masterarbeit\Data\v17_iv_tensor.pt")
    main()
