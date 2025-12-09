#!/usr/bin/env python3

from __future__ import annotations

"""
Rolling window training/evaluation orchestrator driven by config.yaml.

Functions:
- create_rolling_windows(data_len, window_size, step_size, horizon, dates=None)
- train_model_on_window(model_type, window_data, config)
- evaluate_predictions(y_true, y_pred)  # uses same formulas as train2.py/test2.py
- log_metrics_for_window(window_idx, metrics)
- run_moving_window_experiment(model_type, data, config)

Models:
- cnn, cnn2: 2D CNNs (from cnn.py, cnn2.py), trained from scratch per window
- har_ols: HARSurfaceTorch(use_ols=True)
- har_gd: HARSurfaceTorch(use_ols=False)  # numerical (Adam)

Outputs:
- Results/models_moving_window/<timestamp>/
  - metrics_per_window.csv
  - metrics_plot.png
  - window_{k}_{model}.pth / .pt (per-window artifacts)
  - config_snapshot.yaml
- Results/models/moving_window_train_test.log

Metrics:
- R²: 1 - SSE/SST on flattened tensors (same as calculate_tensor_r2_torch)
- QLIKE: mean(ratio - log(ratio) - 1) with clamping (same as calculate_tensor_qlike)
- MSE, MAE: mean over flattened tensors
"""

import os
import sys
import json
import yaml
import logging
import time
import datetime as dt
from typing import Any, Dict, List, Tuple, Optional, Union

import random
import numpy as np
import torch

from _paths import ROOT, OUTPUT_DIR, RESULTS_DIR, LOGS_DIR, CKPT_DIR, resolve_rel


def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


try:
    import pandas as pd
except Exception:
    pd = None

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Local models
from cnn import CNN
from cnn2 import CNN2
from HAR import HARSurfaceTorch

# Move EarlyStopping class here (before it's used)
import math


class EarlyStopping:
    """Early stopping to prevent overfitting - same as train2.py"""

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
            if self.restore_best_weights:
                self.best_state = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
            return False  # do not stop
        else:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights and self.best_state is not None:
                    model.load_state_dict(self.best_state)
                return True  # stop
            return False


# ---------------------------
# Paths and logging
# ---------------------------

DEFAULT_RESULTS_DIR = os.path.join("Results", "models_moving_window")
DEFAULT_LOG_DIR = os.path.join("Results", "models_moving_window")
DEFAULT_LOG_FILE = "moving_window_train_test.log"


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _now_timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _setup_logger(log_dir: str, log_file: str) -> logging.Logger:
    _ensure_dir(log_dir)
    logger = logging.getLogger("moving_window")
    logger.setLevel(logging.INFO)
    # Always reset handlers to avoid stale destinations across runs
    if logger.handlers:
        for h in list(logger.handlers):
            try:
                h.flush()
            except Exception:
                pass
            try:
                h.close()
            except Exception:
                pass
            logger.removeHandler(h)
    fh = logging.FileHandler(
        os.path.join(log_dir, log_file), mode="a", encoding="utf-8"
    )
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def load_config_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def _get_conf(cfg: Dict[str, Any], key: str, default: Any) -> Any:
    return cfg.get(key, default)


# ---------------------------
# Windowing
# ---------------------------


def create_rolling_windows(
    data_len: int,
    window_size: int,
    step_size: int,
    horizon: int,
    dates: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Create rolling windows over a time axis of length data_len.

    Train window = [i - window_size + 1, i]
    Forecast horizon = (i+1 ... i+horizon)
    Step by step_size.

    If 'dates' is provided (list-like of len=data_len), start/end markers use those.
    """
    n = int(data_len)
    if n <= 0:
        raise ValueError("data_len must be positive.")
    if dates is not None and len(dates) != n:
        raise ValueError("dates length must match data_len.")

    windows: List[Dict[str, Any]] = []
    i = window_size - 1
    while True:
        train_start = i - window_size + 1
        train_end = i
        fore_start = i + 1
        fore_end = i + horizon
        if fore_end >= n:
            break

        if dates is None:
            tr_start_dt = train_start
            tr_end_dt = train_end
            fo_start_dt = fore_start
            fo_end_dt = fore_end
        else:
            tr_start_dt = dates[train_start]
            tr_end_dt = dates[train_end]
            fo_start_dt = dates[fore_start]
            fo_end_dt = dates[fore_end]

        windows.append(
            {
                "train_slice": slice(train_start, train_end + 1),  # inclusive end
                "forecast_slice": slice(fore_start, fore_end + 1),  # inclusive end
                "train_start": tr_start_dt,
                "train_end": tr_end_dt,
                "fore_start": fo_start_dt,
                "fore_end": fo_end_dt,
                "i_end": i,
            }
        )
        i += step_size

    return windows


# ---------------------------
# Metrics (exact formulas as in train2.py/test2.py)
# ---------------------------


def _flatten_torch(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(-1)


def _tensor_r2(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    y_true_flat = _flatten_torch(y_true)
    y_pred_flat = _flatten_torch(y_pred)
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


def _tensor_qlike(
    y_true: torch.Tensor, y_pred: torch.Tensor, epsilon: float = 1e-8
) -> float:
    y_true = torch.clamp(y_true, min=epsilon)
    y_pred = torch.clamp(y_pred, min=epsilon)
    ratio = y_true / y_pred
    qlike = ratio - torch.log(ratio) - 1
    return torch.mean(qlike).item()


def _tensor_mse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    return torch.mean((y_true - y_pred) ** 2).item()


def _tensor_mae(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    return torch.mean(torch.abs(y_true - y_pred)).item()


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Metrics on flattened tensors, identical formulas to train2.py/test2.py.
    """
    yt = torch.tensor(y_true).float()
    yp = torch.tensor(y_pred).float()
    return {
        "R2": _tensor_r2(yt, yp),
        "QLIKE": _tensor_qlike(yt, yp),
        "MSE": _tensor_mse(yt, yp),
        "MAE": _tensor_mae(yt, yp),
    }


# ---------------------------
# Data loading helpers
# ---------------------------


def _load_full_sequence_tensor_from_config(cfg: Dict[str, Any]) -> torch.Tensor:
    """
    Load full time-series tensor [T, 1, H, W] for CNN/CNN2.
    Tries iv_surface.output_path (or x_path). Falls back to concatenating X_train/val/test.
    Accepts tensors, numpy arrays, dicts with common keys, or sequences of frames.
    """
    iv_cfg = cfg.get("iv_surface", {})
    cand_paths = []
    if iv_cfg.get("output_path"):
        cand_paths.append(iv_cfg["output_path"])
    if iv_cfg.get("x_path"):
        cand_paths.append(iv_cfg["x_path"])

    last_error = None
    for p in cand_paths:
        if not p or not os.path.exists(p):
            continue
        try:
            try:
                obj = torch.load(p, map_location="cpu")
            except TypeError:
                obj = torch.load(p, map_location="cpu")
        except Exception as e:
            last_error = e
            continue

        # Normalize to torch.Tensor
        t = None
        if isinstance(obj, torch.Tensor):
            t = obj
        elif isinstance(obj, np.ndarray):
            t = torch.from_numpy(obj)
        elif isinstance(obj, (list, tuple)):
            if len(obj) > 0 and isinstance(obj[0], (torch.Tensor, np.ndarray)):
                frames = [torch.as_tensor(x) for x in obj]
                t = torch.stack(frames, dim=0)
        elif isinstance(obj, dict):
            for key in ("tensor", "T", "X", "x", "data", "iv", "iv_tensor", "sequence"):
                if key in obj:
                    val = obj[key]
                    if isinstance(val, (torch.Tensor, np.ndarray)):
                        t = torch.as_tensor(val)
                        break
                    if isinstance(val, (list, tuple)) and len(val) > 0:
                        frames = [torch.as_tensor(x) for x in val]
                        t = torch.stack(frames, dim=0)
                        break

        if t is None:
            last_error = ValueError(f"Unsupported content in {p}")
            continue

        # Ensure shape [T,1,H,W]
        if t.ndim == 3:  # [T,H,W]
            t = t.unsqueeze(1)
        elif t.ndim == 4:
            # If [N,C,H,W] and C!=1, collapse channels into time
            if t.shape[1] != 1:
                t = t.reshape(t.shape[0] * t.shape[1], 1, t.shape[2], t.shape[3])
        else:
            last_error = ValueError(
                f"Expected 3D/4D array in {p}, got {tuple(t.shape)}"
            )
            continue

        return t.float()

    # Fallback: concatenate pre-split tensors (X_train, X_val, X_test)
    split = cfg.get("data_split", {})
    out_dir = split.get("output_dir", "")
    x_train = os.path.join(out_dir, split.get("train_x_path", "X_train2.pt"))
    x_val = os.path.join(out_dir, split.get("val_x_path", "X_val2.pt"))
    x_test = os.path.join(out_dir, split.get("test_x_path", "X_test2.pt"))

    parts = []
    for p in (x_train, x_val, x_test):
        if os.path.exists(p):
            parts.append(torch.load(p, map_location="cpu"))

    if not parts:
        raise FileNotFoundError(
            f"Could not load full sequence tensor. Tried iv_surface paths {cand_paths} (last_error={last_error}) "
            f"and no split tensors found at: {x_train}, {x_val}, {x_test}"
        )

    t = torch.cat(parts, dim=0).float()
    if t.ndim == 3:
        t = t.unsqueeze(1)
    if t.ndim != 4:
        raise ValueError(
            f"Expected concatenated tensor of shape [T,1,H,W], got {tuple(t.shape)}"
        )
    return t


def _load_full_har_df_from_config(cfg: Dict[str, Any]) -> "pd.DataFrame":
    """
    Concatenate HAR DataFrames for a continuous date series: X_train_df, X_val_df, X_test_df.
    """
    if pd is None:
        raise RuntimeError("pandas is required for HAR rolling windows.")
    split = cfg.get("data_split", {})
    base = split.get("har_df_dir", "")
    names = [
        split.get("har_df_train_x_name", "X_train2_df.pkl"),
        split.get("har_df_val_x_name", "X_val2_df.pkl"),
        split.get("har_df_test_x_name", "X_test2_df.pkl"),
    ]
    dfs = []
    for nm in names:
        p = os.path.join(base, nm)
        if not os.path.exists(p):
            continue
        dfs.append(pd.read_pickle(p))
    if not dfs:
        raise FileNotFoundError(
            "HAR DataFrames not found. Ensure data_split.har_df_* files exist."
        )
    df = pd.concat(dfs, axis=0).sort_values(
        by=[c for c in ["date", "delta", "maturity"] if c in dfs[0].columns]
    )
    # Ensure proper MultiIndex and 'iv' column consistent with HARSurfaceTorch
    har_tmp = HARSurfaceTorch()
    df = har_tmp._ensure_iv_df(df)
    return df


def _infer_data_for_model(cfg: Dict[str, Any], model_type: str):
    mt = model_type.strip().lower()
    if mt in ("cnn", "cnn2"):
        tensor = _load_full_sequence_tensor_from_config(cfg)  # torch.Tensor [T,1,H,W]
        return tensor
    if mt in ("har_ols", "har_gd", "har"):
        df = _load_full_har_df_from_config(
            cfg
        )  # DataFrame with MultiIndex (date, delta, maturity)
        return df
    raise ValueError(f"Unknown model_type '{model_type}'")


# ---------------------------
# CNN training per window (2D)
# ---------------------------


def _initialize_weights(
    model: nn.Module, init_type: str = "kaiming_uniform", gain: float = 1.0
):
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


def _train_cnn_2d_on_window(
    model: nn.Module,
    train_inputs: torch.Tensor,  # [N,1,H,W]
    train_targets: torch.Tensor,  # [N,1,H,W]
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    train_cfg = cfg.get("training", {})
    epochs = int(train_cfg.get("epochs", 100))
    batch_size = int(train_cfg.get("batch_size", 32))
    learning_rate = float(train_cfg.get("learning_rate", 1e-3))
    gradient_clip_value = train_cfg.get("gradient_clip_value", None)
    loss_name = str(train_cfg.get("loss_function", "mse")).lower()
    mape_eps = float(train_cfg.get("mape_epsilon", 1e-8))

    # Early stopping parameters from config (same as train2.py)
    patience = int(train_cfg.get("patience", 15))
    min_delta = float(train_cfg.get("min_delta", 0.0001))
    val_ratio = float(train_cfg.get("val_ratio", 0.2))  # 20% for validation

    # Learning rate scheduler parameters (same as train2.py)
    use_scheduler = bool(train_cfg.get("use_scheduler", False))
    scheduler_type = str(train_cfg.get("scheduler_type", "StepLR")).lower()
    scheduler_params = train_cfg.get("scheduler_params", {})

    class MAPELoss(nn.Module):
        def __init__(self, epsilon=1e-8):
            super().__init__()
            self.eps = epsilon

        def forward(self, y_pred, y_true):
            y_pred = y_pred.float()
            y_true = y_true.float()
            eps_t = torch.tensor(self.eps, device=y_true.device, dtype=y_true.dtype)
            denom = torch.clamp(torch.abs(y_true) + eps_t, min=self.eps)
            return torch.mean(torch.abs(y_true - y_pred) / denom) * 100

    if loss_name == "mae":
        criterion = nn.L1Loss()
    elif loss_name == "mape":
        criterion = MAPELoss(epsilon=mape_eps)
    else:
        criterion = nn.MSELoss()

    # Split window data into train/val (80/20 split by default)
    n_samples = len(train_inputs)
    val_size = int(n_samples * val_ratio)
    train_size = n_samples - val_size

    # Check minimum samples for meaningful split
    if train_size < 5 or val_size < 2:
        raise ValueError(
            f"Training window too small ({n_samples} samples). Need at least 8 samples for 80/20 split."
        )

    # Keep chronological order: train=[0:train_size], val=[train_size:]
    X_train_split = train_inputs[:train_size]
    y_train_split = train_targets[:train_size]
    X_val_split = train_inputs[train_size:]
    y_val_split = train_targets[train_size:]

    # Create data loaders
    train_ds = TensorDataset(X_train_split, y_train_split)
    val_ds = TensorDataset(X_val_split, y_val_split)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Optimizer
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Learning rate scheduler (same as train2.py)
    scheduler = None
    if use_scheduler:
        if scheduler_type == "steplr":
            step_size = int(scheduler_params.get("step_size", 30))
            gamma = float(scheduler_params.get("gamma", 0.1))
            scheduler = torch.optim.lr_scheduler.StepLR(
                opt, step_size=step_size, gamma=gamma
            )
        elif scheduler_type == "exponentiallr":
            gamma = float(scheduler_params.get("gamma", 0.95))
            scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
        elif scheduler_type == "cosineannealinglr":
            T_max = int(scheduler_params.get("T_max", epochs))
            eta_min = float(scheduler_params.get("eta_min", 0))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=T_max, eta_min=eta_min
            )
        elif scheduler_type == "reducelronplateau":
            mode = str(scheduler_params.get("mode", "min"))
            factor = float(scheduler_params.get("factor", 0.1))
            patience_scheduler = int(scheduler_params.get("patience", 10))
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode=mode, factor=factor, patience=patience_scheduler
            )

    # Initialize early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)

    # Training loop with early stopping and validation
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    learning_rates = []  # Track LR changes

    model.train()
    for epoch in range(epochs):
        # Training phase
        running_train_loss = 0.0
        num_batches = 0
        for xb, yb in train_dl:
            xb = xb.to(device).float()
            yb = yb.to(device).float()
            opt.zero_grad()
            yp = model(xb)
            loss = criterion(yp, yb)
            loss.backward()
            if gradient_clip_value is not None:
                nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip_value))
            opt.step()
            running_train_loss += loss.item()
            num_batches += 1

        train_loss = running_train_loss / max(1, num_batches)
        train_losses.append(train_loss)

        # Validation phase
        model.eval()
        running_val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device).float()
                yb = yb.to(device).float()
                yp = model(xb)
                loss = criterion(yp, yb)
                running_val_loss += loss.item()
                val_batches += 1

        val_loss = running_val_loss / max(1, val_batches)
        val_losses.append(val_loss)

        # Track best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss

        # Learning rate scheduling
        current_lr = opt.param_groups[0]["lr"]
        learning_rates.append(current_lr)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # Early stopping check
        if early_stopping(val_loss, model):
            break

        model.train()  # Set back to training mode for next epoch

    return {
        "epochs_trained": epoch + 1,
        "total_epochs": epochs,
        "batch_size": batch_size,
        "lr": learning_rate,
        "loss": loss_name,
        "best_val_loss": best_val_loss,
        "final_train_loss": train_losses[-1] if train_losses else 0.0,
        "final_val_loss": val_losses[-1] if val_losses else 0.0,
        "early_stopped": epoch + 1 < epochs,
        "train_samples": train_size,
        "val_samples": val_size,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "learning_rates": learning_rates,
        "use_scheduler": use_scheduler,
        "scheduler_type": scheduler_type if use_scheduler else None,
    }


def _cnn_iterative_forecast(
    model: nn.Module,
    last_obs: torch.Tensor,  # [1,1,H,W]
    horizon: int,
    device: torch.device,
) -> torch.Tensor:
    # Disabled to enforce direct forecasting only.
    raise RuntimeError("Iterative/recursive forecasting is disabled. Use direct mode.")


def _cnn_direct_forecast(
    model: nn.Module,
    inputs_seq: torch.Tensor,  # [H,1,H,W] containing X_{t}..X_{t+H-1}
    device: torch.device,
) -> torch.Tensor:
    """
    Direct multi-step forecast: for each input frame X_k, predict y_{k+1} = model(X_k).
    No feedback, no gradient updates.
    """
    model.eval()
    with torch.no_grad():
        xb = inputs_seq.to(device).float()  # [H,1,H,W]
        yp = model(xb).float()  # [H,1,H,W]
        return yp.cpu()


# ---------------------------
# HAR per window via HARSurfaceTorch
# ---------------------------


def _fit_har_window(
    df_train: "pd.DataFrame",
    cfg: Dict[str, Any],
    use_ols: bool,
) -> HARSurfaceTorch:
    train_cfg = cfg.get("training", {})
    lr = float(train_cfg.get("learning_rate", 0.01))
    epochs = int(train_cfg.get("epochs", 3000))
    har = HARSurfaceTorch(
        lr=lr,
        epochs=epochs,
        use_ols=use_ols,
        print_ols_summary=bool(cfg.get("model", {}).get("print_ols_summary", False)),
    )
    har.fit(df_train)
    return har


def _har_checkpoint_from_model(
    har: HARSurfaceTorch, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Mirror train2.py structure for HAR checkpoint blobs.
    """
    import numpy as np
    from sklearn.linear_model import LinearRegression

    har_state = {}
    for key, m in har.models.items():
        if hasattr(m, "predict"):  # sklearn LinearRegression
            har_state[key] = {
                "type": "ols",
                "coef_": np.asarray(m.coef_, dtype="float32").tolist(),
                "intercept_": float(m.intercept_),
            }
        else:
            har_state[key] = {
                "type": "nn",
                "state_dict": {k: v.cpu() for k, v in m.state_dict().items()},
            }

    checkpoint = {
        "har_meta": {
            "use_ols": har.use_ols,
            "method": "analytical_ols" if har.use_ols else "numerical_adam",
            "method_label": (
                "HAR Analytical (OLS)" if har.use_ols else "HAR Numerical (Adam)"
            ),
        },
        "har_models": har_state,
        "config": cfg,
    }
    return checkpoint


# ---------------------------
# API: train_model_on_window
# ---------------------------


def train_model_on_window(
    model_type: str,
    window_data: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any], Any]:
    """
    Train specified model on current window and return predictions for the horizon.
    Returns (y_pred_flat, info_dict, model_artifact_for_saving)
    - y_pred_flat is flattened to align with evaluate_predictions (OK for tensors).
    """
    mt = model_type.strip().lower()
    horizon = int(config.get("windows", {}).get("horizon", 21))

    if mt in ("cnn", "cnn2"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Build dataset of pairs (X_t -> y_{t+1}) within the train window
        full_tensor: torch.Tensor = window_data["full_tensor"]  # [T,1,H,W]
        tr_sl: slice = window_data["train_slice"]

        # Inputs from t = start .. end-1, targets from t+1 .. end
        start, stop = tr_sl.start, tr_sl.stop  # stop is exclusive
        if stop - start < 2:
            raise ValueError("Training window too small to form (X->y) pairs.")

        X_tr = full_tensor[start : stop - 1]  # [N,1,H,W]
        y_tr = full_tensor[start + 1 : stop]  # [N,1,H,W]

        # Check minimum samples for train/val split
        if len(X_tr) < 10:  # Need at least 10 samples for meaningful train/val split
            raise ValueError(
                f"Training window too small ({len(X_tr)} samples). Need at least 10 samples."
            )

        # Model
        model = CNN().to(device) if mt == "cnn" else CNN2().to(device)

        # Optional weight init like train2.py
        wi = config.get("training", {}).get("weight_initialization", {})
        _initialize_weights(
            model,
            init_type=wi.get("type", "kaiming_uniform"),
            gain=float(wi.get("gain", 1.0)),
        )

        # Train with early stopping
        info = _train_cnn_2d_on_window(model, X_tr, y_tr, config, device)

        # Direct forecast: use true inputs for each horizon step
        fc_sl: slice = window_data["forecast_slice"]  # [i+1, i+h+1)
        inp_sl = slice(fc_sl.start - 1, fc_sl.stop - 1)  # [i, i+h)
        inputs_seq = full_tensor[inp_sl]  # [H,1,H,W]
        yhat_seq = _cnn_direct_forecast(model, inputs_seq, device)  # [H,1,H,W]

        artifact = {
            "model_state_dict": model.state_dict(),
            "config": config,
            "training_info": info,
        }

        # Explicitly tag mode for logging/auditing
        info = {"model": mt, "forecast_mode": "direct", **info}

        return yhat_seq.cpu().numpy().reshape(-1), info, artifact

    # HAR branch remains unchanged
    if mt in ("har_ols", "har_gd", "har"):
        if pd is None:
            raise RuntimeError("pandas is required for HAR models.")
        df_all: "pd.DataFrame" = window_data["full_df"]
        tr_sl: slice = window_data["train_slice"]
        fc_sl: slice = window_data["forecast_slice"]

        # Extract by date range using positional indices on unique dates
        all_dates = np.array(sorted({idx[0] for idx in df_all.index}), dtype=object)
        train_dates = all_dates[tr_sl]
        forecast_dates = all_dates[fc_sl]

        idxer_train = df_all.index.get_level_values("date").isin(train_dates)
        idxer_fore = df_all.index.get_level_values("date").isin(forecast_dates)

        df_train = df_all.loc[idxer_train].copy()
        df_fore_true = df_all.loc[idxer_fore].copy()

        use_ols = (mt == "har_ols") or (
            mt == "har" and bool(config.get("model", {}).get("use_ols", True))
        )
        har = _fit_har_window(df_train, config, use_ols=use_ols)

        pred_df = har.predict_on_target(
            df_train, df_fore_true
        )  # DataFrame with 'iv_pred' indexed like df_fore_true subset

        # Align ground truth and predictions (scalarize like train2/test2)
        def _scalar(v):
            a = np.asarray(v)
            if a.ndim == 0:
                return float(a)
            if a.size == 0:
                return np.nan
            return float(a.ravel()[-1])

        y_true = (
            df_fore_true["iv"].reindex(pred_df.index).apply(_scalar).astype("float32")
        )
        y_pred = pred_df["iv_pred"].astype("float32")

        y_true_np = y_true.to_numpy()
        y_pred_np = y_pred.to_numpy()

        artifact = _har_checkpoint_from_model(har, config)

        return (
            y_pred_np.reshape(-1),
            {
                "model": "har_ols" if use_ols else "har_gd",
                # pass aligned ground truth up to the orchestrator
                "y_true_flat": y_true_np.reshape(-1),
            },
            artifact,
        )

    raise ValueError(
        f"Unknown model_type '{model_type}'. Expected: cnn, cnn2, har_ols, har_gd"
    )


# ---------------------------
# Metrics logging
# ---------------------------


def log_metrics_for_window(
    window_idx: int,
    metrics: Dict[str, float],
    logger: logging.Logger,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload = {"window": window_idx, **(extra or {}), **metrics}
    logger.info(json.dumps(payload))


# NEW: Extract current run's JSON metric lines and save CSV into run_dir
def _save_logged_metrics_csv_for_run(
    log_file_path: str, pre_run_snapshot: str, dest_csv_path: str
) -> Optional[str]:
    # Deprecated: no longer used (we only write metrics_per_window.csv once at the end)
    return None


# ---------------------------
# Orchestrator
# ---------------------------


def run_moving_window_experiment(
    model_type: str,
    data: Optional[Union[torch.Tensor, "pd.DataFrame"]],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    start_time = time.time()
    # Directories and logger
    results_root = _get_conf(config, "results_root", DEFAULT_RESULTS_DIR)
    # Keep log file next to run directories by default
    log_dir = _get_conf(config, "log_dir", results_root)
    log_file = _get_conf(config, "log_file", DEFAULT_LOG_FILE)
    logger = _setup_logger(log_dir, log_file)
    log_path = os.path.join(log_dir, log_file)

    # Snapshot the logfile content BEFORE we write anything for this run
    pre_run_snapshot = ""
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as _f:
            pre_run_snapshot = _f.read()

    stamp = _now_timestamp()
    run_dir = os.path.join(results_root, stamp)
    _ensure_dir(run_dir)

    with open(
        os.path.join(run_dir, "config_snapshot.yaml"), "w", encoding="utf-8"
    ) as f:
        yaml.safe_dump(config, f, sort_keys=False)

    # Window spec
    win_cfg = config.get("windows", {})
    window_size = int(win_cfg.get("train_window_days", win_cfg.get("window_size", 250)))
    horizon = int(win_cfg.get("horizon", 21))
    step_size = int(win_cfg.get("step_size_days", win_cfg.get("step", 21)))

    # Data inference if not provided
    if data is None:
        data = _infer_data_for_model(config, model_type)

    # Prepare windows
    if isinstance(data, torch.Tensor):
        T = int(data.shape[0])
        dates = None  # not available for raw tensor
        windows = create_rolling_windows(T, window_size, step_size, horizon, dates)
    elif pd is not None and isinstance(data, pd.DataFrame):
        # Build date list from MultiIndex
        unique_dates = sorted({idx[0] for idx in data.index})
        windows = create_rolling_windows(
            len(unique_dates), window_size, step_size, horizon, unique_dates
        )
    else:
        raise ValueError(
            "Unsupported 'data' type. Provide torch.Tensor [T,1,H,W] for CNNs or HAR DataFrame for HAR."
        )

    if len(windows) == 0:
        raise ValueError(
            "No windows could be created. Check data length and window spec in config."
        )

    logger.info(
        f"Starting moving-window experiment | model={model_type} | train_window={window_size} | horizon={horizon} | step={step_size} | n_windows={len(windows)} | run_dir={run_dir}"
    )

    # Per-window metrics storage
    metrics_rows: List[Dict[str, Any]] = []

    # Main loop
    for w_idx, w in enumerate(windows):
        # Set all seeds for reproducibility in each window
        seed = config.get("data_split", {}).get("seed", 42)

        set_all_seeds(seed)

        # Train and predict
        if isinstance(data, torch.Tensor) and model_type.lower() in ("cnn", "cnn2"):
            full_tensor = data  # [T,1,H,W]
            y_pred_flat, info, artifact = train_model_on_window(
                model_type=model_type,
                window_data={"full_tensor": full_tensor, **w},
                config=config,
            )
            # Ground truth for horizon
            fc_sl: slice = w["forecast_slice"]
            y_true_seq = full_tensor[fc_sl]  # [H,1,H,W]
            y_true_flat = y_true_seq.cpu().numpy().reshape(-1)

        elif (
            pd is not None
            and isinstance(data, pd.DataFrame)
            and model_type.lower() in ("har", "har_ols", "har_gd")
        ):
            y_pred_flat, info, artifact = train_model_on_window(
                model_type=model_type,
                window_data={"full_df": data, **w},
                config=config,
            )
            # Use the aligned ground truth computed in the HAR branch
            if "y_true_flat" in info:
                y_true_flat = np.asarray(info.pop("y_true_flat"), dtype="float32")
            else:
                raise RuntimeError(
                    "HAR path did not return aligned y_true_flat; refusing to compute metrics with misaligned targets."
                )
        else:
            raise RuntimeError("Model/data type mismatch.")

        # Evaluate metrics
        m = evaluate_predictions(y_true_flat, y_pred_flat)

        # Decorate and store
        row = {
            "window_idx": w_idx,
            "model": model_type,
            "train_start": str(w["train_start"]),
            "train_end": str(w["train_end"]),
            "fore_start": str(w["fore_start"]),
            "fore_end": str(w["fore_end"]),
            "R2": m["R2"],
            "QLIKE": m["QLIKE"],
            "MSE": m["MSE"],
            "MAE": m["MAE"],
        }
        # Add explicit forecast_mode if provided
        if "forecast_mode" in info:
            row["forecast_mode"] = info["forecast_mode"]

        # Add early stopping info for CNN models
        if model_type.lower() in ("cnn", "cnn2") and "early_stopped" in info:
            row.update(
                {
                    "epochs_trained": info.get("epochs_trained", 0),
                    "total_epochs": info.get("total_epochs", 0),
                    "early_stopped": info.get("early_stopped", False),
                    "best_val_loss": info.get("best_val_loss", np.nan),
                    "train_samples": info.get("train_samples", 0),
                    "val_samples": info.get("val_samples", 0),
                }
            )

        metrics_rows.append(row)

        # Enhanced logging for early stopping
        extra_info = {
            "model": model_type,
            "train_end": str(w["train_end"]),
            "fore_end": str(w["fore_end"]),
        }
        if "forecast_mode" in info:
            extra_info["forecast_mode"] = info["forecast_mode"]
        # Include CNN early stopping info in the logged JSON as well
        if model_type.lower() in ("cnn", "cnn2"):
            for k in [
                "epochs_trained",
                "total_epochs",
                "early_stopped",
                "best_val_loss",
                "train_samples",
                "val_samples",
            ]:
                if k in info:
                    extra_info[k] = info[k]

        log_metrics_for_window(w_idx, m, logger, extra=extra_info)

        # Save per-window model artifact
        model_fname = os.path.join(run_dir, f"window_{w_idx:03d}_{model_type}")
        try:
            if model_type.lower() in ("cnn", "cnn2"):
                torch.save(artifact, model_fname + ".pth")
            else:
                torch.save(artifact, model_fname + ".pt")
        except Exception as e:
            logger.error(f"Failed to save model for window {w_idx}: {e}")

    # Save metrics CSV once at the end
    metrics_csv = os.path.join(run_dir, "metrics_per_window.csv")
    if pd is not None:
        dfm = pd.DataFrame(metrics_rows)
        dfm.to_csv(metrics_csv, index=False, encoding="utf-8")
    else:
        import csv

        keys = sorted({k for row in metrics_rows for k in row.keys()})
        with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            for row in metrics_rows:
                wr.writerow(row)

    # Plot metrics evolution
    try:
        import matplotlib.pyplot as plt

        if pd is not None:
            df_plot = pd.DataFrame(metrics_rows)
            plt.figure(figsize=(10, 6))
            for col in ["R2", "QLIKE", "MSE", "MAE"]:
                plt.plot(df_plot["window_idx"], df_plot[col], label=col)
            plt.xlabel("Window Index")
            plt.ylabel("Metric value")
            plt.title(f"Metrics over windows - {model_type}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plot_path = os.path.join(run_dir, "metrics_plot.png")
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150)
            plt.close()
    except Exception as e:
        logger.error(f"Failed to plot metrics: {e}")

    summary = {
        "run_dir": run_dir,
        "timestamp": stamp,
        "n_windows": len(windows),
        "model_type": model_type,
        "metrics_csv": metrics_csv,
        "log_path": os.path.join(log_dir, log_file),
    }

    # --- BEGIN: Add summary block ---
    elapsed = time.time() - start_time
    avg_metrics = {}
    if metrics_rows:
        for k in ["R2", "QLIKE", "MSE", "MAE"]:
            avg_metrics[k] = float(np.nanmean([row[k] for row in metrics_rows]))
    summary_block = (
        "\n" + "=" * 60 + "\n"
        f"Moving Window Run Summary\n"
        f"Model: {model_type}\n"
        f"Run directory: {run_dir}\n"
        f"Config snapshot: {os.path.join(run_dir, 'config_snapshot.yaml')}\n"
        f"Metrics CSV: {metrics_csv}\n"
        f"Model artifacts: {run_dir} (window_{{k}}_{model_type}.pth/.pt)\n"
        f"Total runtime: {elapsed:.1f} seconds\n"
        f"Average metrics over all windows:\n"
        + "\n".join(
            [f"  {k}: {v if np.isfinite(v) else v}" for k, v in avg_metrics.items()]
        )
        + "\n"
        + "=" * 60
    )
    # Combine: summary + this run's lines + previous content
    # Ensure the final line becomes part of "new run lines"
    logger.info(f"Finished moving-window experiment | summary={summary}")
    # Flush file handler so it's present on disk before we read and rewrite
    for h in logger.handlers:
        try:
            h.flush()
        except Exception:
            pass
    prepend_summary_to_log(summary_block, log_path, pre_run_snapshot=pre_run_snapshot)
    # --- END: Add summary block ---
    return summary


def prepend_summary_to_log(
    summary_block: str, log_file_path: str, pre_run_snapshot: Optional[str] = None
):
    """Place the new run at the top as:
    separator + summary + new_run_lines + separator + previous_content
    Falls back to older behavior if snapshot is missing.
    """
    separator = "_" * 72 + "\n"

    # Read full current logfile (which includes the run we just finished).
    current = ""
    if os.path.exists(log_file_path):
        with open(log_file_path, "r", encoding="utf-8") as f:
            current = f.read()

    if pre_run_snapshot is None:
        # Fallback: just prepend summary above all existing content (legacy behavior).
        with open(log_file_path, "w", encoding="utf-8") as f:
            f.write(separator)
            f.write(summary_block)
            f.write("\n")
            f.write(current)
        return

    # If the file grew from snapshot, isolate "new run lines" appended during this run.
    new_run_lines = (
        current[len(pre_run_snapshot) :]
        if current.startswith(pre_run_snapshot)
        else current
    )
    previous_content = pre_run_snapshot if current.startswith(pre_run_snapshot) else ""

    with open(log_file_path, "w", encoding="utf-8") as f:
        # New Entry (summary + current run lines)
        f.write(separator)
        f.write(summary_block)
        f.write("\n")
        f.write(new_run_lines.rstrip("\n"))
        f.write("\n")
        # Old Entries
        if previous_content:
            f.write(separator)
            f.write(previous_content)


# ---------------------------
# Optional CLI main
# ---------------------------


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Run moving-window experiment from config.yaml"
    )
    ap.add_argument(
        "--config", type=str, default="config.yaml", help="Path to config.yaml"
    )
    ap.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model_type (cnn, cnn2, har_ols, har_gd)",
    )
    args = ap.parse_args()

    cfg = load_config_yaml(args.config)
    if args.model:
        model_type = args.model
    else:
        # map your config.model.type to our mover types
        m = str(cfg.get("model", {}).get("type", "har")).lower()
        if m == "har":
            model_type = (
                "har_ols"
                if bool(cfg.get("model", {}).get("use_ols", True))
                else "har_gd"
            )
        else:
            model_type = m  # "cnn" or "cnn2"

    data = None  # infer inside run based on model_type
    run_moving_window_experiment(model_type=model_type, data=data, config=cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
