import pandas as pd
import numpy as np
import torch
import yaml
from scipy.interpolate import griddata
from scipy.stats import norm
import os
import datetime
import time
import pickle  # add to handle UnpicklingError


def black_scholes_delta(S, K, T, r, sigma, q, option_type="call"):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    if option_type == "call":
        return np.exp(-q * T) * norm.cdf(d1)
    elif option_type == "put":
        return np.exp(-q * T) * (norm.cdf(d1) - 1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")


class IVSurfaceGenerator:
    def __init__(self, df: pd.DataFrame, config: dict):
        self.config = config
        self.df = self._preprocess_df(df)
        self.grid_shape = tuple(config["grid_shape"])
        self.grid_type = config["grid_type"]

        if self.grid_type == "delta":
            # Always use monotonic linspace for delta grid
            self.grid_x = np.linspace(*config["delta_range"], self.grid_shape[0])
        else:
            raise ValueError(
                "Only 'delta' grid_type is supported for Kelly-style surfaces"
            )

        self.grid_y = np.linspace(
            config["min_days"], config["max_days"], self.grid_shape[1]
        )

    def _preprocess_df(self, df):
        cfg = self.config
        df = df.copy()
        df = df[df["days"] > 15]
        df = df[df["days"].between(cfg["min_days"], cfg["max_days"])]

        if cfg.get("use_otm_only", False):
            df = df[
                ((df["type_int"] == 1) & (df["strike"] > df["underlying_last"]))
                | ((df["type_int"] == -1) & (df["strike"] < df["underlying_last"]))
            ]

        if cfg["option_type"] == "call":
            df = df[df["type_int"] == 1]
        elif cfg["option_type"] == "put":
            df = df[df["type_int"] == -1]
        elif cfg["option_type"] == "both":
            df = df[df["type_int"].isin([1, -1])]
        else:
            raise ValueError("option_type must be 'call', 'put' or 'both'")

        df["delta"] = df.apply(
            lambda row: black_scholes_delta(
                row["underlying_last"],
                row["strike"],
                row["days"] / 365,
                row["interest"],
                row["impl"],
                row["div_yield"],
                "call" if row["type_int"] == 1 else "put",
            ),
            axis=1,
        )

        df = df[df["delta"].between(*cfg["delta_range"])]
        df["x_value"] = df["delta"]
        df = df.dropna(subset=["impl"])
        return df

    def _treat_nans(self, iv_grid, method="zero", fill_value=0.0):
        """
        Handle NaN values in the interpolated grid based on the specified method.

        Args:
            iv_grid: numpy array with potential NaN values
            method: str, one of ["zero", "global_mean", "global_median", "delta_mean",
                                "delta_median", "nearest_neighbor", "custom_value"]
            fill_value: float, custom value to use when method="custom_value"

        Returns:
            numpy array with NaN values treated according to the method
        """
        # Create a copy to avoid modifying the original
        result = iv_grid.copy()
        nan_mask = np.isnan(result)

        if not np.any(nan_mask):
            # No NaNs to treat
            return result

        # Calculate global statistics first (available for all methods)
        global_mean = np.nanmean(result) if np.any(~nan_mask) else fill_value
        global_median = np.nanmedian(result) if np.any(~nan_mask) else fill_value

        if method == "zero":
            result[nan_mask] = 0.0

        elif method == "global_mean":
            result[nan_mask] = global_mean

        elif method == "global_median":
            result[nan_mask] = global_median

        elif method == "delta_mean":
            # For each delta level (row), replace NaNs with mean of that delta level
            for i in range(result.shape[0]):  # Loop through each delta level
                row_nan_mask = nan_mask[i, :]
                if np.any(row_nan_mask):
                    if np.all(row_nan_mask):
                        # All values in this delta level are NaN, set to zero
                        result[i, row_nan_mask] = 0.0
                    else:
                        # Calculate mean of non-NaN values in this delta level
                        row_mean = np.nanmean(result[i, :])
                        # Apply to NaNs in this delta level
                        result[i, row_nan_mask] = row_mean

        elif method == "delta_median":
            # For each delta level (row), replace NaNs with median of that delta level
            for i in range(result.shape[0]):  # Loop through each delta level
                row_nan_mask = nan_mask[i, :]
                if np.any(row_nan_mask):
                    if np.all(row_nan_mask):
                        # All values in this delta level are NaN, set to zero
                        result[i, row_nan_mask] = 0.0
                    else:
                        # Calculate median of non-NaN values in this delta level
                        row_median = np.nanmedian(result[i, :])
                        # Apply to NaNs in this delta level
                        result[i, row_nan_mask] = row_median

        elif method == "nearest_neighbor":
            # Use scipy's griddata with nearest neighbor interpolation to fill NaNs
            from scipy.interpolate import griddata

            # Get coordinates of all grid points
            grid_x, grid_y = np.meshgrid(self.grid_x, self.grid_y, indexing="ij")

            # Points with valid data
            valid_mask = ~nan_mask
            if np.any(valid_mask):  # Only proceed if there's at least one valid point
                valid_points = np.column_stack(
                    [grid_x[valid_mask].flatten(), grid_y[valid_mask].flatten()]
                )
                valid_values = result[valid_mask]

                # Points that need filling
                nan_points = np.column_stack(
                    [grid_x[nan_mask].flatten(), grid_y[nan_mask].flatten()]
                )

                # Fill NaN points using nearest neighbor interpolation
                filled_values = griddata(
                    valid_points, valid_values, nan_points, method="nearest"
                )
                result[nan_mask] = filled_values
            else:
                # Fallback if all points are NaN - set to zero
                result[nan_mask] = 0.0

        elif method == "custom_value":
            result[nan_mask] = fill_value

        else:
            raise ValueError(
                f"Unknown NaN treatment method: {method}. "
                f"Choose from: ['zero', 'global_mean', 'global_median', 'delta_mean', "
                f"'delta_median', 'nearest_neighbor', 'custom_value']"
            )

        return result

    def generate_iv_surface_tensor(
        self, method: str = "kernel", kernel_bandwidth: float = 1.0
    ) -> torch.Tensor:
        points = self.df[["x_value", "days"]].values
        values = self.df["impl"].values
        grid_x, grid_y = np.meshgrid(self.grid_x, self.grid_y, indexing="ij")

        if method == "linear":
            iv_grid = griddata(points, values, (grid_x, grid_y), method="linear")
        elif method == "rbf":
            from scipy.interpolate import RBFInterpolator

            interpolator = RBFInterpolator(
                points, values, kernel="gaussian", epsilon=5.0
            )
            iv_grid = interpolator(
                np.column_stack([grid_x.ravel(), grid_y.ravel()])
            ).reshape(grid_x.shape)
        elif method == "kernel":
            diff = points[:, None, :] - np.stack(
                [grid_x.ravel(), grid_y.ravel()], axis=1
            )
            dists = np.linalg.norm(diff, axis=2)
            weights = np.exp(-0.5 * (dists / kernel_bandwidth) ** 2)
            weights /= np.maximum(weights.sum(axis=0), 1e-12)
            iv_grid = (weights.T @ values).reshape(grid_x.shape)
        else:
            raise ValueError(
                "interpolation_method must be 'linear', 'rbf', or 'kernel'"
            )

        # Apply configurable NaN treatment
        nan_method = self.config.get("nan_treatment", "zero")
        custom_fill_value = self.config.get("nan_fill_value", 0.0)
        iv_grid = self._treat_nans(
            iv_grid, method=nan_method, fill_value=custom_fill_value
        )

        return torch.tensor(iv_grid, dtype=torch.float32).unsqueeze(0)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as file:
        return yaml.safe_load(file)["iv_surface"]


def restack_delta_axis(tensor):
    """
    Reorder the delta axis: negative deltas first (high to low: -0.1 to -0.5),
    then positive deltas (high to low: 0.5 to 0.1).
    Assumes delta axis is monotonic from min to max (e.g., -0.5 to 0.5).
    """
    delta_levels = tensor.shape[2]
    half = delta_levels // 2

    # Negative deltas: lower half, reversed (high negative to low negative)
    neg_indices = list(range(half - 1, -1, -1))

    # Positive deltas: upper half, reversed (high positive to low positive)
    # Changed from reversed to forward order
    pos_indices = list(range(half, delta_levels))
    # New order: negative first (high to low), then positive (high to low)
    new_order = neg_indices + pos_indices

    return tensor[:, :, new_order, :]


def post_process_tensor(tensor, config):
    """
    Trim the tensor by removing specified delta and maturity levels from edges,
    then restack the delta axis as needed.
    """
    # Trimming (as before)
    trim_delta_top = config.get("trim_delta_top", 0)
    trim_delta_bottom = config.get("trim_delta_bottom", 0)

    if trim_delta_top > 0 or trim_delta_bottom > 0:
        delta_end = (
            tensor.shape[2] - trim_delta_bottom
            if trim_delta_bottom > 0
            else tensor.shape[2]
        )
        tensor = tensor[:, :, trim_delta_top:delta_end, :]

    trim_maturity_left = config.get("trim_maturity_left", 0)
    trim_maturity_right = config.get("trim_maturity_right", 0)

    if trim_maturity_left > 0 or trim_maturity_right > 0:
        maturity_end = (
            tensor.shape[3] - trim_maturity_right
            if trim_maturity_right > 0
            else tensor.shape[3]
        )
        tensor = tensor[:, :, :, trim_maturity_left:maturity_end]

    if config.get("restack_delta", False):
        tensor = restack_delta_axis(tensor)
    return tensor


def generate_and_save_tensors(config: dict):
    csv_path = config["csv_path"]
    output_path = config["output_path"]
    if os.path.exists(output_path):
        print(f"Tensors already exist at {output_path}.")
        return

    start_time = time.time()
    df = pd.read_csv(csv_path)
    tensors = []
    method = config.get("interpolation_method", "kernel")
    bandwidth = config.get("kernel_bandwidth", 1.0)

    quotedates = []
    for quotedate, group in df.groupby("xl_quotedate"):
        generator = IVSurfaceGenerator(group, config)
        tensor = generator.generate_iv_surface_tensor(
            method=method, kernel_bandwidth=bandwidth
        )
        tensors.append(tensor)
        quotedates.append(quotedate)

    stacked = torch.stack(tensors, dim=0)

    # Apply trimming and (optionally) restacking just like on the tensor
    original_shape = stacked.shape
    stacked = post_process_tensor(stacked, config)
    trimmed_shape = stacked.shape

    if config.get("normalize", False):
        mean = stacked.mean()
        std = stacked.std()
        stacked = (stacked - mean) / std

    # Build axis arrays from config, then trim and restack to match 'stacked'
    # 1) start from full grid definitions
    delta_axis = np.linspace(*config["delta_range"], config["grid_shape"][0])
    maturity_axis = np.linspace(
        config["min_days"], config["max_days"], config["grid_shape"][1]
    )

    # 2) trim like post_process_tensor
    trim_delta_top = config.get("trim_delta_top", 0)
    trim_delta_bottom = config.get("trim_delta_bottom", 0)
    if trim_delta_top > 0 or trim_delta_bottom > 0:
        delta_end = (
            len(delta_axis) - trim_delta_bottom
            if trim_delta_bottom > 0
            else len(delta_axis)
        )
        delta_axis = delta_axis[trim_delta_top:delta_end]

    trim_maturity_left = config.get("trim_maturity_left", 0)
    trim_maturity_right = config.get("trim_maturity_right", 0)
    if trim_maturity_left > 0 or trim_maturity_right > 0:
        maturity_end = (
            len(maturity_axis) - trim_maturity_right
            if trim_maturity_right > 0
            else len(maturity_axis)
        )
        maturity_axis = maturity_axis[trim_maturity_left:maturity_end]

    # 3) restack delta axis if requested (mirror tensor logic)
    if config.get("restack_delta", False):
        L = len(delta_axis)
        half = L // 2
        neg_indices = list(range(half - 1, -1, -1))
        pos_indices = list(range(half, L))
        new_order = neg_indices + pos_indices
        delta_axis = delta_axis[new_order]

    # Save with only safe types (lists, strs, tensors)
    payload = {
        "tensor": stacked,
        "dates": [str(d) for d in quotedates],
        "delta_axis": delta_axis.tolist(),
        "maturity_axis": maturity_axis.tolist(),
    }
    torch.save(payload, output_path)

    generation_time = time.time() - start_time
    prepend_log_entry(config, generation_time, output_path)
    print(f"Tensors saved to {output_path}.")
    print(f"Original tensor shape: {original_shape}")
    print(f"After trimming tensor shape: {trimmed_shape}")


def load_preprocessed_tensors(config: dict) -> torch.Tensor:
    output_path = config["output_path"]
    if not os.path.exists(output_path):
        raise FileNotFoundError(
            f"No tensor file at {output_path}. Run generation first."
        )
    try:
        # Safe-mode load (PyTorch 2.6+). Should work for the new payload.
        return torch.load(output_path, map_location="cpu")
    except (pickle.UnpicklingError, RuntimeError, TypeError):
        # Backward-compat: load once with full unpickling, then migrate to safe types
        data = torch.load(output_path, map_location="cpu", weights_only=False)
        changed = False
        if isinstance(data, dict):
            if isinstance(data.get("delta_axis"), np.ndarray):
                data["delta_axis"] = data["delta_axis"].tolist()
                changed = True
            if isinstance(data.get("maturity_axis"), np.ndarray):
                data["maturity_axis"] = data["maturity_axis"].tolist()
                changed = True
            if "dates" in data:
                data["dates"] = [str(d) for d in data["dates"]]
        if changed:
            torch.save(data, output_path)
        return data


def prepend_log_entry(config: dict, generation_time: float, tensor_filename: str):
    now = datetime.datetime.now()
    time_str = now.strftime("%Y-%m-%d %H:%M:%S")
    date_str = now.strftime("%Y%m%d")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_filename = os.path.join(script_dir, "tensor_creation_logger.log")

    with open("config.yaml", "r") as f:
        config_text = f.read()
    entry = (
        f"Tensor filename: {tensor_filename}\n"
        f"Time step: {date_str}\n"
        f"Generation time (seconds): {generation_time:.2f}\n"
        f"Timestamp: {time_str}\n"
        f"Config used:\n{config_text}\n" + "_" * 72 + "\n"
    )

    # Read existing content if file exists
    old_content = ""
    if os.path.exists(log_filename):
        with open(log_filename, "r", encoding="utf-8") as f:
            old_content = f.read()

    # Write the new entry followed by the old content
    with open(log_filename, "w", encoding="utf-8") as f:
        f.write(entry + old_content)


if __name__ == "__main__":
    config = load_config("config.yaml")
    generate_and_save_tensors(config)
    tensor_data = load_preprocessed_tensors(config)
    print(f"Loaded tensor shape: {tensor_data['tensor'].shape}")
