import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import statsmodels.api as sm
from typing import Tuple, Dict, Optional
import logging
import yaml
import os
from sklearn.linear_model import Ridge


class VectorizedHARModel:
    """
    Vectorized HAR (Heterogeneous Autoregressive) model for IV surface prediction.

    Implements the equation:
    y_t = β0 + βd * Xd_t-1 + βw * Xw_t-1 + βm * Xm_t-1 + ε_t

    Where:
    - y_t: (8,11) IV surface at time t
    - Xd, Xw, Xm: Daily, weekly, monthly IV components at t-1
    - β0, βd, βw, βm: Coefficient matrices of shape (8,11)
    """

    def __init__(self, print_summary: bool = False, config: Optional[Dict] = None):
        self.print_summary = print_summary
        self.is_fitted = False
        self.config = config or {}

        # Model parameters
        self.n_grid_points = 88  # 8×11 grid
        self.n_features_per_point = 3  # Xd, Xw, Xm
        self.grid_shape = (8, 11)

        # Regularization settings from config
        reg_config = self.config.get("model", {}).get("regularization", {})
        self.use_ridge = reg_config.get("use_ridge", False)
        self.ridge_alpha = reg_config.get("ridge_alpha", 1e-6)
        self.adaptive_alpha = reg_config.get("adaptive_alpha", True)
        self.min_alpha = reg_config.get("min_alpha", 1e-8)
        self.max_alpha = reg_config.get("max_alpha", 1e-3)

        # Coefficients storage
        self.beta_0 = None  # Intercept coefficients (88,)
        self.beta_d = None  # Daily coefficients (88,)
        self.beta_w = None  # Weekly coefficients (88,)
        self.beta_m = None  # Monthly coefficients (88,)

        # For statsmodels (if print_summary=True)
        self.ols_results = {}

    def _validate_data(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Validate input data shapes and structure."""
        expected_features = self.n_grid_points * self.n_features_per_point

        if X.shape[-1] != expected_features:
            raise ValueError(
                f"Expected {expected_features} features, got {X.shape[-1]}"
            )

        if y is not None and y.shape[-1] != self.n_grid_points:
            raise ValueError(
                f"Expected {self.n_grid_points} target variables, got {y.shape[-1]}"
            )

    def _extract_har_components(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract Xd, Xw, Xm components from feature array.

        Args:
            X: Feature array with shape (n_samples, 264) - features ordered as [Xd, Xw, Xm] for each grid point

        Returns:
            Tuple of (Xd, Xw, Xm) arrays, each of shape (n_samples, 88)
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)

        n_samples = X.shape[0]

        # Initialize component arrays
        Xd = np.zeros((n_samples, self.n_grid_points))
        Xw = np.zeros((n_samples, self.n_grid_points))
        Xm = np.zeros((n_samples, self.n_grid_points))

        # Extract components for each grid point
        # Features are ordered as: [Xd_(1,1), Xw_(1,1), Xm_(1,1), Xd_(1,2), Xw_(1,2), Xm_(1,2), ...]
        for grid_idx in range(self.n_grid_points):
            feature_start_idx = grid_idx * 3
            Xd[:, grid_idx] = X[:, feature_start_idx]  # Daily
            Xw[:, grid_idx] = X[:, feature_start_idx + 1]  # Weekly
            Xm[:, grid_idx] = X[:, feature_start_idx + 2]  # Monthly

        return Xd, Xw, Xm

    def fit(self, X: np.ndarray, y: np.ndarray) -> "VectorizedHARModel":
        """
        Fit the vectorized HAR model using analytical OLS or Ridge regression.

        Args:
            X: Feature array with HAR components
            y: Target array with IV surface values

        Returns:
            self
        """
        self._validate_data(X, y)

        # Extract HAR components
        Xd, Xw, Xm = self._extract_har_components(X)

        # Choose fitting method based on configuration
        if self.use_ridge:
            self._fit_ols_ridge(Xd, Xw, Xm, y)
        else:
            self._fit_ols(Xd, Xw, Xm, y)

        self.is_fitted = True
        return self

    def _compute_adaptive_alpha(self, n_samples: int) -> float:
        """
        Compute adaptive regularization parameter based on sample size.

        Args:
            n_samples: Number of training samples

        Returns:
            Adaptive alpha value
        """
        if not self.adaptive_alpha:
            return self.ridge_alpha

        # Adaptive alpha: smaller datasets need more regularization
        # Formula: alpha = base_alpha * sqrt(n_features / n_samples)
        n_features = 4  # HAR has 4 parameters per grid point

        # Scale alpha inversely with sample size
        adaptive_factor = np.sqrt(n_features / max(n_samples, n_features))
        adaptive_alpha = self.ridge_alpha * adaptive_factor

        # Clamp to configured bounds
        adaptive_alpha = np.clip(adaptive_alpha, self.min_alpha, self.max_alpha)

        if self.print_summary:
            print(f"Adaptive Ridge alpha: {adaptive_alpha:.2e} (n_samples={n_samples})")

        return adaptive_alpha

    def _fit_ols(self, Xd: np.ndarray, Xw: np.ndarray, Xm: np.ndarray, y: np.ndarray):
        """Fit using analytical OLS solution."""
        n_samples = Xd.shape[0]

        # Initialize coefficient arrays
        self.beta_0 = np.zeros(self.n_grid_points)
        self.beta_d = np.zeros(self.n_grid_points)
        self.beta_w = np.zeros(self.n_grid_points)
        self.beta_m = np.zeros(self.n_grid_points)

        # Fit separate OLS for each grid point
        for i in range(self.n_grid_points):
            # Design matrix for grid point i
            X_design = np.column_stack(
                [
                    np.ones(n_samples),  # Intercept
                    Xd[:, i],  # Daily component
                    Xw[:, i],  # Weekly component
                    Xm[:, i],  # Monthly component
                ]
            )

            y_target = y[:, i]

            # Analytical OLS solution: β = (X'X)^(-1)X'y
            XtX = X_design.T @ X_design
            Xty = X_design.T @ y_target

            coeffs = np.linalg.solve(XtX, Xty)

            self.beta_0[i] = coeffs[0]
            self.beta_d[i] = coeffs[1]
            self.beta_w[i] = coeffs[2]
            self.beta_m[i] = coeffs[3]

            # Store statsmodels results for summary if requested
            if self.print_summary:
                try:
                    ols_model = sm.OLS(y_target, X_design)
                    ols_result = ols_model.fit()
                    self.ols_results[f"grid_{i}"] = ols_result
                except Exception as e:
                    logging.warning(
                        f"Could not fit statsmodels OLS for grid point {i}: {e}"
                    )

    def _fit_ols_ridge(
        self, Xd: np.ndarray, Xw: np.ndarray, Xm: np.ndarray, y: np.ndarray
    ):
        """Fit using Ridge regression for numerical stability."""
        n_samples = Xd.shape[0]

        # Compute adaptive alpha based on sample size
        current_alpha = self._compute_adaptive_alpha(n_samples)

        # Initialize coefficient arrays
        self.beta_0 = np.zeros(self.n_grid_points)
        self.beta_d = np.zeros(self.n_grid_points)
        self.beta_w = np.zeros(self.n_grid_points)
        self.beta_m = np.zeros(self.n_grid_points)

        # Create Ridge regression instance with computed alpha
        ridge = Ridge(alpha=current_alpha, fit_intercept=True)

        # Track failed fits
        failed_fits = 0

        for i in range(self.n_grid_points):
            try:
                # Features for grid point i (without intercept - Ridge adds it)
                X_features = np.column_stack(
                    [
                        Xd[:, i],  # Daily component
                        Xw[:, i],  # Weekly component
                        Xm[:, i],  # Monthly component
                    ]
                )

                y_target = y[:, i]

                # Check for sufficient variation in target
                if np.std(y_target) < 1e-10:
                    # Target has no variation - use mean prediction
                    self.beta_0[i] = np.mean(y_target)
                    self.beta_d[i] = 0.0
                    self.beta_w[i] = 0.0
                    self.beta_m[i] = 0.0
                    continue

                # Check for sufficient variation in features
                feature_stds = np.std(X_features, axis=0)
                if np.any(feature_stds < 1e-10):
                    # Some features have no variation - use mean prediction
                    self.beta_0[i] = np.mean(y_target)
                    self.beta_d[i] = 0.0
                    self.beta_w[i] = 0.0
                    self.beta_m[i] = 0.0

                    if self.print_summary:
                        print(
                            f"Warning: Insufficient feature variation for grid point {i}"
                        )
                    continue

                # Fit Ridge regression
                ridge.fit(X_features, y_target)

                # Extract coefficients
                self.beta_0[i] = ridge.intercept_
                self.beta_d[i] = ridge.coef_[0]
                self.beta_w[i] = ridge.coef_[1]
                self.beta_m[i] = ridge.coef_[2]

            except Exception as e:
                failed_fits += 1

                # Fallback to mean prediction
                self.beta_0[i] = np.mean(y[:, i])
                self.beta_d[i] = 0.0
                self.beta_w[i] = 0.0
                self.beta_m[i] = 0.0

                if self.print_summary:
                    print(f"Warning: Ridge regression failed for grid point {i}: {e}")

        if self.print_summary and failed_fits > 0:
            print(
                f"Ridge regression: {failed_fits}/{self.n_grid_points} grid points required fallback"
            )
            print(
                f"Success rate: {(self.n_grid_points - failed_fits) / self.n_grid_points * 100:.1f}%"
            )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the fitted HAR model.

        Args:
            X: Feature array with HAR components

        Returns:
            Predicted IV surface values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        self._validate_data(X)

        # Extract HAR components
        Xd, Xw, Xm = self._extract_har_components(X)

        # Vectorized prediction: y = β0 + βd*Xd + βw*Xw + βm*Xm
        if Xd.ndim == 1:
            # Single sample
            predictions = (
                self.beta_0 + self.beta_d * Xd + self.beta_w * Xw + self.beta_m * Xm
            )
        else:
            # Batch of samples
            predictions = (
                self.beta_0[np.newaxis, :]  # Broadcast intercept
                + self.beta_d[np.newaxis, :] * Xd  # Daily component
                + self.beta_w[np.newaxis, :] * Xw  # Weekly component
                + self.beta_m[np.newaxis, :] * Xm  # Monthly component
            )

        return predictions

    def get_coefficients(self) -> Dict[str, np.ndarray]:
        """
        Get model coefficients reshaped as (8,11) matrices.

        Returns:
            Dictionary with coefficient matrices
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        return {
            "beta_0": self.beta_0.reshape(self.grid_shape),
            "beta_d": self.beta_d.reshape(self.grid_shape),
            "beta_w": self.beta_w.reshape(self.grid_shape),
            "beta_m": self.beta_m.reshape(self.grid_shape),
        }

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.

        Args:
            X: Feature array
            y: True target values

        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(X)

        # Overall metrics
        mse = mean_squared_error(y, predictions)
        mae = mean_absolute_error(y, predictions)
        rmse = np.sqrt(mse)

        # R-squared (coefficient of determination)
        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot)

        return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}

    def print_summary(self, grid_point: Optional[int] = None):
        """
        Print model summary for a specific grid point or overall statistics.

        Args:
            grid_point: Index of grid point to print (0-87), or None for overall stats
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        if grid_point is not None:
            if self.print_summary and f"grid_{grid_point}" in self.ols_results:
                print(f"\n=== OLS Summary for Grid Point {grid_point} ===")
                print(self.ols_results[f"grid_{grid_point}"].summary())
            else:
                delta_idx = grid_point // 11 + 1
                maturity_idx = grid_point % 11 + 1
                print(
                    f"\n=== Coefficients for Grid Point ({delta_idx},{maturity_idx}) ==="
                )
                print(f"Intercept (β0): {self.beta_0[grid_point]:.6f}")
                print(f"Daily (βd):     {self.beta_d[grid_point]:.6f}")
                print(f"Weekly (βw):    {self.beta_w[grid_point]:.6f}")
                print(f"Monthly (βm):   {self.beta_m[grid_point]:.6f}")
        else:
            # Overall coefficient statistics
            coeffs = self.get_coefficients()
            print("\n=== HAR Model Coefficient Summary ===")
            for name, coeff_matrix in coeffs.items():
                print(f"\n{name}:")
                print(f"  Mean: {np.mean(coeff_matrix):.6f}")
                print(f"  Std:  {np.std(coeff_matrix):.6f}")
                print(f"  Min:  {np.min(coeff_matrix):.6f}")
                print(f"  Max:  {np.max(coeff_matrix):.6f}")


def load_split_data(
    config: Dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load prepared split data from pickle files.

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test) as numpy arrays
    """
    har_df_dir = config["data_split"]["har_df_dir"]

    # Load training data
    X_train_path = os.path.join(har_df_dir, config["data_split"]["har_df_train_x_name"])
    y_train_path = os.path.join(har_df_dir, config["data_split"]["har_df_train_y_name"])

    # Load validation data
    X_val_path = os.path.join(har_df_dir, config["data_split"]["har_df_val_x_name"])
    y_val_path = os.path.join(har_df_dir, config["data_split"]["har_df_val_y_name"])

    # Load test data
    X_test_path = os.path.join(har_df_dir, config["data_split"]["har_df_test_x_name"])
    y_test_path = os.path.join(har_df_dir, config["data_split"]["har_df_test_y_name"])

    # Load all datasets
    X_train = pd.read_pickle(X_train_path).values
    y_train = pd.read_pickle(y_train_path).values
    X_val = pd.read_pickle(X_val_path).values
    y_val = pd.read_pickle(y_val_path).values
    X_test = pd.read_pickle(X_test_path).values
    y_test = pd.read_pickle(y_test_path).values

    return X_train, X_val, X_test, y_train, y_val, y_test


def main():
    """
    Standalone HAR model training and evaluation using prepared split data.
    """
    # Load configuration
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        return

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    print("=== Vectorized HAR Model - Standalone Version ===")
    print("Loading prepared split data...")

    try:
        X_train, X_val, X_test, y_train, y_val, y_test = load_split_data(config)

        print(f"Training data: X_train {X_train.shape}, y_train {y_train.shape}")
        print(f"Validation data: X_val {X_val.shape}, y_val {y_val.shape}")
        print(f"Test data: X_test {X_test.shape}, y_test {y_test.shape}")

    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Initialize model with config
    print_summary = config.get("model", {}).get("print_ols_summary", False)
    model = VectorizedHARModel(print_summary=print_summary, config=config)

    # Print regularization settings
    reg_config = config.get("model", {}).get("regularization", {})
    if reg_config.get("use_ridge", False):
        print(
            f"\nUsing Ridge regression with alpha={reg_config.get('ridge_alpha', 1e-6):.2e}"
        )
        if reg_config.get("adaptive_alpha", True):
            print("Adaptive alpha enabled based on sample size")
    else:
        print("\nUsing standard OLS estimation")

    # Fit model on training data
    print("\nFitting HAR model on training data...")
    model.fit(X_train, y_train)
    print("Model fitted successfully!")

    # Make predictions
    print("\nMaking predictions...")
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    y_pred_test = model.predict(X_test)

    # Evaluate performance
    train_metrics = model.evaluate(X_train, y_train)
    val_metrics = model.evaluate(X_val, y_val)
    test_metrics = model.evaluate(X_test, y_test)

    # Print results
    print("\n" + "=" * 60)
    print("PERFORMANCE RESULTS")
    print("=" * 60)

    print("\n=== Training Performance ===")
    for metric, value in train_metrics.items():
        print(f"{metric.upper():>6}: {value:.6f}")

    print("\n=== Validation Performance ===")
    for metric, value in val_metrics.items():
        print(f"{metric.upper():>6}: {value:.6f}")

    print("\n=== Test Performance ===")
    for metric, value in test_metrics.items():
        print(f"{metric.upper():>6}: {value:.6f}")

    # Print coefficient summary
    print("\n" + "=" * 60)
    print("MODEL COEFFICIENTS")
    print("=" * 60)
    model.print_summary()

    # Print detailed summary for first grid point if requested
    if print_summary:
        print("\n" + "=" * 60)
        print("DETAILED OLS SUMMARY (First Grid Point)")
        print("=" * 60)
        model.print_summary(grid_point=0)

    # Optional: Save coefficients
    coeffs = model.get_coefficients()
    print(f"\nCoefficient matrices shape: {coeffs['beta_0'].shape}")
    print("HAR model training completed successfully!")


if __name__ == "__main__":
    main()
