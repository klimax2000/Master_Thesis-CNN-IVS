from _paths import ROOT, OUTPUT_DIR, RESULTS_DIR, LOGS_DIR, CKPT_DIR, resolve_rel
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression

# optional statsmodels import for OLS summary
try:
    import statsmodels.api as sm
except Exception:
    sm = None


class HARNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)  # 3 HAR features: daily, weekly, monthly

    def forward(self, x):
        return self.linear(x)


class HARSurfaceTorch:
    """
    PyTorch HAR model for predicting the entire IV surface (all delta-maturity pairs).
    Each surface point (delta, maturity) is modeled separately.

    Parameters:
    -----------
    lr : float, default=0.01
        Learning rate for optimization (only used when use_ols=False)
    epochs : int, default=200
        Number of training epochs (only used when use_ols=False)
    use_ols : bool, default=False
        If True, uses sklearn's LinearRegression (OLS) for analytical solution.
        If False, uses PyTorch neural network trained with Adam optimizer.
    """

    def __init__(self, lr=1e-2, epochs=200, use_ols=False, print_ols_summary=False):
        self.models = {}  # {(delta, maturity): HARNet or LinearRegression}
        self.lr = lr
        self.epochs = epochs
        self.use_ols = use_ols
        self.print_ols_summary = print_ols_summary
        self._summary_printed = False  # ensure we print at most once

    @staticmethod
    def _ensure_iv_df(df: pd.DataFrame) -> pd.DataFrame:
        if df is None:
            raise ValueError("HAR DataFrame is None")
        work = df.copy()

        if "iv" not in work.columns:
            for c in work.columns:
                if c.lower() in ("iv", "iv_value", "implied_vol", "y", "target"):
                    work = work.rename(columns={c: "iv"})
                    break

        cols = [c for c in ["date", "delta", "maturity"] if c in work.columns]
        if not isinstance(work.index, pd.MultiIndex) or set(work.index.names) != {
            "date",
            "delta",
            "maturity",
        }:
            if len(cols) == 3:
                work = work[cols + [col for col in work.columns if col not in cols]]
                work = work.set_index(["date", "delta", "maturity"]).sort_index()
            else:
                raise ValueError(
                    "HAR DataFrame must contain columns or index levels: date, delta, maturity"
                )

        if "iv" not in work.columns:
            raise ValueError("HAR DataFrame must contain an 'iv' column.")

        return work.sort_index()

    @staticmethod
    def _to_scalar_series(s: pd.Series) -> pd.Series:
        def _last(v):
            a = np.asarray(v)
            if a.ndim == 0:
                return float(a)
            if a.size == 0:
                return np.nan
            return float(a.ravel()[-1])

        return s.apply(_last)

    def _create_har_features(self, iv_series: pd.Series) -> pd.DataFrame:
        s = self._to_scalar_series(iv_series)
        s = pd.to_numeric(s, errors="coerce")
        s_lag = s.shift(1)  # use only t-1 info
        df = pd.DataFrame({"daily": s_lag})
        df["weekly"] = df["daily"].rolling(window=5, min_periods=5).mean()
        df["monthly"] = df["daily"].rolling(window=22, min_periods=22).mean()
        return df.dropna()

    def fit(self, iv_surface_df: pd.DataFrame):
        iv_surface_df = self._ensure_iv_df(iv_surface_df)
        grouped = iv_surface_df.groupby(["delta", "maturity"])
        for (delta, maturity), group in grouped:
            group = group.sort_index(level="date")
            features = self._create_har_features(group["iv"])
            if len(features) == 0:
                continue

            y = (
                group["iv"]
                .loc[features.index]
                .apply(
                    lambda v: (
                        float(np.asarray(v).ravel()[-1])
                        if np.asarray(v).size
                        else np.nan
                    )
                )
                .astype("float32")
                .values
            )
            X = features.values.astype("float32")

            mask = np.isfinite(y)
            if mask.sum() == 0:
                continue
            X = X[mask]
            y = y[mask]

            if self.use_ols:
                model = LinearRegression()
                model.fit(X, y)

                # print classic OLS summary only once
                if self.print_ols_summary and not self._summary_printed:
                    if sm is None:
                        print("[HAR][OLS] statsmodels not installed; skip summary.")
                    else:
                        try:
                            X_sm = sm.add_constant(X, has_constant="add")
                            res = sm.OLS(y, X_sm).fit()
                            print(
                                f"\n=== OLS summary (delta={delta}, maturity={maturity}) ==="
                            )
                            print(res.summary())
                        except Exception as e:
                            print(f"[HAR][OLS] Could not print summary: {e}")
                    self._summary_printed = True
            else:
                X_tensor = torch.tensor(X)
                y_tensor = torch.tensor(y).unsqueeze(1)
                model = HARNet()
                opt = torch.optim.Adam(model.parameters(), lr=self.lr)
                loss_fn = nn.MSELoss()
                for _ in range(self.epochs):
                    opt.zero_grad()
                    out = model(X_tensor)
                    loss = loss_fn(out, y_tensor)
                    loss.backward()
                    opt.step()

            self.models[(delta, maturity)] = model

    def predict(self, iv_surface_df):
        # Backward-compatible: returns last-step prediction per (delta, maturity)
        iv_surface_df = self._ensure_iv_df(iv_surface_df)
        preds = []
        grouped = iv_surface_df.groupby(["delta", "maturity"])
        for (delta, maturity), group in grouped:
            group = group.sort_index(level="date")
            features = self._create_har_features(group["iv"])
            if len(features) == 0:
                continue
            last_features = features.iloc[[-1]].values.astype("float32")
            model = self.models.get((delta, maturity))
            if model is not None:
                if hasattr(model, "predict"):  # OLS
                    iv_pred = float(model.predict(last_features)[0])
                else:
                    with torch.no_grad():
                        iv_pred = float(model(torch.tensor(last_features)).item())
                preds.append({"delta": delta, "maturity": maturity, "iv_pred": iv_pred})
        return pd.DataFrame(preds).set_index(["delta", "maturity"])

    def predict_on_target(
        self, history_df: pd.DataFrame, target_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Multi-step forecast without look-ahead.
        Each step uses only history plus previously predicted values.
        Returns predictions indexed like target_df (for rows with sufficient history).
        """
        hist = self._ensure_iv_df(history_df)
        tgt = self._ensure_iv_df(target_df)

        preds = []
        for (delta, maturity), tgt_group in tgt.groupby(level=["delta", "maturity"]):
            model = self.models.get((delta, maturity))
            if model is None:
                continue

            try:
                hist_group = hist.xs((delta, maturity), level=("delta", "maturity"))
            except KeyError:
                hist_group = pd.DataFrame({"iv": []})

            s_hist = (
                self._to_scalar_series(hist_group["iv"])
                if len(hist_group)
                else pd.Series(dtype="float64")
            )
            s_work = s_hist.copy()

            tgt_dates = list(tgt_group.index.get_level_values("date").unique().tolist())
            rows = []
            for d in tgt_dates:
                # Add placeholder for d so features use up-to-(d-1) data
                s_aug = pd.concat([s_work, pd.Series([np.nan], index=[d])])
                feats = self._create_har_features(s_aug)
                if d not in feats.index:
                    # Not enough history for weekly/monthly features
                    continue

                x = feats.loc[[d]].values.astype("float32")
                if hasattr(model, "predict"):  # sklearn OLS
                    y_hat = float(model.predict(x)[0])
                else:
                    with torch.no_grad():
                        y_hat = float(model(torch.tensor(x)).item())

                # Commit prediction as if observed at date d
                s_work.at[d] = y_hat
                rows.append((d, delta, maturity, y_hat))

            if rows:
                idx = pd.MultiIndex.from_tuples(
                    [(d, delta, maturity) for (d, _, __, ___) in rows],
                    names=["date", "delta", "maturity"],
                )
                preds.append(pd.DataFrame({"iv_pred": [r[3] for r in rows]}, index=idx))

        if not preds:
            return pd.DataFrame(columns=["iv_pred"], index=tgt.index)

        return pd.concat(preds).sort_index()
