import os
import torch
import numpy as np
import pandas as pd
import re

# List of .pt filenames to process
pt_files = [
    "NAN_custom_value_100_v17_iv_tensor.pt",
    "NAN_delta_mean_v17_iv_tensor.pt",
    "NAN_delta_median_v17_iv_tensor.pt",
    "NAN_global_mean_v17_iv_tensor.pt",
    "NAN_global_median_v17_iv_tensor.pt",
    "NAN_nearest_neighbor_v17_iv_tensor.pt",
]

DATA_DIR = "C:/Users/Masterarbeit/Data"


def process_tensor_file(pt_file):
    tensor_path = os.path.join(DATA_DIR, pt_file)
    blob = torch.load(tensor_path)
    tensor = blob["tensor"]  # shape: [N, 1, D, M]
    dates = np.asarray(blob["dates"]).reshape(-1)
    N, C, D, M = tensor.shape
    assert C == 1, "Expected single channel"

    # Flatten each [D, M] grid into a row, columns are IV_(i,j)
    data = []
    for i in range(N):
        grid = tensor[i, 0]  # shape: [D, M]
        flat = grid.cpu().numpy().reshape(-1)
        data.append(flat)

    iv_cols = [f"IV_({i+1},{j+1})" for i in range(D) for j in range(M)]
    df = pd.DataFrame(data, columns=iv_cols)
    df.insert(0, "date", dates)

    def iv_key(col):
        m = re.match(r"IV_\((\d+),(\d+)\)", col)
        return (int(m.group(1)), int(m.group(2))) if m else (999, 999)

    iv_cols_sorted = sorted(iv_cols, key=iv_key)

    for col in iv_cols_sorted:
        df[f"w{col[1:]}"] = df[col].rolling(window=5, min_periods=5).mean()
        df[f"m{col[1:]}"] = df[col].rolling(window=22, min_periods=22).mean()

    new_cols = ["date"] + iv_cols_sorted
    for col in iv_cols_sorted:
        new_cols.append(f"w{col[1:]}")
        new_cols.append(f"m{col[1:]}")

    df = df[new_cols]
    df = df.fillna(0)

    feature_cols = []
    for col in iv_cols_sorted:
        feature_cols.append(col)
        feature_cols.append(f"w{col[1:]}")
        feature_cols.append(f"m{col[1:]}")

    target_cols = iv_cols_sorted

    df_features = df[feature_cols].shift(1)
    df_target = df[target_cols].copy()
    df_features = df_features.dropna().reset_index(drop=True)
    df_target = df_target.loc[1:].reset_index(drop=True)
    date_col = df["date"].iloc[1:].reset_index(drop=True)

    target_renamed = {col: f"y_{col[3:]}" for col in target_cols}
    feature_renamed = {}
    for col in iv_cols_sorted:
        feature_renamed[col] = f"Xd_{col[3:]}"
        feature_renamed[f"w{col[1:]}"] = f"Xw_{col[3:]}"
        feature_renamed[f"m{col[1:]}"] = f"Xm_{col[3:]}"
    df_features = df_features.rename(columns=feature_renamed)
    df_target = df_target.rename(columns=target_renamed)

    df_combined = pd.concat([date_col, df_target, df_features], axis=1)
    df_combined = df_combined.rename(columns={"date": "date"})

    prefix = os.path.splitext(pt_file)[0]
    combined_out_path = os.path.join(DATA_DIR, f"{prefix}_df_combined.pkl")
    features_out_path = os.path.join(DATA_DIR, f"{prefix}_df_features.pkl")
    target_out_path = os.path.join(DATA_DIR, f"{prefix}_df_target.pkl")

    df_combined.to_pickle(combined_out_path)
    df_features.to_pickle(features_out_path)
    df_target.to_pickle(target_out_path)

    print(f"Processed {pt_file}: combined shape {df_combined.shape}")


def main():
    for pt_file in pt_files:
        print(f"\n=== Processing tensor to DataFrame for: {pt_file} ===")
        try:
            process_tensor_file(pt_file)
        except Exception as e:
            print(f"Error processing {pt_file}: {e}")


if __name__ == "__main__":
    main()
