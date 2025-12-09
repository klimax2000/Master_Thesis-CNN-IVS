import torch
import numpy as np
import pandas as pd
import re

# --- Load tensor and flatten to DataFrame ---
tensor_path = (
    "C:/Users/vince/Desktop/Lernumgebung/UR/Masterarbeit/Data/v17_iv_tensor.pt"
)
blob = torch.load(tensor_path)
tensor = blob["tensor"]  # shape: [N, 1, D, M]
dates = np.asarray(blob["dates"]).reshape(-1)
N, C, D, M = tensor.shape
assert C == 1, "Expected single channel"

# Flatten each [D, M] grid into a row, columns are IV_(i,j)
data = []
for i in range(N):
    grid = tensor[i, 0]  # shape: [D, M]
    flat = grid.cpu().numpy().reshape(-1)  # row-major flatten
    data.append(flat)

# Build column names: IV_(i,j) with i=1..D, j=1..M
iv_cols = [f"IV_({i+1},{j+1})" for i in range(D) for j in range(M)]
df = pd.DataFrame(data, columns=iv_cols)
df.insert(0, "date", dates)


# --- Add rolling features ---
def iv_key(col):
    m = re.match(r"IV_\((\d+),(\d+)\)", col)
    return (int(m.group(1)), int(m.group(2))) if m else (999, 999)


iv_cols_sorted = sorted(iv_cols, key=iv_key)

for col in iv_cols_sorted:
    df[f"w{col[1:]}"] = df[col].rolling(window=5, min_periods=5).mean()
    df[f"m{col[1:]}"] = df[col].rolling(window=22, min_periods=22).mean()

# Build new column order: date, IV(1,1), ..., IV(8,11), wIV(1,1), mIV(1,1), ..., wIV(8,11), mIV(8,11)
new_cols = ["date"] + iv_cols_sorted
for col in iv_cols_sorted:
    new_cols.append(f"w{col[1:]}")
    new_cols.append(f"m{col[1:]}")

df = df[new_cols]

# --- Fill NaN with 0 before shifting ---
nan_count_before = df.isna().sum().sum()
print(f"Number of NaN values to be filled with zeros: {nan_count_before}")
df = df.fillna(0)

# --- Shift features by 1 to align X_t with y_{t+1} ---
# Features: all columns except date and the first 88 IV columns
feature_cols = []
for col in iv_cols_sorted:
    feature_cols.append(col)
    feature_cols.append(f"w{col[1:]}")
    feature_cols.append(f"m{col[1:]}")

# The first 88 columns after 'date' are the targets (IV(1,1)...IV(8,11))
target_cols = iv_cols_sorted

# Prepare features DataFrame (shifted)
df_features = df[feature_cols].shift(1)

# Prepare target DataFrame (not shifted)
df_target = df[target_cols].copy()

# Drop rows with NaN (from shift)
df_features = df_features.dropna().reset_index(drop=True)
df_target = df_target.loc[1:].reset_index(drop=True)  # align with shifted features
date_col = df["date"].iloc[1:].reset_index(drop=True)

# --- Rename columns as requested ---
# Target columns: y_(i,j)
target_renamed = {col: f"y_{col[3:]}" for col in target_cols}
# Feature columns: Xd_(i,j), Xw_(i,j), Xm_(i,j)
feature_renamed = {}
for col in iv_cols_sorted:
    feature_renamed[col] = f"Xd_{col[3:]}"
    feature_renamed[f"w{col[1:]}"] = f"Xw_{col[3:]}"
    feature_renamed[f"m{col[1:]}"] = f"Xm_{col[3:]}"
df_features = df_features.rename(columns=feature_renamed)
df_target = df_target.rename(columns=target_renamed)

# --- Combine into one DataFrame ---
df_combined = pd.concat([date_col, df_target, df_features], axis=1)
df_combined = df_combined.rename(columns={"date": "date"})

# Save combined DataFrame
combined_out_path = (
    "C:/Users/vince/Desktop/Lernumgebung/UR/Masterarbeit/Data/v17_iv_df_combined.pkl"
)
df_combined.to_pickle(combined_out_path)

# Save features and target DataFrames as before
features_out_path = (
    "C:/Users/vince/Desktop/Lernumgebung/UR/Masterarbeit/Data/v17_iv_df_features.pkl"
)
target_out_path = (
    "C:/Users/vince/Desktop/Lernumgebung/UR/Masterarbeit/Data/v17_iv_df_target.pkl"
)

df_features.to_pickle(features_out_path)
df_target.to_pickle(target_out_path)

print("Combined DataFrame shape:", df_combined.shape)
print("First row of combined DataFrame (column names and values):")
with pd.option_context("display.max_columns", None):
    print(df_combined.iloc[0])
