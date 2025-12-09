import os
import yaml
import copy
import subprocess
import sys

pt_files = [
    "NAN_custom_value_100_v17_iv_tensor.pt",
    "NAN_delta_mean_v17_iv_tensor.pt",
    "NAN_delta_median_v17_iv_tensor.pt",
    "NAN_global_mean_v17_iv_tensor.pt",
    "NAN_global_median_v17_iv_tensor.pt",
    "NAN_nearest_neighbor_v17_iv_tensor.pt",
]

CONFIG_PATH = "config.yaml"
TRAIN_SCRIPT = os.path.join("Src", "Model", "train2.py")


def make_config_for_variant(base_config, pt_file, model_type):
    config = copy.deepcopy(base_config)
    prefix = os.path.splitext(pt_file)[0] + "_"
    ds = config["data_split"]

    if model_type in ("cnn", "cnn2"):
        # Use .pt files for splits
        config["iv_surface"]["x_path"] = os.path.join(
            "C:/Users/Masterarbeit/Data", pt_file
        )
        ds["train_x_path"] = prefix + "X_train2.pt"
        ds["train_y_path"] = prefix + "y_train2.pt"
        ds["val_x_path"] = prefix + "X_val2.pt"
        ds["val_y_path"] = prefix + "y_val2.pt"
        ds["test_x_path"] = prefix + "X_test2.pt"
        ds["test_y_path"] = prefix + "y_test2.pt"
        ds["indices_path"] = prefix + "split_indices2.pt"
        # HAR DataFrame names (not used, but keep for completeness)
        ds["har_df_train_x_name"] = prefix + "X_train2_df.pkl"
        ds["har_df_val_x_name"] = prefix + "X_val2_df.pkl"
        ds["har_df_test_x_name"] = prefix + "X_test2_df.pkl"
        ds["har_df_train_y_name"] = prefix + "y_train2_df.pkl"
        ds["har_df_val_y_name"] = prefix + "y_val2_df.pkl"
        ds["har_df_test_y_name"] = prefix + "y_test2_df.pkl"
        config["model"]["type"] = model_type
        config["model"]["use_ols"] = False

    elif model_type == "har_ols":
        # Use .pkl DataFrames for splits
        # (pt file paths can be left as is, they are not used)
        ds["har_df_train_x_name"] = prefix + "X_train2_df.pkl"
        ds["har_df_val_x_name"] = prefix + "X_val2_df.pkl"
        ds["har_df_test_x_name"] = prefix + "X_test2_df.pkl"
        ds["har_df_train_y_name"] = prefix + "y_train2_df.pkl"
        ds["har_df_val_y_name"] = prefix + "y_val2_df.pkl"
        ds["har_df_test_y_name"] = prefix + "y_test2_df.pkl"
        config["model"]["type"] = "har"
        config["model"]["use_ols"] = True

    return config


def main():
    with open(CONFIG_PATH, "r") as f:
        base_config = yaml.safe_load(f)

    for pt_file in pt_files:
        for model_type in ("cnn", "cnn2", "har_ols"):
            print(f"\n=== Training {model_type.upper()} for: {pt_file} ===")
            config = make_config_for_variant(base_config, pt_file, model_type)
            tmp_config_path = f"tmp_train_{model_type}_{pt_file}.yaml"
            with open(tmp_config_path, "w") as f:
                yaml.dump(config, f)
            try:
                subprocess.run(
                    [sys.executable, TRAIN_SCRIPT, tmp_config_path], check=True
                )
            except Exception as e:
                print(f"Error training {model_type} for {pt_file}: {e}")
            finally:
                if os.path.exists(tmp_config_path):
                    os.remove(tmp_config_path)


if __name__ == "__main__":
    main()
