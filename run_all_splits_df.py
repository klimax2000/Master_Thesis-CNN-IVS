import os
import yaml
import copy
import subprocess

# List of .pt filenames to process
pt_files = [
    "NAN_custom_value_100_v17_iv_tensor.pt",
    "NAN_delta_mean_v17_iv_tensor.pt",
    "NAN_delta_median_v17_iv_tensor.pt",
    "NAN_global_mean_v17_iv_tensor.pt",
    "NAN_global_median_v17_iv_tensor.pt",
    "NAN_nearest_neighbor_v17_iv_tensor.pt",
]

CONFIG_PATH = "config.yaml"
DATA_DIR = "C:/Users/Masterarbeit/Data"


def make_custom_config(base_config, pt_file):
    config = copy.deepcopy(base_config)
    prefix = os.path.splitext(pt_file)[0] + "_"
    ds = config["data_split"]
    ds["har_df_train_x_name"] = prefix + "X_train3_df.pkl"
    ds["har_df_val_x_name"] = prefix + "X_val3_df.pkl"
    ds["har_df_test_x_name"] = prefix + "X_test3_df.pkl"
    ds["har_df_train_y_name"] = prefix + "y_train3_df.pkl"
    ds["har_df_val_y_name"] = prefix + "y_val3_df.pkl"
    ds["har_df_test_y_name"] = prefix + "y_test3_df.pkl"
    ds["har_df_dir"] = DATA_DIR
    iv = config["iv_surface"]
    iv["y_target_df"] = os.path.join(DATA_DIR, f"{prefix}df_target.pkl")
    iv["X_features_df"] = os.path.join(DATA_DIR, f"{prefix}df_features.pkl")
    return config


def main():
    with open(CONFIG_PATH, "r") as f:
        base_config = yaml.safe_load(f)

    for pt_file in pt_files:
        print(f"\n=== Splitting DataFrames for: {pt_file} ===")
        config = make_custom_config(base_config, pt_file)
        tmp_config_path = f"tmp_split_df_config_{pt_file}.yaml"
        with open(tmp_config_path, "w") as f:
            yaml.dump(config, f)
        # Call Split_DF.py as a subprocess, passing the config path
        try:
            # Move config.yaml out of the way, use temp config as config.yaml
            if os.path.exists("config.yaml"):
                os.rename("config.yaml", "config_backup.yaml")
            os.rename(tmp_config_path, "config.yaml")
            subprocess.run(
                ["python", os.path.join(DATA_DIR, "Split_DF.py")], check=True
            )
        except Exception as e:
            print(f"Error processing {pt_file}: {e}")
        finally:
            # Restore config.yaml and clean up
            if os.path.exists("config.yaml"):
                os.remove("config.yaml")
            if os.path.exists("config_backup.yaml"):
                os.rename("config_backup.yaml", "config.yaml")
            if os.path.exists(tmp_config_path):
                os.remove(tmp_config_path)


if __name__ == "__main__":
    main()
