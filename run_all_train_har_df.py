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
DATA_DIR = "C:/Users/Masterarbeit/Data"


def make_har_config(base_config, pt_file):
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
    config["model"]["type"] = "har"
    config["model"]["use_ols"] = True
    return config


def main():
    with open(CONFIG_PATH, "r") as f:
        base_config = yaml.safe_load(f)

    for pt_file in pt_files:
        print(f"\n=== Training HAR for: {pt_file} ===")
        config = make_har_config(base_config, pt_file)
        tmp_config_path = f"tmp_train_har_{pt_file}.yaml"
        with open(tmp_config_path, "w") as f:
            yaml.dump(config, f)
        try:
            subprocess.run([sys.executable, TRAIN_SCRIPT, tmp_config_path], check=True)
        except Exception as e:
            print(f"Error training HAR for {pt_file}: {e}")
        finally:
            if os.path.exists(tmp_config_path):
                os.remove(tmp_config_path)


if __name__ == "__main__":
    main()
