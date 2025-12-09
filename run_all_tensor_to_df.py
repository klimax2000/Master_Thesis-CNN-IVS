import os
import yaml
import copy
from Data.Archive.tensor_to_df import main as tensor_to_df_main

# List of .pt filenames to process (from your screenshot)
pt_files = [
    "NAN_custom_value_100_v17_iv_tensor.pt",
    "NAN_delta_mean_v17_iv_tensor.pt",
    "NAN_delta_median_v17_iv_tensor.pt",
    "NAN_global_mean_v17_iv_tensor.pt",
    "NAN_global_median_v17_iv_tensor.pt",
    "NAN_nearest_neighbor_v17_iv_tensor.pt",
]

CONFIG_PATH = "config.yaml"


def make_custom_config(base_config, pt_file):
    config = copy.deepcopy(base_config)
    config["iv_surface"]["x_path"] = os.path.join(
    "C:/Users/Masterarbeit/Data", pt_file
    )
    config["iv_surface"]["output_path"] = config["iv_surface"]["x_path"]
    prefix = os.path.splitext(pt_file)[0] + "_"
    ds = config["data_split"]
    ds["har_df_train_x_name"] = prefix + "X_train2_df.pkl"
    ds["har_df_val_x_name"] = prefix + "X_val2_df.pkl"
    ds["har_df_test_x_name"] = prefix + "X_test2_df.pkl"
    ds["har_df_train_y_name"] = prefix + "y_train2_df.pkl"
    ds["har_df_val_y_name"] = prefix + "y_val2_df.pkl"
    ds["har_df_test_y_name"] = prefix + "y_test2_df.pkl"
    return config


def main():
    with open(CONFIG_PATH, "r") as f:
        base_config = yaml.safe_load(f)

    for pt_file in pt_files:
        print(f"\n=== Translating tensor to DataFrame for: {pt_file} ===")
        config = make_custom_config(base_config, pt_file)
        tmp_config_path = f"tmp_tensor_to_df_{pt_file}.yaml"
        with open(tmp_config_path, "w") as f:
            yaml.dump(config, f)
        # Patch config.yaml path for tensor_to_df.py
        try:
            os.rename("config.yaml", "config_backup.yaml")
            os.rename(tmp_config_path, "config.yaml")
            tensor_to_df_main()
        except Exception as e:
            print(f"Error processing {pt_file}: {e}")
        finally:
            if os.path.exists("config.yaml"):
                os.remove("config.yaml")
            if os.path.exists("config_backup.yaml"):
                os.rename("config_backup.yaml", "config.yaml")
            if os.path.exists(tmp_config_path):
                os.remove(tmp_config_path)


if __name__ == "__main__":
    main()
