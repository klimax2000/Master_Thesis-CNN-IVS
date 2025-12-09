import os
import yaml
import copy
from Data.split_and_load import split_data_from_config

# List of .pt filenames to process (from your screenshot)
pt_files = [
    "NAN_custom_value_100_v17_iv_tensor.pt",
    "NAN_delta_mean_v17_iv_tensor.pt",
    "NAN_delta_median_v17_iv_tensor.pt",
    "NAN_global_mean_v17_iv_tensor.pt",
    "NAN_global_median_v17_iv_tensor.pt",
    "NAN_nearest_neighbor_v17_iv_tensor.pt",
]

# Path to your main config file
CONFIG_PATH = "config.yaml"


def make_custom_config(base_config, pt_file):
    """Return a config dict with iv_surface/x_path and all output names adapted to pt_file."""
    config = copy.deepcopy(base_config)
    # Set the tensor file to use
    config["iv_surface"]["x_path"] = os.path.join(
    "C:/Users/Masterarbeit/Data", pt_file
    )
    # Use the pt_file as a prefix for all output files
    prefix = os.path.splitext(pt_file)[0] + "_"
    ds = config["data_split"]
    ds["train_x_path"] = prefix + "X_train2.pt"
    ds["train_y_path"] = prefix + "y_train2.pt"
    ds["val_x_path"] = prefix + "X_val2.pt"
    ds["val_y_path"] = prefix + "y_val2.pt"
    ds["test_x_path"] = prefix + "X_test2.pt"
    ds["test_y_path"] = prefix + "y_test2.pt"
    ds["indices_path"] = prefix + "split_indices2.pt"
    ds["har_df_train_x_name"] = prefix + "X_train2_df.pkl"
    ds["har_df_val_x_name"] = prefix + "X_val2_df.pkl"
    ds["har_df_test_x_name"] = prefix + "X_test2_df.pkl"
    ds["har_df_train_y_name"] = prefix + "y_train2_df.pkl"
    ds["har_df_val_y_name"] = prefix + "y_val2_df.pkl"
    ds["har_df_test_y_name"] = prefix + "y_test2_df.pkl"
    return config


def main():
    # Load base config
    with open(CONFIG_PATH, "r") as f:
        base_config = yaml.safe_load(f)

    for pt_file in pt_files:
        print(f"\n=== Processing: {pt_file} ===")
        config = make_custom_config(base_config, pt_file)
        # Save to a temporary config file
        tmp_config_path = f"tmp_config_{pt_file}.yaml"
        with open(tmp_config_path, "w") as f:
            yaml.dump(config, f)
        # Run the split
        try:
            split_data_from_config(tmp_config_path)
        except Exception as e:
            print(f"Error processing {pt_file}: {e}")
        # Clean up temp config
        os.remove(tmp_config_path)


if __name__ == "__main__":
    main()
