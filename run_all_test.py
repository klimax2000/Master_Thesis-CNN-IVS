import os
import yaml
import copy
import subprocess
import sys

# List of (variant, model_type, model_folder)
test_runs = [
    ("NAN_custom_value_100_v17_iv_tensor.pt", "cnn", "20250830_230916"),
    ("NAN_custom_value_100_v17_iv_tensor.pt", "cnn2", "20250830_231053"),
    ("NAN_custom_value_100_v17_iv_tensor.pt", "har_ols", "20250830_231143"),
    ("NAN_delta_mean_v17_iv_tensor.pt", "cnn", "20250830_231845"),
    ("NAN_delta_mean_v17_iv_tensor.pt", "cnn2", "20250830_231926"),
    ("NAN_delta_mean_v17_iv_tensor.pt", "har_ols", "20250830_232033"),
    ("NAN_delta_median_v17_iv_tensor.pt", "cnn", "20250830_232648"),
    ("NAN_delta_median_v17_iv_tensor.pt", "cnn2", "20250830_232718"),
    ("NAN_delta_median_v17_iv_tensor.pt", "har_ols", "20250830_232814"),
    ("NAN_global_mean_v17_iv_tensor.pt", "cnn", "20250830_233412"),
    ("NAN_global_mean_v17_iv_tensor.pt", "cnn2", "20250830_233444"),
    ("NAN_global_mean_v17_iv_tensor.pt", "har_ols", "20250830_233531"),
    ("NAN_global_median_v17_iv_tensor.pt", "cnn", "20250830_234117"),
    ("NAN_global_median_v17_iv_tensor.pt", "cnn2", "20250830_234149"),
    ("NAN_global_median_v17_iv_tensor.pt", "har_ols", "20250830_234232"),
    ("NAN_nearest_neighbor_v17_iv_tensor.pt", "cnn", "20250830_234817"),
    ("NAN_nearest_neighbor_v17_iv_tensor.pt", "cnn2", "20250830_234848"),
    ("NAN_nearest_neighbor_v17_iv_tensor.pt", "har_ols", "20250830_234943"),
]

CONFIG_PATH = "config.yaml"
TEST_SCRIPT = os.path.join("Src", "Model", "test2.py")


def make_config_for_variant(base_config, pt_file, model_type):
    config = copy.deepcopy(base_config)
    prefix = os.path.splitext(pt_file)[0] + "_"
    ds = config["data_split"]

    if model_type in ("cnn", "cnn2"):
        # Use .pt files for splits
        ds["test_x_path"] = prefix + "X_test2.pt"
        ds["test_y_path"] = prefix + "y_test2.pt"
        # HAR DataFrame names (not used, but keep for completeness)
        ds["har_df_test_x_name"] = prefix + "X_test2_df.pkl"
        ds["har_df_test_y_name"] = prefix + "y_test2_df.pkl"
        config["model"]["type"] = model_type
        config["model"]["use_ols"] = False

    elif model_type == "har_ols":
        # Use .pkl DataFrames for splits
        ds["har_df_test_x_name"] = prefix + "X_test2_df.pkl"
        ds["har_df_test_y_name"] = prefix + "y_test2_df.pkl"
        config["model"]["type"] = "har"
        config["model"]["use_ols"] = True

    return config


def main():
    with open(CONFIG_PATH, "r") as f:
        base_config = yaml.safe_load(f)

    for pt_file, model_type, model_folder in test_runs:
        print(
            f"\n=== Testing {model_type.upper()} for: {pt_file} (folder: {model_folder}) ==="
        )
        config = make_config_for_variant(base_config, pt_file, model_type)
        tmp_config_path = f"tmp_test_{model_type}_{pt_file}.yaml"
        with open(tmp_config_path, "w") as f:
            yaml.dump(config, f)
        try:
            # Get the base model directory from config
            base_model_dir = config["output"]["model_dir"]
            # Compose the full path to the model folder
            model_folder_path = os.path.join(base_model_dir, model_folder)
            subprocess.run(
                [
                    sys.executable,
                    TEST_SCRIPT,
                    "--config",
                    tmp_config_path,
                    "--model-folder",
                    model_folder_path,
                ],
                check=True,
            )
        except Exception as e:
            print(f"Error testing {model_type} for {pt_file}: {e}")
        finally:
            if os.path.exists(tmp_config_path):
                os.remove(tmp_config_path)


if __name__ == "__main__":
    main()
