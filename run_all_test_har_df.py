import os
import yaml
import copy
import subprocess
import sys

# List of (variant, model_folder)
test_runs = [
    ("NAN_custom_value_100_v17_iv_tensor.pt", "20250905_003839"),
    ("NAN_delta_mean_v17_iv_tensor.pt", "20250905_003845"),
    ("NAN_delta_median_v17_iv_tensor.pt", "20250905_003851"),
    ("NAN_global_mean_v17_iv_tensor.pt", "20250905_003858"),
    ("NAN_global_median_v17_iv_tensor.pt", "20250905_003904"),
    ("NAN_nearest_neighbor_v17_iv_tensor.pt", "20250905_003910"),
]

CONFIG_PATH = "config.yaml"
TEST_SCRIPT = os.path.join("Src", "Model", "test2.py")
DATA_DIR = "C:/Users/Masterarbeit/Data"


def make_har_test_config(base_config, pt_file):
    config = copy.deepcopy(base_config)
    prefix = os.path.splitext(pt_file)[0] + "_"
    ds = config["data_split"]
    ds["har_df_test_x_name"] = prefix + "X_test3_df.pkl"
    ds["har_df_test_y_name"] = prefix + "y_test3_df.pkl"
    ds["har_df_dir"] = DATA_DIR
    config["model"]["type"] = "har"
    config["model"]["use_ols"] = True
    config["interactive"] = False  # Always non-interactive for batch
    return config


def main():
    with open(CONFIG_PATH, "r") as f:
        base_config = yaml.safe_load(f)

    for pt_file, model_folder in test_runs:
        print(f"\n=== Testing HAR for: {pt_file} (folder: {model_folder}) ===")
        config = make_har_test_config(base_config, pt_file)
        tmp_config_path = f"tmp_test_har_{pt_file}.yaml"
        with open(tmp_config_path, "w") as f:
            yaml.dump(config, f)
        try:
            base_model_dir = config["output"]["model_dir"]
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
            print(f"Error testing HAR for {pt_file}: {e}")
        finally:
            if os.path.exists(tmp_config_path):
                os.remove(tmp_config_path)


if __name__ == "__main__":
    main()
