import torch
import yaml
import os


def load_config(config_path: str) -> dict:
    """Load the configuration from the YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)["iv_surface"]


def load_tensor_data(output_path: str) -> dict:
    """Load the preprocessed tensor data."""
    if not os.path.exists(output_path):
        raise FileNotFoundError(f"No tensor file found at {output_path}.")
    return torch.load(output_path)


def tensor_inspector(tensor, start_index=0):
    """
    Prints tensors one by one in the console.
    Press Enter to see the next tensor.
    Type Shift+C (capital 'C') to exit.
    """
    idx = start_index
    total = tensor.shape[0]
    print(f"Tensor Inspector started. {total} tensors available.")
    print("Press Enter to show next tensor, Shift+C (capital 'C') to exit.")

    while idx < total:
        user_input = input()
        if user_input == "C":
            print("Exiting Tensor Inspector.")
            break
        print(f"Tensor {idx}:")
        print(tensor[idx])
        idx += 1

    if idx >= total:
        print("No more tensors to display.")


if __name__ == "__main__":
    config_path = "C:/Users/Masterarbeit/config.yaml"
    config = load_config(config_path)
    data = load_tensor_data(config["output_path"])
    tensor = data["tensor"]

    try:
        start_index = int(input("Enter start index: ").strip())
    except Exception:
        start_index = 0

    tensor_inspector(tensor, start_index=start_index)
