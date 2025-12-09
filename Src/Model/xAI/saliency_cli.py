"""
Standalone Interactive CLI for occlusion-based saliency mapping.
- (c) Compute saliency map for CNN/CNN2 models
- (v) Visualize existing occlusion maps
- All-in-one solution - no external occlusion.py needed
"""

import os
import sys
import traceback
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Any, Optional

# Setup paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../"))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

# Import models
try:
    from Src.Model.cnn import CNN
except Exception:
    CNN = None
try:
    from Src.Model.cnn2 import CNN2
except Exception:
    CNN2 = None


def _resolve_path(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p.strip().strip('"').strip("'")))


def _choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_config(config_path: str) -> dict:
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load config: {e}")
        return {}


def _get_available_model_folders(base_dir: str):
    """Get all timestamped model folders from Results/models"""
    if not os.path.exists(base_dir):
        return []
    folders = []
    for item in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, item)
        if os.path.isdir(folder_path) and os.path.exists(
            os.path.join(folder_path, "best_model.pth")
        ):
            folders.append(item)
    return sorted(folders)


def _select_model_folder(base_dir: str) -> Optional[str]:
    """Interactive model folder selection"""
    folders = _get_available_model_folders(base_dir)
    if not folders:
        print(f"[ERROR] No model folders with best_model.pth found in {base_dir}")
        return None

    print(f"\nAvailable model folders in {base_dir}:")
    for i, folder in enumerate(folders, 1):
        print(f"{i:2d}. {folder}")

    try:
        choice = input(f"\nSelect model folder (1-{len(folders)}): ").strip()
        idx = int(choice) - 1
        if 0 <= idx < len(folders):
            return os.path.join(base_dir, folders[idx])
        else:
            print("[ERROR] Invalid selection.")
            return None
    except ValueError:
        print("[ERROR] Please enter a valid number.")
        return None


def _load_checkpoint(model_path: str):
    return torch.load(model_path, map_location="cpu")


def _infer_arch_name_from_ckpt(ckpt):
    """Improved architecture detection from checkpoint"""
    if isinstance(ckpt, dict):
        # Try common architecture keys
        for key in [
            "arch",
            "architecture",
            "model_name",
            "model_class",
            "name",
            "model_type",
        ]:
            v = ckpt.get(key)
            if isinstance(v, str) and v:
                return v

        # Try nested keys in config/hparams
        for key in ["hparams", "hyperparameters", "config", "cfg", "model"]:
            v = ckpt.get(key)
            if isinstance(v, dict):
                for sub in [
                    "arch",
                    "architecture",
                    "model_name",
                    "model_class",
                    "name",
                    "model_type",
                    "type",
                ]:
                    s = v.get(sub)
                    if isinstance(s, str) and s:
                        return s

        # Try to infer from state_dict structure
        state_dict = None
        for k in ["model_state_dict", "state_dict", "weights", "model"]:
            if isinstance(ckpt.get(k), dict):
                state_dict = ckpt[k]
                break

        if state_dict is None and all(
            isinstance(v, torch.Tensor) for v in ckpt.values()
        ):
            state_dict = ckpt

        if state_dict:
            # Check for CNN2-specific layers (encoder/decoder structure)
            cnn2_keys = [
                "enc1_conv",
                "enc2_conv",
                "bottleneck",
                "up1",
                "up2",
                "dec1_conv",
                "dec2_conv",
            ]
            if any(
                any(key in param_name for param_name in state_dict.keys())
                for key in cnn2_keys
            ):
                return "CNN2"

            # Check for simple CNN structure (just conv1, conv2)
            cnn_keys = ["conv1", "conv2"]
            if all(
                any(key in param_name for param_name in state_dict.keys())
                for key in cnn_keys
            ):
                # Make sure it's not CNN2 by checking it doesn't have encoder layers
                if not any("enc1" in param_name for param_name in state_dict.keys()):
                    return "CNN"

    return None


def _is_supported_cnn_arch(name: Optional[str]) -> bool:
    if not name:
        return False
    n = name.lower()
    return ("cnn2" in n) or ("cnn" in n)


def _looks_like_linear(name: Optional[str]) -> bool:
    if not name:
        return False
    n = name.lower()
    return any(tag in n for tag in ["linear", "logistic", "regression", "svm", "mlp"])


def _instantiate_model(arch_name: str, ckpt, device):
    # Find state dict
    state_dict = None
    for k in ["model_state_dict", "state_dict", "weights", "model"]:
        if isinstance(ckpt, dict) and isinstance(ckpt.get(k), dict):
            state_dict = ckpt[k]
            break
    if (
        state_dict is None
        and isinstance(ckpt, dict)
        and all(isinstance(v, torch.Tensor) for v in ckpt.values())
    ):
        state_dict = ckpt

    # Get model class
    cls = None
    lname = arch_name.lower() if arch_name else ""
    if "cnn2" in lname and CNN2 is not None:
        cls = CNN2
    elif "cnn" in lname and CNN is not None:
        cls = CNN
    if cls is None:
        raise RuntimeError(f"Unsupported architecture: {arch_name}")

    # Instantiate model
    try:
        model = cls()
    except Exception as e:
        raise RuntimeError(f"Could not instantiate {cls.__name__}: {e}")

    # Load weights
    if state_dict is not None:
        try:
            model.load_state_dict(state_dict, strict=False)
        except Exception:
            # Try stripping 'model.' prefix
            stripped = {
                k.split("model.", 1)[-1] if k.startswith("model.") else k: v
                for k, v in state_dict.items()
            }
            model.load_state_dict(stripped, strict=False)

    return model.to(device).eval()


def _load_test_data(config):
    """Load test data from config paths"""
    data_split = config.get("data_split", {})
    output_dir = data_split.get("output_dir", "Data/data_splits")
    test_x_path = os.path.join(output_dir, data_split.get("test_x_path", "X_test2.pt"))
    test_y_path = os.path.join(output_dir, data_split.get("test_y_path", "y_test2.pt"))

    # Make paths absolute
    test_x_path = _resolve_path(test_x_path)
    test_y_path = _resolve_path(test_y_path)

    try:
        test_x = torch.load(test_x_path, map_location="cpu")
        test_y = torch.load(test_y_path, map_location="cpu")
        print(f"[INFO] Loaded test data: X={test_x.shape}, y={test_y.shape}")
        return test_x, test_y
    except Exception as e:
        raise RuntimeError(f"Failed to load test data: {e}")


def _save_results(
    importance_map: np.ndarray,
    folder_path: str,
    patch_size: tuple,
    stride: tuple,
    metadata: dict,
):
    """Save occlusion results to multiple formats"""
    base_name = f"occlusion_map_patch{patch_size[0]}x{patch_size[1]}_stride{stride[0]}x{stride[1]}"

    # Save numpy array
    npy_path = os.path.join(folder_path, base_name + ".npy")
    np.save(npy_path, importance_map)

    # Save CSV
    csv_path = os.path.join(folder_path, base_name + ".csv")
    pd.DataFrame(importance_map).to_csv(csv_path, index=False)

    # Save plot
    png_path = os.path.join(folder_path, base_name + ".png")
    plt.figure(figsize=(8, 6))
    plt.imshow(importance_map, cmap="seismic", aspect="auto")  # viridis
    plt.colorbar(label="Importance Score")
    plt.title(f"Occlusion Map (patch={patch_size}, stride={stride})")
    plt.tight_layout()
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close()

    # Save metadata
    full_metadata = {
        "patch_size": list(patch_size),
        "stride": list(stride),
        "grid_shape": list(importance_map.shape),
        "importance_range": [float(importance_map.min()), float(importance_map.max())],
        "mean_importance": float(importance_map.mean()),
        "std_importance": float(importance_map.std()),
    }
    full_metadata.update(metadata)

    yaml_path = os.path.join(folder_path, base_name + ".yaml")
    with open(yaml_path, "w") as f:
        yaml.safe_dump(full_metadata, f)

    print(f"[INFO] Saved: {npy_path}")
    print(f"[INFO] Saved: {csv_path}")
    print(f"[INFO] Saved: {png_path}")
    print(f"[INFO] Saved: {yaml_path}")


def _menu() -> str:
    print("\n" + "=" * 50)
    print("🧠 Occlusion-based Saliency CLI")
    print("=" * 50)
    print("(c) compute saliency map")
    print("(v) visualize existing map")
    print("(e) exit")
    print("=" * 50)
    return input("> ").strip().lower()


def _compute_branch():
    print("\n📂 Model Selection")

    # Get base model directory from config
    try:
        config = _load_config("config.yaml")
        base_dir = config.get("output", {}).get("model_dir", "Results/models")
    except:
        base_dir = "Results/models"

    base_dir = _resolve_path(base_dir)
    folder_path = _select_model_folder(base_dir)
    if not folder_path:
        return

    model_path = os.path.join(folder_path, "best_model.pth")
    config_path = os.path.join(folder_path, "config.yaml")

    # Fallback to root config if not in model folder
    if not os.path.exists(config_path):
        config_path = _resolve_path("config.yaml")
        if not os.path.exists(config_path):
            print("[ERROR] config.yaml not found")
            return

    print(f"[INFO] Using model: {model_path}")
    print(f"[INFO] Using config: {config_path}")

    # Load config and model
    config = _load_config(config_path)
    device = _choose_device()

    try:
        ckpt = _load_checkpoint(model_path)
        arch_name = _infer_arch_name_from_ckpt(ckpt)

        if not _is_supported_cnn_arch(arch_name):
            if _looks_like_linear(arch_name):
                print("❌ Attention: linear-model will not be analysed")
            else:
                print(f"❌ Unsupported architecture: {arch_name or 'Unknown'}")
            return

        print(f"✅ Detected architecture: {arch_name}")
        model = _instantiate_model(arch_name, ckpt, device)

    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    # Load test data
    try:
        test_x, test_y = _load_test_data(config)
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    # Get occlusion parameters from config (with defaults)
    occlusion_config = config.get("occlusion", {})
    patch_size = tuple(occlusion_config.get("patch_size", (3, 3)))
    stride = tuple(occlusion_config.get("stride", (1, 1)))

    print(f"[INFO] Using patch_size={patch_size}, stride={stride}")

    # Create mapper and compute
    try:
        mapper = SimpleOcclusionMapper(model, (test_x, test_y), config, device)
        print("\n🔍 Computing occlusion map...")
        importance_map = mapper.compute_occlusion_map(
            patch_size=patch_size, stride=stride
        )
        print("✅ Occlusion map computed!")

    except Exception as e:
        print(f"[ERROR] Occlusion computation failed: {e}")
        traceback.print_exc()
        return

    # Save results
    try:
        metadata = {
            "model_path": model_path,
            "config_path": config_path,
            "arch": arch_name,
            "device": str(device),
        }
        _save_results(importance_map, folder_path, patch_size, stride, metadata)
        print(f"✅ All results saved to: {folder_path}")

    except Exception as e:
        print(f"[ERROR] Failed to save results: {e}")


def _visualize_branch():
    print("\n🎨 Visualization")
    # Select model folder interactively
    try:
        config = _load_config("config.yaml")
        base_dir = config.get("output", {}).get("model_dir", "Results/models")
    except:
        base_dir = "Results/models"
    base_dir = _resolve_path(base_dir)
    folder_path = _select_model_folder(base_dir)
    if not folder_path:
        return

    # List available occlusion map files (.npy or .csv)
    files = [
        f
        for f in os.listdir(folder_path)
        if f.startswith("occlusion_map") and (f.endswith(".npy") or f.endswith(".csv"))
    ]
    if not files:
        print(f"[ERROR] No occlusion map files found in {folder_path}")
        return

    print("\nAvailable occlusion map files:")
    for i, fname in enumerate(files, 1):
        print(f"{i:2d}. {fname}")

    try:
        choice = input(f"\nSelect occlusion map file (1-{len(files)}): ").strip()
        idx = int(choice) - 1
        if 0 <= idx < len(files):
            fpath = os.path.join(folder_path, files[idx])
        else:
            print("[ERROR] Invalid selection.")
            return
    except ValueError:
        print("[ERROR] Please enter a valid number.")
        return

    # Load parameters from YAML if available
    yaml_path = os.path.splitext(fpath)[0] + ".yaml"
    params = {"grid_shape": (8, 11), "patch_size": (3, 3), "stride": (1, 1)}
    if os.path.isfile(yaml_path):
        try:
            with open(yaml_path, "r") as f:
                data = yaml.safe_load(f)
                for key in ["grid_shape", "patch_size", "stride"]:
                    if key in data:
                        params[key] = tuple(data[key])
        except Exception:
            pass

    print(f"[INFO] Parameters: {params}")

    # Load data
    ext = os.path.splitext(fpath)[1].lower()
    try:
        if ext == ".npy":
            data = np.load(fpath)
        elif ext == ".csv":
            data = pd.read_csv(fpath, header=0).values
        else:
            print("[ERROR] Unsupported file type. Use .npy or .csv")
            return

        # Reshape if needed
        grid_shape = params["grid_shape"]
        if data.ndim == 1 and data.size == (grid_shape[0] * grid_shape[1]):
            data = data.reshape(grid_shape)

    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        return

    # Setup axis labels matching v2_visualize_iv_surface.py
    delta_dim = grid_shape[0]  # 8
    maturity_dim = grid_shape[1]  # 11

    # Delta axis: [-0.1, -0.2, -0.3, -0.4, 0.4, 0.3, 0.2, 0.1]
    half = delta_dim // 2
    neg_deltas = np.linspace(-0.1, -0.4, half)  # [-0.1, -0.2, -0.3, -0.4]
    pos_deltas = np.linspace(0.4, 0.1, delta_dim - half)  # [0.4, 0.3, 0.2, 0.1]
    delta_labels = np.concatenate([neg_deltas, pos_deltas])

    # Maturity axis: 40 to 250 days
    maturity_labels = np.linspace(40, 250, maturity_dim)

    # Visualize
    out_png = os.path.splitext(fpath)[0] + "_heatmap.png"
    try:
        plt.figure(figsize=(10, 6))

        # Display with proper extent mapping
        im = plt.imshow(
            data,
            cmap="seismic",
            aspect="auto",
            origin="upper",  # Match v2 visualization
            extent=(
                float(maturity_labels[0]),  # left (min maturity)
                float(maturity_labels[-1]),  # right (max maturity)
                float(delta_dim - 1),  # bottom (delta index max)
                0.0,  # top (delta index 0)
            ),
        )

        plt.colorbar(im, label="Importance Score")
        # plt.title("Occlusion-based Saliency Map")
        plt.xlabel("Maturity (Days)")
        plt.ylabel("Delta")

        # Set custom tick positions and labels
        # Delta axis (y-axis) - map indices to delta values
        delta_tick_positions = np.arange(delta_dim)
        plt.gca().set_yticks(delta_tick_positions)
        plt.gca().set_yticklabels([f"{d:.1f}" for d in delta_labels])

        # Maturity axis (x-axis) - show evenly spaced maturity values
        maturity_tick_positions = np.linspace(
            maturity_labels[0], maturity_labels[-1], 6
        )
        plt.gca().set_xticks(maturity_tick_positions)
        plt.gca().set_xticklabels([f"{int(m)}" for m in maturity_tick_positions])

        # Add grid for better readability
        plt.gca().grid(alpha=0.3, linestyle="--")

        plt.tight_layout()
        plt.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.show()
        plt.close()
        print(f"✅ Heatmap saved to: {out_png}")

    except Exception as e:
        print(f"[ERROR] Visualization failed: {e}")


class SimpleOcclusionMapper:
    """Standalone occlusion mapper with metrics consistent with test2.py"""

    def __init__(self, model, test_data, config, device="cpu"):
        self.model = model.eval()
        self.test_x, self.test_y = test_data
        self.config = config
        self.device = torch.device(device)
        self.model = self.model.to(self.device)

        # Use same loss function as training (from config)
        train_cfg = config.get("training", {})
        self.loss_name = train_cfg.get("loss_function", "mse").lower()
        self.mape_eps = float(train_cfg.get("mape_epsilon", 1e-8))

    def _compute_loss(self, pred, target):
        """Use same loss computation as training/testing"""
        if self.loss_name == "mae":
            return F.l1_loss(pred, target, reduction="mean")
        elif self.loss_name == "mape":
            # MAPE implementation matching training
            eps_t = torch.tensor(
                self.mape_eps, device=target.device, dtype=target.dtype
            )
            denom = torch.clamp(torch.abs(target) + eps_t, min=self.mape_eps)
            return torch.mean(torch.abs(target - pred) / denom) * 100
        else:
            # Default MSE
            return F.mse_loss(pred, target, reduction="mean")

    def compute_occlusion_map(self, patch_size=(3, 3), stride=(1, 1)):
        """
        Compute occlusion-based saliency map using same metrics as test2.py
        """
        print(f"Computing occlusion map with patch_size={patch_size}, stride={stride}")
        print(f"Using loss function: {self.loss_name}")

        # Move data to device
        test_x = self.test_x.to(self.device)
        test_y = self.test_y.to(self.device)

        # Get baseline prediction using same evaluation approach as test2.py
        with torch.no_grad():
            baseline_pred = self.model(test_x)
            baseline_loss = self._compute_loss(baseline_pred, test_y)

        print(f"Baseline loss ({self.loss_name}): {baseline_loss.item():.6f}")

        # Initialize importance map and count map
        surface_shape = test_x.shape[-2:]  # (8, 11)
        importance_map = torch.zeros(surface_shape, device=self.device)
        count_map = torch.zeros(surface_shape, device=self.device)

        # Generate patch positions
        patch_positions = []
        for i in range(0, surface_shape[0] - patch_size[0] + 1, stride[0]):
            for j in range(0, surface_shape[1] - patch_size[1] + 1, stride[1]):
                patch_positions.append((i, j))

        print(f"Processing {len(patch_positions)} patch positions...")

        # Process each patch position
        for pos_idx, (i, j) in enumerate(tqdm(patch_positions, desc="Occlusion")):
            # Create occluded version
            occluded_x = test_x.clone()

            # Get the patch region
            patch_region = occluded_x[
                :, :, i : i + patch_size[0], j : j + patch_size[1]
            ]

            # Replace with mean of the patch (same occlusion strategy)
            patch_mean = patch_region.mean(dim=(2, 3), keepdim=True)
            occluded_x[:, :, i : i + patch_size[0], j : j + patch_size[1]] = patch_mean

            # Get prediction with occluded input
            with torch.no_grad():
                occluded_pred = self.model(occluded_x)
                occluded_loss = self._compute_loss(occluded_pred, test_y)

            # Calculate importance (loss increase)
            importance = occluded_loss - baseline_loss

            # Add importance to all pixels in this patch
            importance_map[i : i + patch_size[0], j : j + patch_size[1]] += importance
            count_map[i : i + patch_size[0], j : j + patch_size[1]] += 1

        # Average importance by overlap count
        final_importance = importance_map / torch.clamp(count_map, min=1)

        print(
            f"Importance map range: [{final_importance.min().item():.6f}, {final_importance.max().item():.6f}]"
        )
        print(f"Mean importance: {final_importance.mean().item():.6f}")

        return final_importance.cpu().numpy()


def main():
    while True:
        choice = _menu()
        if choice == "c":
            _compute_branch()
        elif choice == "v":
            _visualize_branch()
        elif choice == "e":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please select (c), (v), or (e).")


if __name__ == "__main__":
    main()
