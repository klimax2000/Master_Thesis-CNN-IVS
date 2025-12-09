import torch
import matplotlib.pyplot as plt
import numpy as np
import yaml
from datetime import datetime, timedelta
from matplotlib import animation
import os

# Load config
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)["iv_surface"]

data = torch.load(config["output_path"])
tensor = data["tensor"]
excel_dates = data["dates"]

# Convert excel dates to datetime
base_date = datetime(1899, 12, 30)
date_map = {base_date + timedelta(days=int(ed)): i for i, ed in enumerate(excel_dates)}

# Ask user for input mode
input_mode = (
    input("Enter 'date' to select by date or 'index' to select by index: ")
    .strip()
    .lower()
)
selected_indices = []

if input_mode == "date":
    date_input = input(
        "Enter a date (DD.MM.YYYY), list (space separated), or range (DD.MM.YYYY-DD.MM.YYYY): "
    ).strip()
    parsed_dates = []
    for part in date_input.split():
        if "-" in part:
            start_str, end_str = part.split("-")
            start = datetime.strptime(start_str.strip(), "%d.%m.%Y")
            end = datetime.strptime(end_str.strip(), "%d.%m.%Y")
            current = start
            while current <= end:
                parsed_dates.append(current)
                current += timedelta(days=1)
        else:
            parsed_dates.append(datetime.strptime(part.strip(), "%d.%m.%Y"))

    selected_indices = [date_map[dt] for dt in parsed_dates if dt in date_map]

elif input_mode == "index":
    index_input = input(
        "Enter a single index or multiple indices (space separated or range i.e. 5-10): "
    ).strip()
    for part in index_input.split():
        if "-" in part:
            start, end = map(int, part.split("-"))
            selected_indices.extend(list(range(start, end + 1)))
        else:
            idx = int(part)
            if 0 <= idx < len(tensor):
                selected_indices.append(idx)

if not selected_indices:
    raise ValueError("No matching indices found in tensor data.")

# Ask whether to create gif
create_gif = (
    input("Create gif from selected surfaces? (yes/no): ").strip().lower() == "yes"
)

# Simple grid setup - read tensor dimensions and create appropriate labels
tensor_shape = tensor.shape  # [batch, channels, delta_dim, maturity_dim]
delta_dim = tensor_shape[2]
maturity_dim = tensor_shape[3]

# Create axis labels based on your restacking structure
# Delta axis: [-0.1, -0.2, -0.3, -0.4, 0.4, 0.3, 0.2, 0.1] (example for 8 levels)
half = delta_dim // 2
neg_deltas = np.linspace(-0.1, -0.4, half)  # [-0.1, -0.2, -0.3, -0.4]
pos_deltas = np.linspace(
    0.4, 0.1, delta_dim - half
)  # [0.4, 0.3, 0.2, 0.1] - CORRECT ORDER
delta_labels = np.concatenate([neg_deltas, pos_deltas])

# Maturity axis: simple linear spacing
maturity_labels = np.linspace(40, 250, maturity_dim)

# Visualization config
PLOT_CONFIG = {
    "figsize": (12, 8),
    "cmap": "viridis",
    "colorbar_label": "Implied Volatility",
    "title_fontsize": 14,
    "axis_fontsize": 12,
    "tick_fontsize": 10,
    "delta_label": "Delta",
    "maturity_label": "Maturity (Days)",
    "animation_interval": 800,
    "dpi": 150,
}


def plot_surface(index, show=True, save=False, custom_filename=None):
    # Read tensor as-is without any modifications
    surface = tensor[index, 0].numpy()  # Shape: [delta_dim, maturity_dim]

    fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"])

    # Display surface with proper extent mapping
    cax = ax.imshow(
        surface,
        aspect="auto",
        origin="upper",  # Changed from "lower" to "upper"
        cmap=PLOT_CONFIG["cmap"],
        extent=[
            maturity_labels[0],  # left (min maturity)
            maturity_labels[-1],  # right (max maturity)
            delta_dim - 1,  # bottom (delta index max)
            0,  # top (delta index 0)
        ],
    )

    # Colorbar
    cbar = plt.colorbar(cax, label=PLOT_CONFIG["colorbar_label"])
    cbar.ax.tick_params(labelsize=PLOT_CONFIG["tick_fontsize"])

    # Date information
    excel_int = excel_dates[index]
    real_date = base_date + timedelta(days=int(excel_int))
    ax.set_title(
        f"IV Surface {real_date.strftime('%d.%m.%Y')} (Index {index})",
        fontsize=PLOT_CONFIG["title_fontsize"],
    )

    # Set axis labels
    ax.set_xlabel(PLOT_CONFIG["maturity_label"], fontsize=PLOT_CONFIG["axis_fontsize"])
    ax.set_ylabel(PLOT_CONFIG["delta_label"], fontsize=PLOT_CONFIG["axis_fontsize"])

    # Set custom tick positions and labels - FIXED
    # Delta axis (y-axis) - map indices to delta values
    delta_tick_positions = np.arange(delta_dim)
    ax.set_yticks(delta_tick_positions)
    ax.set_yticklabels([f"{d:.1f}" for d in delta_labels])

    # Maturity axis (x-axis) - show evenly spaced maturity values
    maturity_tick_positions = np.linspace(maturity_labels[0], maturity_labels[-1], 6)
    ax.set_xticks(maturity_tick_positions)
    ax.set_xticklabels([f"{int(m)}" for m in maturity_tick_positions])

    # Styling
    ax.tick_params(axis="both", which="major", labelsize=PLOT_CONFIG["tick_fontsize"])
    ax.grid(alpha=0.3, linestyle="--")

    plt.tight_layout()

    # Save if requested
    if save:
        os.makedirs("outputs", exist_ok=True)
        if custom_filename:
            filename = custom_filename
        else:
            filename = f"iv_surface_{real_date.strftime('%Y%m%d')}.png"
        save_path = os.path.join("outputs", filename)
        plt.savefig(save_path, dpi=PLOT_CONFIG["dpi"])
        print(f"Saved figure to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig, ax


# Show or animate selected surfaces
if create_gif and len(selected_indices) > 1:
    fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"])

    # Set up the plot formatting
    ax.set_xlabel(PLOT_CONFIG["maturity_label"], fontsize=PLOT_CONFIG["axis_fontsize"])
    ax.set_ylabel(PLOT_CONFIG["delta_label"], fontsize=PLOT_CONFIG["axis_fontsize"])
    ax.tick_params(axis="both", which="major", labelsize=PLOT_CONFIG["tick_fontsize"])

    # Set tick positions and labels
    delta_tick_positions = np.arange(delta_dim)
    ax.set_yticks(delta_tick_positions)
    ax.set_yticklabels([f"{d:.1f}" for d in delta_labels])

    maturity_tick_positions = np.linspace(maturity_labels[0], maturity_labels[-1], 6)
    ax.set_xticks(maturity_tick_positions)
    ax.set_xticklabels([f"{int(m)}" for m in maturity_tick_positions])

    # Create initial plot for colorbar
    temp_surface = tensor[selected_indices[0], 0].numpy()
    im = ax.imshow(
        temp_surface,
        aspect="auto",
        origin="upper",  # Changed from "lower" to "upper"
        cmap=PLOT_CONFIG["cmap"],
        extent=[
            maturity_labels[0],
            maturity_labels[-1],
            delta_dim - 1,
            0,
        ],  # Flipped extent
        animated=True,
    )
    cbar = plt.colorbar(im)
    cbar.set_label(PLOT_CONFIG["colorbar_label"], fontsize=PLOT_CONFIG["axis_fontsize"])

    ax.grid(alpha=0.3, linestyle="--")

    # Animation frames
    ims = []
    for idx in selected_indices:
        surface = tensor[idx, 0].numpy()
        im = ax.imshow(
            surface,
            aspect="auto",
            origin="upper",  # Changed from "lower" to "upper"
            cmap=PLOT_CONFIG["cmap"],
            extent=[
                maturity_labels[0],
                maturity_labels[-1],
                delta_dim - 1,
                0,
            ],  # Flipped extent
            animated=True,
        )
        real_date = base_date + timedelta(days=int(excel_dates[idx]))
        title = ax.text(
            0.5,
            1.05,
            f"{real_date.strftime('%d.%m.%Y')} (Index {idx})",
            size=PLOT_CONFIG["title_fontsize"],
            ha="center",
            transform=ax.transAxes,
        )
        ims.append([im, title])

    plt.tight_layout()
    ani = animation.ArtistAnimation(
        fig, ims, interval=PLOT_CONFIG["animation_interval"], blit=True
    )

    # Save animation
    os.makedirs("outputs", exist_ok=True)
    out_base = os.path.splitext(os.path.basename(config["output_path"]))[0]
    gif_name = f"iv_surfaces_{out_base}.gif"
    gif_path = os.path.join("outputs", gif_name)
    ani.save(gif_path, writer="pillow", dpi=PLOT_CONFIG["dpi"])
    plt.close()
    print(f"GIF saved as {gif_path}")
else:
    # Single plot display
    for idx in selected_indices:
        plot_surface(idx, save=True)
