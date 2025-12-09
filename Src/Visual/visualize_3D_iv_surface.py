import torch
import matplotlib.pyplot as plt
import numpy as np
import yaml
from datetime import datetime, timedelta
from matplotlib import animation
import os
from mpl_toolkits.mplot3d import Axes3D


def load_config(config_path: str) -> dict:
    """Load the configuration from the YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)["iv_surface"]


def load_tensor_data(output_path: str) -> dict:
    """Load the preprocessed tensor data."""
    if not os.path.exists(output_path):
        raise FileNotFoundError(f"No tensor file found at {output_path}.")
    return torch.load(output_path)


def plot_3d_surface(index, tensor, x_grid, y_grid, excel_dates, base_date):
    """Plot a single implied volatility surface in 3D."""
    surface = tensor[index, 0].numpy()

    # Create a meshgrid for 3D plotting
    X, Y = np.meshgrid(y_grid, x_grid)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Plot the surface
    surf = ax.plot_surface(X, Y, surface, cmap="plasma", edgecolor="k", alpha=0.8)

    # Add labels and title
    excel_int = excel_dates[index]
    real_date = base_date + timedelta(days=int(excel_int))
    ax.set_title(f"IV Surface {real_date.strftime('%d.%m.%Y')} (Index {index})", pad=20)
    ax.set_xlabel("Maturity (Days)", labelpad=10)
    ax.set_ylabel("Delta", labelpad=10)
    ax.set_zlabel("Implied Volatility", labelpad=10)

    # Set diagonal view
    ax.view_init(elev=30, azim=-45)

    # Add a color bar
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)

    plt.show()


def create_gif(selected_indices, tensor, x_grid, y_grid, excel_dates, base_date):
    """Create a GIF from selected implied volatility surfaces."""
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    def update_frame(idx):
        """Update the frame for the animation."""
        ax.clear()
        surface = tensor[idx, 0].numpy()
        X, Y = np.meshgrid(y_grid, x_grid)

        # Plot the surface
        ax.plot_surface(X, Y, surface, cmap="plasma", edgecolor="k", alpha=0.8)

        # Add labels and title
        excel_int = excel_dates[idx]
        real_date = base_date + timedelta(days=int(excel_int))
        ax.set_title(
            f"IV Surface {real_date.strftime('%d.%m.%Y')} (Index {idx})", pad=20
        )
        ax.set_xlabel("Maturity (Days)", labelpad=10)
        ax.set_ylabel("Delta", labelpad=10)
        ax.set_zlabel("Implied Volatility", labelpad=10)

        # Set diagonal view
        ax.view_init(elev=30, azim=-45)

    ani = animation.FuncAnimation(
        fig, update_frame, frames=selected_indices, interval=800, repeat=False
    )
    os.makedirs("outputs", exist_ok=True)
    ani.save("outputs/iv_3D_surfaces.gif", writer="pillow")
    plt.close()
    print("GIF saved as outputs/iv_3D_surfaces.gif")


if __name__ == "__main__":
    # Load configuration
    config_path = "C:/Users/Masterarbeit/config.yaml"
    config = load_config(config_path)

    # Load tensor data
    data = load_tensor_data(config["output_path"])
    tensor = data["tensor"]
    excel_dates = data["dates"]

    # Convert Excel dates to datetime
    base_date = datetime(1899, 12, 30)
    date_map = {
        base_date + timedelta(days=int(ed)): i for i, ed in enumerate(excel_dates)
    }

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

    # Ask whether to create GIF
    create_gif_flag = (
        input("Create gif from selected surfaces? (yes/no): ").strip().lower() == "yes"
    )

    # Calculate trimmed grid dimensions
    delta_points = (
        config["grid_shape"][0]
        - config.get("trim_delta_top", 0)
        - config.get("trim_delta_bottom", 0)
    )
    maturity_points = (
        config["grid_shape"][1]
        - config.get("trim_maturity_left", 0)
        - config.get("trim_maturity_right", 0)
    )

    # Grid setup with adjusted point counts for trimming
    if config.get("restack_delta", False):
        # Adjust point count for trimmed delta grid
        half_points = delta_points // 2
        # Fixed: Match the same delta order as 2D visualization
        neg_deltas = np.linspace(-0.1, -0.5, half_points)  # More negative values
        pos_deltas = np.linspace(
            0.5, 0.1, half_points
        )  # More positive values, descending
        x_grid = np.concatenate([neg_deltas, pos_deltas])
    else:
        x_grid = np.linspace(*config["delta_range"], delta_points)

    # For maturity grid, adjust the range to match trimmed boundaries
    min_days = config["min_days"]
    max_days = config["max_days"]

    # If we have left/right trimming, adjust the days range accordingly
    if (
        config.get("trim_maturity_left", 0) > 0
        or config.get("trim_maturity_right", 0) > 0
    ):
        full_days = np.linspace(min_days, max_days, config["grid_shape"][1])
        # Get start/end days after trimming
        trim_left = config.get("trim_maturity_left", 0)
        trim_right = config.get("trim_maturity_right", 0)
        if (
            trim_left < len(full_days)
            and config["grid_shape"][1] - trim_right > trim_left
        ):
            min_days = full_days[trim_left]
            max_days = full_days[config["grid_shape"][1] - trim_right - 1]

    y_grid = np.linspace(min_days, max_days, maturity_points)

    print(f"Tensor shape: {tensor.shape}")
    print(f"Delta grid points: {len(x_grid)}")
    print(f"Maturity grid points: {len(y_grid)}")

    # Show or animate selected surfaces
    if create_gif_flag and len(selected_indices) > 1:
        create_gif(selected_indices, tensor, x_grid, y_grid, excel_dates, base_date)
    else:
        for idx in selected_indices:
            plot_3d_surface(idx, tensor, x_grid, y_grid, excel_dates, base_date)
