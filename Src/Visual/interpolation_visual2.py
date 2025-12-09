import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import Delaunay

# Option to show triangulation
show_triangulation = False

# Meshgrid base
delta_grid = np.linspace(-0.5, 0.5, 10)
tau_grid = np.linspace(16, 360, 18)
delta_mesh, tau_mesh = np.meshgrid(delta_grid, tau_grid)

# Load CSV data
df = pd.read_csv(
    "./Src/Visual/interpol_vis.csv", header=None, names=["delta", "tau", "implied_vola"]
)

# Plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

# 3D scatter plot for CSV points
ax.scatter(df["delta"], df["tau"], df["implied_vola"], c="r", s=30)

if show_triangulation:
    # Delaunay triangulation in (delta, tau)
    points2d = df[["delta", "tau"]].values
    tri = Delaunay(points2d)
    # Plot each triangle
    for simplex in tri.simplices:
        verts = df.iloc[simplex][["delta", "tau", "implied_vola"]].values
        tri_poly = plt.Polygon(
            verts[:, :2], closed=True, fill=None, edgecolor="b", alpha=0.3
        )
        # Plot in 3D
        ax.plot_trisurf(
            verts[:, 0],
            verts[:, 1],
            verts[:, 2],
            color="b",
            alpha=0.15,
            linewidth=0.2,
            edgecolor="b",
        )

ax.set_xlabel("Delta")
ax.set_ylabel("Maturity (Days)")
ax.set_zlabel("Implied Volatility")
# ax.legend()
# plt.tight_layout()
plt.show()
