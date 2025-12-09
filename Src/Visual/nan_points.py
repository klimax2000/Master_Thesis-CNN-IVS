import matplotlib.pyplot as plt

# Strategies and their total points
strategies = ["IVSMedian", "Zero", "δMean", "NN", "δMedian", "IVSMean", "Hundred"]
points_total = [24, 20, 16, 13, 8, 4, 0]

fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=False)
ax.bar(strategies, points_total, color="black")
ax.set_xlabel("NaN Treatment Strategy")
ax.set_ylabel("Total Points")

# Besser lesbare, nicht abgeschnittene Labels
ax.set_xticklabels(strategies, rotation=45, ha="right")

# Genug Platz unten reservieren
fig.subplots_adjust(bottom=0.28)

# Alternative statt subplots_adjust:
# plt.tight_layout()
# oder fig = plt.figure(constrained_layout=True)

plt.show()
