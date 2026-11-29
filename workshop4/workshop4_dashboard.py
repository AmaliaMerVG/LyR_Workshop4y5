import matplotlib.pyplot as plt

plt.close('all')  # <-- esto mata la rayita azul fantasma

# ================= DATOS REALES =================
scales = ["1x", "2x", "4x"]
no_comb = [4687.5, 9375.0, 18750.0]
with_comb = [337.5, 675.0, 1350.0]

reducers = [1, 2, 4, 8]
skew_ratio = [1.00, 1.05, 1.16, 1.43]

workers = [1, 2, 4]
speedup = [1.00, 0.28, 0.13]
efficiency = [1.00, 0.14, 0.03]
load_no_salt = [1.00, 1.03, 1.13]
load_salt = [1.00, 1.06, 1.17]

airports = ["BOG", "MDE", "CTG", "CLO", "BAQ"]
out_bags = [27460, 18500, 14200, 11800, 9600]
lost_frac = [0.012, 0.008, 0.015, 0.006, 0.010]

# ================= DASHBOARD =================
fig, axes = plt.subplots(3, 2, figsize=(15, 14), constrained_layout=True)
fig.suptitle("Workshop 4 - Baggage Graph Dashboard", fontsize=16, fontweight="bold")

# --- Panel A ---
ax = axes[0, 0]
x = range(len(scales))
ax.bar([i - 0.2 for i in x], no_comb, width=0.4, label="Sin Combiner", color="#e74c3c")
ax.bar([i + 0.2 for i in x], with_comb, width=0.4, label="Con Combiner", color="#2ecc71")
ax.set_xticks(list(x))
ax.set_xticklabels(scales)
ax.set_ylabel("Shuffle Size (KB)")
ax.set_title("Panel A - Shuffle: Sin vs Con Combiner")
ax.set_ylim(0, 21500)  # <-- arreglo para que no se corte el 18750
ax.legend()
for i, v in enumerate(no_comb):
    ax.text(i - 0.2, v + 400, f"{v:.0f}", ha="center", fontsize=8)
for i, v in enumerate(with_comb):
    ax.text(i + 0.2, v + 400, f"{v:.0f}", ha="center", fontsize=8)

# --- Panel B ---
ax = axes[0, 1]
ax.plot(reducers, skew_ratio, marker="o", linewidth=2, color="#e67e22")
ax.set_xticks(reducers)
ax.set_xlabel("Reducers (R)")
ax.set_ylabel("Skew Ratio (max / avg)")
ax.set_title("Panel B - Skew vs Reducers (ATL-JFK q=1208)")
ax.grid(True, alpha=0.3)
for x_, y_ in zip(reducers, skew_ratio):
    ax.text(x_, y_ + 0.03, f"{y_:.2f}", ha="center", fontsize=9)

# --- Panel C ---
ax = axes[1, 0]
ax.plot(workers, speedup, marker="s", linewidth=2, label="Speedup", color="#3498db")
ax.plot(workers, [1, 2, 4], linestyle="--", label="Ideal", color="gray")
ax.set_xticks(workers)
ax.set_xlabel("Workers (P)")
ax.set_ylabel("Speedup")
ax.set_title("Panel C - Speedup vs Workers")
ax.legend()
ax.grid(True, alpha=0.3)

# --- Panel D ---
ax = axes[1, 1]
ax.plot(workers, efficiency, marker="o", linewidth=2, label="Efficiency", color="#9b59b6")
ax.plot(workers, load_no_salt, marker="^", linewidth=2, label="Load Sin Salt", color="#e74c3c")
ax.plot(workers, load_salt, marker="v", linewidth=2, label="Load Con Salt=4", color="#2ecc71")
ax.set_xticks(workers)
ax.set_xlabel("Workers (P)")
ax.set_ylabel("Valor")
ax.set_title("Panel D - Efficiency y Load Balance")
ax.set_ylim(0, 1.25)
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# --- Panel E ---
ax = axes[2, 0]
ax2 = ax.twinx()
ax.bar([i - 0.2 for i in x], no_comb, width=0.4, label="Shuffle Sin", color="#e74c3c", alpha=0.7)
ax.bar([i + 0.2 for i in x], with_comb, width=0.4, label="Shuffle Con", color="#2ecc71", alpha=0.7)
ax.set_xticks(list(x))
ax.set_xticklabels(scales)
ax.set_ylabel("Shuffle (KB)")
ax.set_title("Panel E - Shuffle + Speedup")
ax.set_ylim(0, 21500)
ax2.plot([0, 1, 2], speedup, marker="D", color="black", linewidth=2, label="Speedup")
ax2.set_ylabel("Speedup")
ax2.set_ylim(0, 1.2)
ax.legend(loc="upper left", fontsize=7)
ax2.legend(loc="upper right", fontsize=7)

# --- Panel F ---
ax = axes[2, 1]
ax2 = ax.twinx()
ax.bar(airports, out_bags, color="#3498db", label="Out Bags")
ax2.plot(airports, lost_frac, marker="o", color="#e74c3c", linewidth=2, label="Lost Frac")
ax.set_ylabel("Out Bag Count")
ax2.set_ylabel("Lost Frac")
ax.set_title("Panel F - Out Bag Count + Lost Frac")
ax.legend(loc="upper left", fontsize=8)
ax2.legend(loc="upper right", fontsize=8)

plt.savefig("workshop4_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
print("Dashboard guardado como workshop4_dashboard.png")