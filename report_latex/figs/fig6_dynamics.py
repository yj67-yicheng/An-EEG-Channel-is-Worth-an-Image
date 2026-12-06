import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID, BLUE, GRAY = "#1d1f24", "#5a5f6b", "#e3e5ea", "#257de0", "#8a8f99"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "text.color": INK})
d = json.load(open("ft_history.json"))
names = {"faced": "FACED", "physionet_mi": "PhysioNet-MI", "mentalarithmetic": "MentalArithmetic", "tuab": "TUAB"}
mlab = {"cohen_kappa": "val. Cohen's $\\kappa$", "auroc": "val. AUROC"}
fig, axs = plt.subplots(2, 4, figsize=(7.1, 2.9), sharex="col", gridspec_kw=dict(hspace=0.12, wspace=0.6))
for j, (k, n) in enumerate(names.items()):
    r = d[k]; ep = [h[0] for h in r["hist"]]
    a, b = axs[0, j], axs[1, j]
    a.plot(ep, [h[1] for h in r["hist"]], color=GRAY, lw=1.6)
    b.plot(ep, [h[2] for h in r["hist"]], color=BLUE, lw=1.6, marker="o", ms=2.5)
    b.axvline(r["best_epoch"], color=INK2, lw=0.8, ls=":")
    b.axhline(r["test"], color=INK, lw=0.9, ls="--")
    a.set_title(n, fontsize=8.5, loc="left")
    if j == 0: a.set_ylabel("train loss"); 
    b.set_ylabel(mlab[r["metric"]])
    b.set_xlabel("epoch")
    for ax in (a, b): ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=GRAY, lw=1.6), Line2D([], [], color=BLUE, lw=1.6, marker="o", ms=2.5),
            Line2D([], [], color=INK2, lw=0.8, ls=":"), Line2D([], [], color=INK, lw=0.9, ls="--")],
           ["training loss (label smoothing 0.1)", "validation score", "selected epoch", "test score of selected epoch"],
           loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.03))
fig.savefig("fig6_dynamics.png", dpi=300, bbox_inches="tight")
print("ok")
