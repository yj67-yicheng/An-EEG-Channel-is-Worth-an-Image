import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix"})
fig, ax = plt.subplots(figsize=(7.4, 1.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
def box(x, w, title, sub, fill="white", lw=0.8, hatch=None):
    ax.add_patch(FancyBboxPatch((x, 7), w, 14, boxstyle="square,pad=0", fc=fill, ec="black", lw=lw, hatch=hatch))
    ax.text(x + w/2, 16.5, title, ha="center", va="center", fontsize=7.6, fontweight="bold", linespacing=1.2)
    ax.text(x + w/2, 11.0, sub, ha="center", va="center", fontsize=6.6, linespacing=1.25)
def arr(x0, x1, lab):
    ax.add_patch(FancyArrowPatch((x0, 14), (x1, 14), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="black"))
    ax.text((x0 + x1)/2, 3.2, lab, ha="center", va="center", fontsize=6.4, style="italic")
B = [(0, 13, "EEG sample", "$C$ ch. $\\times$ 30 s\n200 Hz", "white"),
     (17, 15, "Signal heatmap", "per channel,\n224$\\times$224", "white"),
     (36, 16, "MAE encoder", "shared ViT-B/16,\n75% masked", "#ececec"),
     (56, 22, "Channel attention", "2 blocks, 12 heads\n$Q,K$: pooled summary\n$V$: all 197 tokens", "#d9d9d9"),
     (82, 18, "Decoder / head", "recon. (pretrain)\nMLP (fine-tune)", "white")]
for i, (x, w, t, s, f) in enumerate(B):
    box(x, w, t, s, f, lw=1.6 if i == 3 else 0.8)
labs = ["$(C,6000)$", "$(C,3,224,224)$", "$(B,C,197,768)$", "$(B,C,197,768)$"]
for i in range(4):
    arr(B[i][0] + B[i][1] + 0.4, B[i+1][0] - 0.4, "")
# tensor shapes under each arrow gap, staggered
for i, l in enumerate(labs):
    xm = (B[i][0] + B[i][1] + B[i+1][0]) / 2
    ax.text(xm, 4.2, l, ha="center", va="center", fontsize=6.2, style="italic")
ax.plot([56, 56, 78, 78], [23, 24.5, 24.5, 23], color="black", lw=0.8)
ax.text(67, 27.2, "proposed cross-channel module", ha="center", va="center", fontsize=7)
plt.savefig("fig_arch.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
