import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

INK, INK2, GRID = "#1d1f24", "#5a5f6b", "#e3e5ea"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8f99"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.2, "savefig.dpi": 200, "text.color": INK})
def px(w, h): return plt.figure(figsize=(w/100, h/100), dpi=200)

# ---------- Fig 1: EEG channel -> heatmap image ----------
d = np.load("TUEG.npz"); x = d["x"][3]            # (19, 30, 200)
names = ["Fp1", "C3", "O1"]; idx = [0, 4, 8]   # order from SELECTED_CHANNELS in tueg_parallel.py
W, H = 1424, 500
fig = px(W, H)
hs = 400 / W  # square heatmap: 400 px
for r, (n, i) in enumerate(zip(names, idx)):
    sig = x[i].reshape(-1)
    ax = fig.add_axes([0.055, 0.66 - r * 0.25, 0.6, 0.2]); t = np.arange(sig.size) / 200
    ax.plot(t, sig, lw=0.9, color=BLUE); ax.set_xlim(0, 30); ax.set_yticks([])
    ax.set_ylabel(n, rotation=0, ha="right", va="center", fontsize=22, color=INK)
    ax.spines["left"].set_visible(False)
    if r < 2: ax.set_xticks([])
    else: ax.set_xlabel("time (s): 30 s at 200 Hz = 6,000 samples", fontsize=20)
    if r == 0: ax.set_title("raw signal, three of 19 channels", fontsize=22, loc="left", color=INK2)
sig = x[0].reshape(-1)
img = np.array(Image.fromarray(sig.reshape(60, 100).astype(np.float32)).resize((224, 224), Image.BILINEAR))
v = np.percentile(np.abs(img), 99)
axh = fig.add_axes([0.715, 0.1, hs, 400 / H * 0.98 * (H/ H)])
axh.set_position([0.715, (1 - 400 / H) / 2 - 0.02, hs, 400 / H])
axh.imshow(img, cmap="gray", vmin=-v, vmax=v, aspect="equal"); axh.set_xticks([]); axh.set_yticks([])
for sp in axh.spines.values(): sp.set_visible(True); sp.set_color(INK2)
axh.set_title("Fp1 as a 224\u00d7224 image", fontsize=22, loc="left", color=INK2)
fig.text(0.675, 0.48, "\u2192", fontsize=40, color=INK2, ha="center", va="center")
fig.savefig("fig1_heatmap.png"); plt.close(fig)

# ---------- Fig 3: pretraining curves ----------
rows = [json.loads(l) for l in open("pretrain_a40_pilot_raw_metrics.jsonl")]
stall = rows[7:19]; good = rows[19:]
lora = [json.loads(l) for l in open("pretrain_a40_pilot_raw_lora_metrics.jsonl")]
fig = px(1424, 470); ax = fig.add_axes([0.1, 0.2, 0.87, 0.75])
ax.plot([r["epoch"] + 1 for r in stall], [r["val_loss"] for r in stall], color=GRAY, lw=3, ls="--")
ax.plot([r["epoch"] + 1 for r in good], [r["val_loss"] for r in good], color=BLUE, lw=3)
ax.plot([r["epoch"] + 1 for r in lora], [r["val_loss"] for r in lora], color=ORANGE, lw=3)
ax.set_xlim(0, 51); ax.set_ylim(0, 1.12); ax.set_xlabel("epoch"); ax.set_ylabel("validation loss")
ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.text(13.5, 1.0, "peak LR 2.4e-3: stalled at the patch-mean level (1.0)", va="center", fontsize=21, color=INK)
ax.text(50, 0.07, "peak LR 3e-4: converged to 0.161", ha="right", fontsize=21, color=INK)
ax.text(50, 0.27, "LoRA variant: 0.179", ha="right", fontsize=21, color=INK)
fig.savefig("fig3_pretrain.png"); plt.close(fig)

# ---------- Fig 4: full fine-tuning vs CBraMod ----------
tasks = ["FACED", "Physio-MI", "ISRUC", "TUEV", "Mumtaz", "Stress", "CHB-MIT", "TUAB"]
cb = [.5041, .5222, .7442, .6772, .9921, .7905, .8892, .9227]
ours = [.2704, .4715, .7604, .7313, .9981, .7592, .9856, .8706]
lo = [.3446, .4878, .7491, .6900, .9742, .7099, .9941, .8840]
fig = px(1424, 620)
for k, (sl, lab_, lo_y) in enumerate([(slice(0, 4), "Cohen's κ", 0), (slice(4, 8), "AUROC", 0.5)]):
    ax = fig.add_axes([0.085 + k * 0.5, 0.22, 0.4, 0.6])
    T = tasks[sl]; n = len(T); xs = np.arange(n); w = 0.26
    for j, (vals, c, name) in enumerate([(cb, GRAY, "CBraMod (published)"), (ours, BLUE, "Ours: partial fine-tune"), (lo, ORANGE, "Ours: LoRA")]):
        v = np.array(vals[sl]); ax.bar(xs + (j - 1) * (w + 0.02), v - lo_y, w, bottom=lo_y, color=c, label=name if k == 0 else None)
    ax.set_xticks(xs); ax.set_xticklabels(T, rotation=30, ha="right", fontsize=20)
    ax.set_ylim(lo_y, 1.0); ax.set_ylabel(lab_); ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for i in range(n):
        if ours[sl][i] >= cb[sl][i]: ax.text(xs[i], 1.0, "★", ha="center", va="bottom", fontsize=22, color=BLUE)
fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=21, bbox_to_anchor=(0.5, 1.0))
fig.savefig("fig4_full.png"); plt.close(fig)

# ---------- Fig 5: label efficiency small multiples ----------
few = {"FACED": (.0298, .0483, .2704, .5041, "κ"), "Physio-MI": (.1812, .1980, .4715, .5222, "κ"),
       "ISRUC": (.7201, .7204, .7604, .7442, "κ"), "TUEV": (.6033, .6758, .7313, .6772, "κ"),
       "Mumtaz": (.9964, .9977, .9981, .9921, "AUROC"), "Stress": (.6552, .7158, .7592, .7905, "AUROC"),
       "CHB-MIT": (.9850, .9211, .9856, .8892, "AUROC"), "TUAB": (.8837, .8779, .8706, .9227, "AUROC")}
fig = px(1424, 580); xs = [0, 1, 2]
for i, (t, (a, b, c, ref, m)) in enumerate(few.items()):
    ax = fig.add_axes([0.07 + (i % 4) * 0.238, 0.625 - (i // 4) * 0.455, 0.18, 0.25])
    lo_y = 0 if m == "κ" else 0.5
    ax.axhline(ref, color=GRAY, lw=2, ls="--")
    ax.plot(xs, [a, b, c], color=BLUE, lw=3, marker="o", ms=9, markeredgecolor="white", markeredgewidth=2)
    ax.set_ylim(lo_y, 1.0); ax.set_xlim(-0.3, 2.3); ax.set_xticks(xs); ax.set_xticklabels(["5%", "10%", "100%"], fontsize=18)
    ax.set_yticks([lo_y, (lo_y + 1) / 2, 1.0]); ax.tick_params(axis="y", labelsize=17)
    ax.set_title(f"{t} ({m})", fontsize=20, loc="left", color=INK, pad=14); ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=BLUE, lw=3, marker="o", ms=9), Line2D([], [], color=GRAY, lw=2, ls="--")],
           ["Ours (partial fine-tune), fraction of training labels", "CBraMod, 100% labels"], loc="lower center", ncol=2, frameon=False, fontsize=19)
fig.savefig("fig5_fewshot.png"); plt.close(fig)
print("ok")
