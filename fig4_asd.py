import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f and "Regular" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
je = [.83, .80, .86, .83, 1.11, 1.02, .89, .97]; rf = [.69, .63, .69, .75, .58, .59, .55, .75]; ab = [.50, .53, .62, .64, .67, .61, .71, .73]
fig, ax = plt.subplots(figsize=(6.2, 3.9), dpi=200)
import random; random.seed(1)
for j, (lab, v, c) in enumerate([("Joint engagement time only", je, ORANGE), ("Looking at the named object only", rf, AQUA), ("Both", ab, BLUE)]):
    xs = [j + random.uniform(-.12, .12) for _ in v]
    ax.scatter(xs, v, s=34, color=c, edgecolor="white", linewidth=1.2, zorder=3)
    m = sum(v) / len(v); ax.plot([j - .25, j + .25], [m, m], color=INK, lw=2, zorder=4); ax.text(j + .28, m, f"{m:.2f}", va="center", fontsize=8, color=INK)
ax.axhspan(.33, .36, color=INK, alpha=.12, lw=0); ax.text(2.45, .345, "infants later\ndiagnosed (.33–.36)", fontsize=7.5, color=INK2, va="center", ha="right")
ax.axhline(1, color="#bbbbbb", lw=.8); ax.text(2.45, 1.005, "typical = 1", fontsize=7.5, color=INK2, va="bottom", ha="right")
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Joint engagement\ntime only", "Looking at the\nnamed object only", "Both"])
ax.set_ylim(.25, 1.18); ax.set_xlim(-.5, 2.5); ax.set_ylabel("Words understood vs typical model\n(4 simulated children × 12 and 14 months)")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
ax.set_title("Autism-like ablation: which measured difference drives the gap?", fontsize=10, color=INK, loc="left")
plt.tight_layout(); plt.savefig("/home/claude/m3/협업_묶음/fig4_asd_decomposition.png"); print("ok")
