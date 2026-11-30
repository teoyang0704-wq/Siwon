import json, sys, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f and "Regular" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.linewidth": .8})
BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
hear = {"AP1": [0, .01, .01, .01, .02, .03, .04, .07, .13, .26, .36, .46, .51], "AP2": [0, .01, .01, .01, .02, .03, .04, .08, .16, .28, .41, .47, .52, .55],
        "AP3": [.01, .01, .01, .01, .02, .03, .04, .07, .15, .28, .39, .46, .51, .54, .58, .63, .68, .75], "AP4": [0, .01, 0, .01, .01, .02, .04, .07, .12, .27, .38, .45, .50, .54, .58, .63, .69, .74],
        "AP7": [0, 0, .01, .01, .02, .03, .05, .07, .15, .27, .38, .47, .50, .54, .58], "AP8": [0, 0, .01, .01, .01, .02, .03, .05, .11, .24, .35, .43, .50, .54, .57]}
deaf = [0, 0, 0, 0, 0, 0, 0, 0, 0, .01, .01, .01, .01, 0, .01, .01, .01, .01]
asd = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.7), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]})
a1.axvspan(11, 25, color=ORANGE, alpha=.08, lw=0); a1.text(24.6, .30, "human deaf onset\n11–25 mo", fontsize=7.5, color=INK2, va="top", ha="right")
a1.axvspan(6, 10, color=BLUE, alpha=.06, lw=0); a1.text(6.2, .72, "human hearing\nonset ~6–10 mo", fontsize=7.5, color=INK2, va="top")
for i, y in enumerate(hear.values()):
    a1.plot(range(len(y)), y, color=BLUE, lw=1.4, alpha=.85, label="Hearing (6 runs)" if i == 0 else None)
a1.plot(range(len(deaf)), deaf, color=ORANGE, lw=2, label="Deaf from birth (1 run)")
a1.axhline(.15, color=INK2, lw=.8, ls="--"); a1.text(18.2, .155, "onset threshold .15", fontsize=7, color=INK2, va="bottom", ha="right")
a1.set_xlim(0, 25); a1.set_ylim(0, .8); a1.set_xlabel("Age (months)"); a1.set_ylabel("Canonical share of vocalizations")
a1.set_title("A  Deafness: canonical babbling", fontsize=10, color=INK, loc="left"); clean(a1); a1.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.71, 0.86))
labels = ["12 mo", "14 mo"]; x = [0, 1]
series = [("Infants later diagnosed with autism (Iverson 2018)", [.36, .33], INK)] + [(k, v, c) for (k, v), c in zip(asd.items(), [BLUE, AQUA, ORANGE, "#6a4ce2"])]
w = .8 / len(series)
for j, (lab, v, c) in enumerate(series):
    xs = [xx - .4 + w * (j + .5) for xx in x]
    a2.bar(xs, v, width=w * .92, color=c, label=lab, edgecolor="white", lw=.8)
    for xx, vv in zip(xs, v): a2.text(xx, vv + .015, f"{vv:.2f}", ha="center", fontsize=6.5, color=INK)
a2.axhline(1, color="#bbbbbb", lw=.8); a2.text(1.45, 1.0, "typical = 1", fontsize=7, color=INK2, va="bottom", ha="right")
a2.set_xticks(x); a2.set_xticklabels(labels); a2.set_ylim(0, 1.08); a2.set_ylabel("Words understood, relative to typical")
a2.set_title("B  Autism-like: comprehension gap", fontsize=10, color=INK, loc="left"); clean(a2)
a2.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=1)
plt.tight_layout(); plt.savefig("/home/claude/m3/협업_묶음/fig2_ablations.png"); print("ok")
