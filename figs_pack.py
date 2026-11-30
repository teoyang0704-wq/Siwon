import json, sys, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f and "Regular" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.linewidth": .8})
BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
OUT = "/home/claude/m3/협업_묶음/"
def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)

X = [13.5, 16.5, 19.5, 22.5]; human = [.554, .589, .595, .637]
siwon = {"34": [.585, .572, .618, .657], "37": [.597, .640, .635, .647], "41": [.589, .568, .634, .653], "42": [.580, .605, .607, .641]}
hse = [.034, .022, .021, .025]
fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=200)
ax.errorbar(X, human, yerr=[1.96 * s for s in hse], color=INK, lw=2, marker="o", ms=6, capsize=3, zorder=5, label="Infants (Peekbank), 95% CI")
for i, (k, y) in enumerate(siwon.items()):
    ax.plot(X, y, color=BLUE, lw=1.6, marker="o", ms=4, alpha=.9, label="Siwon, 4 simulated children (no per-child fitting)" if i == 0 else None)
ax.text(X[-1] + .4, human[-1] - .006, "infants", color=INK, va="center", fontsize=8)
ax.text(X[-1] + .4, st.mean(v[-1] for v in siwon.values()) + .008, "Siwon", color=INK, va="center", fontsize=8)
ax.set_xticks(X); ax.set_xticklabels(["12–14", "15–17", "18–20", "21–24"]); ax.set_xlim(12.5, 24.5)
ax.set_xlabel("Age (months)"); ax.set_ylabel("Looking to named object (LWL accuracy)"); ax.set_ylim(.50, .70)
ax.axhline(.5, color="#bbbbbb", lw=.8); clean(ax); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.set_title("Word comprehension: model vs infants (matched nouns)", fontsize=10, color=INK, loc="left")
plt.tight_layout(); plt.savefig(OUT + "fig1_comprehension.png"); plt.close()

cons = ["ㅁ m", "ㅎ h", "ㅂ p", "ㄴ n", "ㄱ k", "ㅈ c", "ㄹ l", "ㄷ t", "ㅅ s"]
ids = {"ㅁ": .055, "ㅎ": .043, "ㅂ": .035, "ㄴ": .069, "ㄱ": .142, "ㅈ": .070, "ㄹ": .067, "ㄷ": .056, "ㅅ": .043}
tot = 1 - .309; ids = {k: v / tot for k, v in ids.items()}
dflt = {"ㅁ": st.mean([.48, .54, .58, .55, .57, .61]), "ㅎ": st.mean([.52, .46, .42, .45, .43, .39])}
ctrl = {"ㄱ": st.mean([.66, .60]), "ㅈ": st.mean([.16, .40]), "ㄹ": st.mean([.18, 0])}
L9 = set("ㅂㅃㅎㅁㄴ")
fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
w = .26; xs = range(len(cons))
for j, (lab, d, c) in enumerate([("Mothers' speech to infants (Korean CHILDES)", ids, INK2), ("Siwon with non-auditory default (6 runs)", dflt, BLUE), ("Control: heard speech only (2 runs)", ctrl, ORANGE)]):
    ax.bar([x + (j - 1) * (w + .02) for x in xs], [d.get(k[0], 0) for k in cons], width=w, color=c, label=lab, edgecolor="white", linewidth=.8)
for x, k in zip(xs, cons):
    if k[0] in L9: ax.axvspan(x - .45, x + .45, color="#00b894", alpha=.08, lw=0)
ax.set_xticks(list(xs)); ax.set_xticklabels(cons); ax.set_ylabel("Share of babble onsets at 9 months\n(mothers: share of syllable onsets)")
ax.set_ylim(0, .72); clean(ax)
from matplotlib.patches import Patch
h, l = ax.get_legend_handles_labels(); h.append(Patch(facecolor="#00b894", alpha=.15)); l.append("In Korean infants' 9-month babble (Ha et al. 2015)")
ax.legend(h, l, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
ax.set_title("Babble consonants: input says ㄱ first, infants and Siwon say ㅁ/ㅎ first", fontsize=10, color=INK, loc="left")
plt.tight_layout(); plt.savefig(OUT + "fig3_babble_consonants.png"); plt.close()
print("ok")
