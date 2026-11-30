import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, gzip, json, collections, sys
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f and "Regular" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
CHO = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
def canon(u): return any(0 <= ord(c) - 0xAC00 < 11172 and CHO[(ord(c) - 0xAC00) // 588] != 'ㅇ' for c in u)
def share(tag):
    by = collections.defaultdict(list)
    for fn in (f"/home/claude/m3/utt_{tag}B.jsonl.gz", f"/home/claude/m3/utt_{tag}.jsonl.gz"):
        try:
            for l in gzip.open(fn, "rt"):
                d = json.loads(l); by[int(d[1])].append(d[3])
        except Exception: pass
    return {m: sum(canon(u) for u in U) / len(U) for m, U in by.items() if len(U) > 50}
FULL = sys.argv[1:] and sys.argv[1] == "done"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]})
a1.axvspan(1, 6.5, color=INK, alpha=.07, lw=0); a1.text(3.75, .585, "range in real children with implants\n(Schauwers 2004; Ertmer & Jung 2012)", ha="center", va="top", fontsize=7.5, color=INK2)
a1.axhline(.15, color="#bbbbbb", lw=.8, ls=(0, (3, 2))); a1.text(7.5, .143, "onset threshold", fontsize=7.5, color=INK2, ha="right", va="top")
for tag, st, c, lab in (("CI12", 12, BLUE, "implant at 12 mo"), ("CI18", 18, ORANGE, "implant at 18 mo")):
    s = share(tag); xs = [m - st + .5 for m in sorted(s) if m >= st and m - st < 5]; ys = [s[m] for m in sorted(s) if m >= st and m - st < 5]
    a1.plot(xs, ys, color=c, lw=2, marker="o", ms=4.5, mec="white", mew=1.2, zorder=3); a1.text(xs[-1] + .15, ys[-1], lab, color=INK, fontsize=8, va="center")
for tag, st, c, dy in (("CIF12", 12, BLUE, -.03), ("CIF18", 18, ORANGE, .0)):
    s = share(tag); ks = [m for m in sorted(s) if m >= st and m - st < 7 and m < max(s)]
    a1.plot([m - st + .5 for m in ks], [s[m] for m in ks], color=c, lw=1.4, ls=(0, (3, 2)), alpha=.75, marker="o", ms=3.5, mec="white", mew=1, zorder=2)
a1.text(6.55, .085, "dashed: same, but babble\nstages frozen at 6.5 mo", color=INK2, fontsize=7.5, ha="right", va="top")
a1.set_xlim(0, 7.6); a1.set_ylim(0, .6); a1.set_xlabel("Months after implant switched on"); a1.set_ylabel("Share of vocalizations with consonant + vowel")
a1.set_title("A. Simulated deaf child given an implant", fontsize=9.5, color=INK, loc="left")
A = [6.5, 10.5, 14.5, 18.5]
LV = {1: [24.50, 13.38, 10.38, 5.22], 2: [44.89, 34.81, 32.86, 19.15], 3: [22.80, 32.06, 34.54, 29.01], 4: [0.80, 8.06, 8.48, 15.56], 5: [4.00, 11.70, 13.77, 30.13]}
def np_(a):
    w = np.array([np.interp(a, A, LV[k]) for k in (1, 2, 3, 4, 5)]); w /= w.sum(); return 1 - w[0] - w[1]
def first(st, th=.2, c=1.609):
    k, t, dt = .01, 0, 1 / 30
    while t < 30:
        a = st + t; k += c * np_(a) * k * (1 - k) * dt; t += dt
        if np_(a) * k >= th: return t
a2.plot([12, 18], [4.5, 2.5], color=BLUE, lw=2, zorder=3); a2.scatter([12, 18], [4.5, 2.5], s=50, facecolor="white", edgecolor=BLUE, linewidth=2, zorder=4); a2.text(12.4, 4.85, "Siwon (simulation)", color=INK, fontsize=8, va="bottom")
d = [(9, 6), (12, 6), (13, 12), (13, 3), (18, 3), (19, 9), (21, 3), (21, 6), (27, 2), (25, 2), (36, 2), (30, 3)]
rng = np.random.default_rng(3)
a2.scatter([x for x, _ in d], [y + rng.uniform(-.15, .15) for _, y in d], s=30, color=INK, edgecolor="white", linewidth=1.2, zorder=3, label="real children (Ertmer & Jung 2012)")
a2.text(20, 11.6, "dots: real children\n(Ertmer & Jung 2012)", fontsize=7.5, color=INK2, va="center")
a2.set_xlabel("Age when implant switched on (months)"); a2.set_ylabel("Months to reach 20% consonant + vowel")
a2.set_ylim(0, 13); a2.set_xlim(5, 38); a2.set_title("B. Later implant → faster babbling", fontsize=9.5, color=INK, loc="left")
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig("/home/claude/m3/협업_묶음/fig5_cochlear_implant.png"); print("ok")
