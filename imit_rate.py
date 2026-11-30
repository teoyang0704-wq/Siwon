import sys, glob, re
from collections import Counter
def age_of(p):
    for l in open(p, encoding="utf-8", errors="ignore"):
        if l.startswith("@ID") and "|CHI|" in l:
            m = re.search(r"\|(\d+);(\d+)?", l)
            if m: return int(m.group(1)) * 12 + int(m.group(2) or 0)
corp, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
n = imi = 0; ex = Counter(); nf = 0
for p in glob.glob(f"/tmp/kocha/{corp}/**/*.cha", recursive=True):
    a = age_of(p)
    if a is None or not lo <= a <= hi: continue
    nf += 1; prev = ""
    for l in open(p, encoding="utf-8", errors="ignore"):
        if not l.startswith("*"): continue
        sp, t = l[1:4], l.split(":", 1)[1]
        w = [x for x in re.findall(r"[가-힣]+", t)]
        if sp == "CHI":
            w2 = [x for x in w if len(x) >= 2]
            if w2:
                n += 1
                if any(x in prev for x in w2): imi += 1; ex[next(x for x in w2 if x in prev)] += 1
        else: prev = t
print(f"{corp} {lo}~{hi}개월 파일 {nf} · 두 음절+ 낱말 든 아이 말 {n} · 바로 앞 어른 말에 있음 {imi} = {imi/max(1,n):.2f}", ex.most_common(8))
