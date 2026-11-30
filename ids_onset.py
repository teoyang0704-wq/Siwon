import sys, glob, re, os
from collections import Counter
CHO_ = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
def age_of(path):
    for line in open(path, encoding="utf-8", errors="ignore"):
        if line.startswith("@ID") and "|CHI|" in line:
            m = re.search(r"\|(\d+);(\d+)?", line)
            if m: return int(m.group(1)) * 12 + int(m.group(2) or 0)
    return None
tot = Counter(); words = Counter(); nfiles = 0
for p in glob.glob("/tmp/kocha/*/**/*.cha", recursive=True):
    a = age_of(p)
    if a is None or a > 24: continue
    nfiles += 1
    for line in open(p, encoding="utf-8", errors="ignore"):
        if line.startswith(("*MOT", "*FAT", "*GRM", "*ADU")):
            t = line.split(":", 1)[1]
            for w in t.split():
                w2 = re.sub(r"[^가-힣]", "", w)
                if w2: words[w2] += 1
            for ch in t:
                o = ord(ch) - 0xAC00
                if 0 <= o < 11172: tot[CHO_[o // 588]] += 1
n = sum(tot.values()); nc = n - tot["ㅇ"]
print("파일", nfiles, "음절", n)
print("진짜 IDS 첫소리:", " ".join(f"{c}{v/n:.3f}" for c, v in tot.most_common(14)))
lab = sum(tot[c] for c in "ㅂㅃㅍㅁ") / nc; vel = sum(tot[c] for c in "ㄱㄲㅋ") / nc
print(f"자음 중 입술 {lab:.3f} 여린입천장 {vel:.3f} 나머지 {1-lab-vel:.3f}")
print("자주 쓰는 낱말:", words.most_common(30))
ini = Counter(); ini_t = Counter()
for w, c in words.items():
    o = ord(w[0]) - 0xAC00
    if 0 <= o < 11172:
        ini[CHO_[o // 588]] += c; ini_t[CHO_[o // 588]] += 1
for nm, C in (("어절 머리(토큰)", ini), ("어절 머리(종류)", ini_t)):
    nc = sum(v for k, v in C.items() if k != "ㅇ")
    print(nm, " ".join(f"{k}{v/nc:.3f}" for k, v in C.most_common(12) if k != "ㅇ"),
          f"| 입술 {sum(C[c] for c in 'ㅂㅃㅍㅁ')/nc:.3f} 여린 {sum(C[c] for c in 'ㄱㄲㅋ')/nc:.3f} ㅎ {C['ㅎ']/nc:.3f}")
