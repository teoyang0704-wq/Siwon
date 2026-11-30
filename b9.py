import sys, json, gzip, random, re
from collections import Counter
CHO_ = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
def onsets(t): return [CHO_[(ord(c) - 0xAC00) // 588] for c in t if 0 <= ord(c) - 0xAC00 < 11172 and CHO_[(ord(c) - 0xAC00) // 588] != "ㅇ"]
L9 = set("ㅂㅃㅎㅁㄴ")
for tag in sys.argv[1:]:
    U = []
    try:
        for line in gzip.open(f"/home/claude/m3/utt_{tag}.jsonl.gz", "rt"):
            try: d = json.loads(line)
            except Exception: continue
            if 8.5 <= d[1] < 9.5: U.append(str(d[3]))
    except (EOFError, OSError): pass
    if not U: print(tag, "9개월 자료 없음"); continue
    rng = random.Random(1); s = rng.sample(U, min(100, len(U))); cc = Counter(c for u in s for c in set(onsets(u)))
    inv = {c for c, v in cc.items() if v >= 2}; allc = Counter(c for u in U for c in onsets(u)); n = sum(allc.values())
    print(f"{tag} B9 첫소리 {''.join(sorted(inv))} | 목록 밖 {''.join(sorted(inv - L9)) or '없음'} → {'✓' if not inv - L9 else '✗'} | 전체 몫 " + " ".join(f"{c}{v/n:.2f}" for c, v in allc.most_common(6)))
