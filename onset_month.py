import sys, json, gzip
from collections import Counter, defaultdict
CHO_ = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
by = defaultdict(Counter)
for tag in sys.argv[1:]:
    try:
        f = gzip.open(f"/home/claude/m3/utt_{tag}.jsonl.gz", "rt")
        for line in f:
            try: d = json.loads(line)
            except Exception: continue
            for ch in str(d[3]):
                o = ord(ch) - 0xAC00
                if 0 <= o < 11172 and CHO_[o // 588] != "ㅇ": by[int(d[1])][CHO_[o // 588]] += 1
    except (EOFError, OSError): pass
for a in sorted(by):
    n = sum(by[a].values())
    print(a, n, " ".join(f"{c}{v/n:.2f}" for c, v in by[a].most_common(6)), "| 입술 ㅂㅃㅁㅍ", round(sum(by[a][c] for c in "ㅂㅃㅁㅍ")/max(n,1),2))
