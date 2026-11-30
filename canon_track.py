import gzip, json, collections, sys
CHO = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
def canon(u): return any(0 <= ord(c) - 0xAC00 < 11172 and CHO[(ord(c) - 0xAC00) // 588] != 'ㅇ' for c in u)
for tag in sys.argv[1:]:
    by = collections.defaultdict(list); kk = {}
    for fn in (f"/home/claude/m3/utt_{tag}B.jsonl.gz", f"/home/claude/m3/utt_{tag}.jsonl.gz"):
        try:
            f = gzip.open(fn, "rt")
            for l in f:
                d = json.loads(l); m = int(d[1]); by[m].append(d[3]); kk[m] = d[7] if len(d) > 7 else None
        except Exception: pass
    first = None; row = []
    for m in sorted(by):
        U = by[m]; n = len(U); c = sum(canon(u) for u in U) / max(1, n)
        if first is None and c >= .15: first = m
        row.append(f"{m}:{c:.2f}")
    print(tag, "자음+모음 몫(달:몫)", " ".join(row), "| .15 넘는 첫 달", first)
