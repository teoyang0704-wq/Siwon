import sys, json, gzip, random
from collections import Counter
_t = sys.argv[1:]; sys.argv = sys.argv[:1]
exec(open("/tmp/tr12.py", encoding="utf-8").read())
for tag in _t:
    for lo, hi in ((12, 14), (15, 17)):
        R = []
        try:
            for line in gzip.open(f"/home/claude/m3/utt_{tag}.jsonl.gz", "rt"):
                try: d = json.loads(line)
                except Exception: continue
                if lo <= d[1] < hi + 1 and d[3] and d[3] != "…": R.append((str(d[3]), str(d[4] or "")))
        except (EOFError, OSError): pass
        if not R: continue
        rng = random.Random(1); S = rng.sample(R, min(3000, len(R))); n = imi = 0; ex = Counter()
        for u, lh in S:
            w2 = [w for w in tr2(u).split() if w != "xxx" and len(w) >= 2]
            if w2:
                n += 1
                if any(w in lh for w in w2): imi += 1; ex[next(w for w in w2 if w in lh)] += 1
        print(f"{tag} {lo}~{hi}개월 두 음절+ 말 {n} · 바로 앞 부모 말에 있음 {imi/max(1,n):.2f}", ex.most_common(6))
