import sys, json, gzip, random
from collections import Counter, defaultdict
sys.argv, _tags = sys.argv[:1], sys.argv[1:]
exec(open("/tmp/tr12.py", encoding="utf-8").read())
FIRST = {"엄마", "아빠", "맘마", "멍멍", "까꿍"}
for tag in _tags:
    by = defaultdict(list)
    try:
        for line in gzip.open(f"/home/claude/m3/utt_{tag}.jsonl.gz", "rt"):
            try: d = json.loads(line)
            except Exception: continue
            by[int(d[1])].append(str(d[3]))
    except (EOFError, OSError): pass
    U = [u for a in (12, 13, 14) for u in by.get(a, [])]
    if not U: print(tag, "자료 없음"); continue
    rng = random.Random(1); T = [tr2(u) for u in rng.sample(U, min(3000, len(U)))]
    W = Counter(w for t in T if t for w in t.split() if w != "xxx" and len(w) >= 2)
    top = [w for w, _ in W.most_common(10)]; k = len(FIRST & set(top))
    print(f"{tag} D-v2 상위 10(2음절+): {top} → 첫 낱말 {k}개 {'✓' if k >= 2 else '✗'}")
