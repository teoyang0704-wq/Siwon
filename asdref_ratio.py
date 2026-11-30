import json, sys
for k in sys.argv[1:]:
    a = json.load(open(f"/home/claude/m3/aoa_ASDREF_{k}.part.json")) ; t = json.load(open(f"/home/claude/m3/aoa_NKA_{k}.json"))
    def n(d, c): return sum(1 for v in d.values() if v and v[0] is not None and v[0] <= c)
    print(k, " ".join(f"{c}개월 {n(a,c)}/{n(t,c)}={n(a,c)/max(1,n(t,c)):.2f}" for c in (10, 11, 12, 13, 14, 15, 18, 21, 24)))
