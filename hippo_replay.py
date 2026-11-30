import sys, os, gzip, json, re, pickle, numpy as np
sys.path.insert(0, "/home/claude/m3")
from siwon.hippo import Hippo
from siwon.world import OBJ, SPOKEN
rec_tag, snap, out_tag = sys.argv[1], sys.argv[2], sys.argv[3]
cache = f"/tmp/world_{os.path.basename(snap)}.pkl"
if os.path.exists(cache):
    WS, P = pickle.load(open(cache, "rb"))
else:
    from siwon.life import Life
    L = Life.load(f"/home/claude/m3/{snap}"); WS = dict(L.world.sig); P = len(next(iter(WS.values())))
    pickle.dump((WS, P), open(cache, "wb")); del L
def isobj(o): return o is not None and isinstance(o, str) and o in WS and (o in OBJ or o.startswith("x:")) and "#" not in o
def nm(o): return SPOKEN.get(o, str(o).replace("x:", "")).replace(" ", "")
_rs = os.environ.get("RS_S"); RS_FOLLOW = float(os.environ.get("RS_FOLLOW", "0.5")); rng = np.random.default_rng(23)
if _rs:
    pts = sorted((float(x.split(":")[0]), float(x.split(":")[1])) for x in _rs[4:].split(","))
    S = lambda a: float(np.interp(a, [q for q, _ in pts], [v for _, v in pts]))
else:
    S = None
import siwon.hippo as _HM
import siwon.fastword as _FWC
_eta_pow = float(os.environ["ETA_POW"]) if os.environ.get("ETA_POW") else None
if os.environ.get("ETA_CONST"): _HM.ETA = float(os.environ["ETA_CONST"])
REF_T = float(os.environ["REF_T"]) if os.environ.get("REF_T") else None
P_SWAP = (1.0 - REF_T / 0.96) if REF_T is not None else 0.0
rng_ref = np.random.default_rng(31)
RS_AFTER = os.environ.get("RS_AFTER") == "1"
_ja = os.environ.get("JA_PTS")
if _ja:
    _JP = sorted((float(x.split(":")[0]), float(x.split(":")[1])) for x in _ja[4:].split(","))
    JA_S = lambda a: float(np.interp(a, [q for q, _ in _JP], [v for _, v in _JP]))
else:
    JA_S = None
rng_ja = np.random.default_rng(91)
NAMEDROP = float(os.environ['NAMEDROP']) if os.environ.get('NAMEDROP') else None
rng_nd = np.random.default_rng(73)
MISS_DROP = os.environ.get("MISS_DROP") == "1"
INSCALE = float(os.environ["INSCALE"]) if os.environ.get("INSCALE") else None
rng_in = np.random.default_rng(61)
NOUNKEEP = float(os.environ["NOUNKEEP"]) if os.environ.get("NOUNKEEP") else None
if NOUNKEEP is not None:
    _ci2 = json.load(open("/tmp/cdi76_items.json")); NK_NAMES = sorted({a for al in _ci2.values() for a in al}, key=len, reverse=True)
    rng_nk = np.random.default_rng(57)
NK_SET_ALL = os.environ.get("NOUNKEEP_SET") == "all"
if NOUNKEEP is not None and NK_SET_ALL:
    NK_ALLN = sorted({nm(o) for o in WS if isobj(o)} | set(NK_NAMES), key=len, reverse=True)
    _NKPART = {"", "이", "가", "을", "를", "은", "는", "도", "랑", "이랑", "하고", "야", "아", "이야", "에", "에서", "으로", "로", "이네", "네",
               "이지", "지", "만", "이다", "다", "예요", "이에요", "이요", "요", "처럼", "부터", "까지", "한테", "에게", "의", "이고", "고", "이나", "나"}
    _NKJS = {"이": "가", "을": "를", "은": "는", "이랑": "랑", "으로": "로", "이야": "야", "아": "야", "이네": "네", "이지": "지", "이다": "다",
             "이에요": "예요", "이요": "요", "이고": "고", "이나": "나"}
    def _nk_noun(p):
        for n in NK_ALLN:
            if p.startswith(n):
                sfx = p[len(n):]
                if sfx in _NKPART and not (len(n) == 1 and sfx in ("아", "로")): return n
        return None
    NKA_CNT = {"말": 0, "명사말": 0, "바꿈": 0}
NAMETHIN = os.environ.get("NAMETHIN") == "1"
NAMEMISS = float(os.environ["NAMEMISS"]) if os.environ.get("NAMEMISS") else None
_nm_pts = os.environ.get("NAMEMISS_PTS")
if _nm_pts:
    _P = sorted((float(x.split(":")[0]), float(x.split(":")[1])) for x in _nm_pts[4:].split(","))
    NM_Q = lambda a: float(np.interp(a, [p for p, _ in _P], [v for _, v in _P]))
    NAMEMISS = 1.0
else:
    NM_Q = None
rng_miss = np.random.default_rng(53); _SYLS = [chr(c) for c in range(0xAC00, 0xD7A4, 28)]
NT_ELIDE = os.environ.get("NT_ELIDE") == "1"
if NAMETHIN:
    _fp = json.load(open("/tmp/freq_pairs.json")); _WSIM, _WHUM = 2304793.0, 391840.0
    KEEP_N = {n: min(1.0, (h / _WHUM * _WSIM) / s_) for n, (s_, h) in _fp.items() if s_ > 0}
    rng_nt = np.random.default_rng(41); nthin = {"이름": 0, "바꿈": 0}
    _JS = {"이": "가", "을": "를", "은": "는", "이랑": "랑", "으로": "로", "이야": "야", "아": "야", "이가": "가", "이는": "는", "이도": "도", "이를": "를", "이에요": "예요", "이지": "지", "이네": "네", "이다": "다"}
    def thin_text(text, names):
        out = []
        for tok in text.split(" "):
            core = re.sub(r"[^가-힣]", "", tok); done = False
            for f in names:
                if core.startswith(f) and len(core) - len(f) <= 2:
                    nthin["이름"] += 1
                    if rng_nt.random() >= KEEP_N.get(f, 1.0):
                        suf = core[len(f):]; tail = tok[tok.find(core) + len(core):] if core and core in tok else ""
                        head = tok[:tok.find(core)] if core and core in tok else ""
                        if NT_ELIDE:
                            if tail.strip(): out.append(tail.strip())
                        else:
                            out.append(head + "이거" + _JS.get(suf, suf) + tail)
                        nthin["바꿈"] += 1; done = True
                    break
            if not done: out.append(tok)
        return " ".join(out)
COMPLOOK = os.environ.get("COMPLOOK") == "1"
CL_AGE = os.environ.get("CL_AGE") == "1"
def cl_p(a): return float(np.interp(a, [7.5, 11.5, 15.0, 19.0], [0.074, 0.055, 0.29, 0.33]))
nlook = {"다른곳": 0, "고쳐짐": 0}
AWAKE = 22
hp = Hippo(P)
SEGAUDIT = os.environ.get("SEGAUDIT") == "1"
AUD_M = Counter() if False else None
if SEGAUDIT:
    from collections import Counter as _C
    AUD_M, AUD_G, AUD_EX, AUD_AGE = _C(), _C(), {}, {}
    _orig_units = hp.seg.units
    _last = [None]
    def _units(text, learn=True, known=None):
        u = _orig_units(text, learn=learn, known=known)
        if learn: _last[0] = (text, u, list(hp.seg.segs(text, learn=False, known=known)))
        return u
    hp.seg.units = _units
HSPEC_R = os.environ.get("SIWON_HSPEC") == "1"
SIZEP = os.environ.get("SIZEP") == "1"
SZ = {"D": None}
def size_update(seen):
    objs = sorted(o for o in seen if o in WS)
    if len(objs) < 5: return
    K = len(hp.forms); C = np.zeros((len(objs), K), np.float32)
    for i, o in enumerate(objs): C[i] = np.maximum(hp.Wt[hp.obj_cells(WS[o]), :K].sum(0), 0)
    tot = C.sum(0); P_ = np.divide(C, tot, out=np.zeros_like(C), where=tot > 0)
    H = -(P_ * np.log(np.where(P_ > 0, P_, 1.0))).sum(0); SZ["D"] = np.where(tot > 0, np.exp(H), 1e9)
def spec(v):
    K = len(hp.forms); c = hp.Wt[hp.obj_cells(v), :K].sum(0).astype(np.float64); nb = min(K, len(hp.cbar)); c[:nb] -= hp.cbar[:nb]
    if os.environ.get("SIWON_HCONC") == "1" and getattr(hp, "conc", None) is not None:
        cc = np.zeros(K); m = min(K, len(hp.conc)); cc[:m] = hp.conc[:m]; c = c * cc
    if SIZEP and SZ["D"] is not None:
        D = np.full(K, 1e9); m = min(K, len(SZ["D"])); D[:m] = SZ["D"][:m]; c = np.maximum(c, 0) / D
    if HSPEC_R:
        c0 = float(np.mean(hp.cbar)) if len(hp.cbar) else 1.0
        c[:nb] = c[:nb] / (hp.cbar[:nb] + c0); c[nb:] = c[nb:] / c0
        fi = getattr(hp, "fam_idx", None)
        if fi is not None:
            keep = np.zeros(K, bool); keep[fi[fi < K]] = True; c[~keep] = 0.0
    return c
def score(s, text):
    U = [hp.idx[u] for u in hp.seg.units(text, learn=False, known=hp.known) if u in hp.idx]
    pos = float(np.sum(np.maximum(s[U], 0))) if U else 0.0
    b = int(np.argmax(s)); own = max(0.0, float(s[b]))
    if b not in set(U): pos -= own
    return pos
def ok(u, n): return u == n or (len(u) >= 2 and n.startswith(u)) or u.startswith(n)
from collections import Counter
MENT = Counter(); MENT_LOOK = Counter()
DIAG_AT = int(os.environ.get("DIAG_AT", "0"))
RAWDUMP = os.environ.get("RAWDUMP") == "1"
def rawdump(age, seen):
    _ci = json.load(open("/tmp/cdi76_items.json")); names = {a for al in _ci.values() for a in al}
    K = len(hp.forms); nb = min(K, len(hp.cbar)); cb = np.zeros(K); cb[:nb] = hp.cbar[:nb]; out = []
    for o in sorted(seen):
        n = nm(o)
        if n not in names: continue
        c = hp.Wt[hp.obj_cells(WS[o]), :K].sum(0).astype(np.float64)
        top = np.argsort(-c)[:6]; tsp = np.argsort(-(c - cb))[:6]
        j = hp.idx.get(n)
        out.append(dict(n=n, name_c=float(c[j]) if j is not None else None, name_cbar=float(cb[j]) if j is not None else None,
                        name_rank_raw=int(np.sum(c > c[j])) + 1 if j is not None else None,
                        top_raw=[(hp.forms[i], round(float(c[i]), 5), round(float(cb[i]), 5)) for i in top],
                        top_sub=[(hp.forms[i], round(float(c[i] - cb[i]), 5)) for i in tsp]))
    json.dump(out, open(f"/tmp/raw_{out_tag}_{age}.json", "w"), ensure_ascii=False)
def diag(age, seen):
    if RAWDUMP: rawdump(age, seen)
    from siwon.fastword import PA_TAU, PA_S
    out = []
    objs = sorted(seen); ev = np.random.default_rng(3); Sv = {o: spec(WS[o]) for o in objs}
    for o in objs:
        n = nm(o); u, pr = hp.retrieve(WS[o]); rc = bool(u and pr >= 0.5 and ok(u, n))
        m = hp.fw.B(n) if n in hp.fw.t else -np.inf
        rp = float(1 / (1 + np.exp(-(m - PA_TAU) / PA_S))) if np.isfinite(m) else 0.0
        rg = False
        if n in hp.idx:
            t = f"{n} 어디 있어?"; a = score(Sv[o], t)
            foils = [objs[i] for i in ev.choice(len(objs), 4, replace=False) if objs[i] != o][:3]
            rg = all(a > score(Sv[f], t) for f in foils)
        sp = float(Sv[o][hp.idx[n]]) if n in hp.idx else None
        rank = int(np.sum(Sv[o] > Sv[o][hp.idx[n]])) + 1 if n in hp.idx else None
        out.append(dict(o=o, n=n, ment=MENT[n], look=MENT_LOOK[n], inidx=n in hp.idx, formp=round(rp, 3), spec=sp, rank=rank, recall=rc, recog=rg, got=u))
    json.dump(out, open(f"/tmp/diag_{out_tag}_{age}.json", "w"), ensure_ascii=False)
def evaluate(age, seen):
    if SIZEP: size_update(seen)
    if DIAG_AT and age == DIAG_AT: diag(age, seen)
    objs = sorted(seen); recall = 0; rec4 = 0; ev = np.random.default_rng(3)
    Sv = {o: spec(WS[o]) for o in objs}
    for o in objs:
        n = nm(o); u, pr = hp.retrieve(WS[o])
        if u and pr >= 0.5 and ok(u, n): recall += 1
        if n in hp.idx and len(objs) > 4:
            t = f"{n} 어디 있어?"; a = score(Sv[o], t)
            foils = [objs[i] for i in ev.choice(len(objs), 4, replace=False) if objs[i] != o][:3]
            if all(a > score(Sv[f], t) for f in foils): rec4 += 1
    print(json.dumps(dict(태그=out_tag, 개월=age, 본물건=len(objs), 떠올림앎=recall, 알아들음=rec4, 비율=round(rec4 / max(1, len(objs)), 3), 소리덩이=len(hp.forms)), ensure_ascii=False), flush=True)
days = {}; order = []
for line in gzip.open(f"/home/claude/m3/rec_{rec_tag}.jsonl.gz", "rt"):
    try: r = json.loads(line)
    except ValueError: continue
    d = int(r[0])
    if d not in days: days[d] = []; order.append(d)
    days[d].append(r)
names_by_len = None
AOA_TAG = os.environ.get("AOA_TAG"); AOA_RC, AOA_RG = {}, {}; _aoa_last = [-99]
CDI_MARGIN = os.environ.get("CDI_MARGIN") == "1"
MARG = {}
if CDI_MARGIN:
    _ci = json.load(open("/tmp/cdi76_items.json")); CDI_NAMES = {a for al in _ci.values() for a in al}
    rng_m = np.random.default_rng(77)
def margin_check(age, seen):
    objs = sorted(o for o in seen if nm(o) in CDI_NAMES and nm(o) in hp.idx)
    if len(objs) < 6: return
    Sv = {o: spec(WS[o]) for o in objs}
    for o in objs:
        n = nm(o); t = f"{n} 어디 있어?"; a = score(Sv[o], t)
        others = [x for x in objs if x != o]; fo = [others[i] for i in rng_m.choice(len(others), min(5, len(others)), replace=False)]
        MARG.setdefault(n, []).append((round(age, 3), round(a - max(score(Sv[f], t) for f in fo), 6)))
def retrieve2(v):
    from siwon.fastword import PA_TAU, PA_S
    s_ = spec(v); i = int(np.argmax(s_))
    if s_[i] <= 0: return None, 0.0
    if os.environ.get("SIZEP_COMP") == "1":
        K_ = len(s_)
        while s_[i] > 0:
            best = None
            for j in getattr(hp, "ext", {}).get(hp.forms[i], ()):
                if j < K_ and s_[j] > s_[i] / 2 and (best is None or s_[j] > s_[best]): best = j
            if best is None: break
            i = best
    u = hp.forms[i]; m = hp.fw.B(u)
    return u, (float(1.0 / (1.0 + np.exp(-(m - PA_TAU) / PA_S))) if np.isfinite(m) else 0.0)
if SIZEP: hp.retrieve = retrieve2
def aoa_check(age, seen):
    if SIZEP: size_update(seen)
    if CDI_MARGIN: margin_check(age, seen)
    for o in sorted(seen):
        n = nm(o)
        if n not in AOA_RC:
            u, pr = hp.retrieve(WS[o])
            if u and pr >= 0.5 and ok(u, n): AOA_RC[n] = [round(age, 3), 0]
CUTS = [12, 15, 18, 21, 24]; seen = set(); nsel = {"고름": 0, "버림": 0, "따라감": 0}
for d in order:
    rows = days[d]
    if CUTS and rows[0][10] >= CUTS[0]:
        evaluate(CUTS.pop(0), seen)
        if AOA_TAG: json.dump(AOA_RC, open(f"/home/claude/m3/aoa_{AOA_TAG}.part.json", "w"), ensure_ascii=False)
        if CDI_MARGIN: json.dump(MARG, open(f"/home/claude/m3/marg_{AOA_TAG}.part.json", "w"), ensure_ascii=False)
        if DIAG_AT and not os.environ.get("DIAG_NOSTOP") and not [c for c in CUTS if c <= DIAG_AT]: break
    hp.refresh_known()
    if AOA_TAG and rows[0][10] < 24 and d - _aoa_last[0] >= 7:
        _aoa_last[0] = d; aoa_check(rows[0][10], seen)
    chunks = np.array_split(np.arange(len(rows)), AWAKE)
    for tick in range(48):
        asleep = tick >= AWAKE
        hp.start_tick(asleep)
        if asleep: continue
        for i in chunks[tick]:
            r = rows[i]
            if r[1] in ("self", "tv") or not r[2]: continue
            if NOUNKEEP is not None and NK_SET_ALL:
                _tk = str(r[3]).split(" "); _pos = []
                for _i, _w in enumerate(_tk):
                    _p = re.sub(r"[^가-힣]", "", _w); _n = _nk_noun(_p) if _p else None
                    if _n: _pos.append((_i, _n, _p))
                NKA_CNT["말"] += 1
                if _pos:
                    NKA_CNT["명사말"] += 1
                    if rng_nk.random() >= NOUNKEEP:
                        for _i, _n, _p in _pos:
                            _w = _tk[_i]; _k = _w.find(_p); _sfx = _p[len(_n):]
                            if _k >= 0: _tk[_i] = _w[:_k] + "이거" + _NKJS.get(_sfx, _sfx) + _w[_k + len(_p):]
                        r = list(r); r[3] = " ".join(_tk); NKA_CNT["바꿈"] += 1
            elif NOUNKEEP is not None:
                _tk = str(r[3]).split(" "); _hit = False
                for _i, _w in enumerate(_tk):
                    _p = re.sub(r"[^가-힣]", "", _w)
                    for _n in NK_NAMES:
                        if _p.startswith(_n) and len(_p) - len(_n) <= 2: _hit = True; break
                if _hit and rng_nk.random() >= NOUNKEEP and os.environ.get("NOUNKEEP_MODE") == "drop":
                    continue
                if _hit and rng_nk.random() >= NOUNKEEP and os.environ.get("NOUNKEEP_MODE") != "drop":
                    for _i, _w in enumerate(_tk):
                        for _n in NK_NAMES:
                            if _n in _w and len(re.sub(r"[^가-힣]", "", _w)) - len(_n) <= 2: _tk[_i] = _w.replace(_n, "이거", 1); break
                    r = list(r); r[3] = " ".join(_tk)
            if NAMEDROP is not None:
                _ejd = [re.sub(r"[^가-힣]", "", w) for w in str(r[3]).split()]
                if any(isobj(o) and any(e.startswith(nm(o)) and len(e) - len(nm(o)) <= 2 for e in _ejd) for o in {r[4]} | set(r[8] or []) | set(r[9] or [])) and rng_nd.random() < NAMEDROP:
                    continue
            foc = r[4] if isobj(r[4]) else None
            if foc: seen.add(foc)
            ctx = np.zeros(P)
            if r[6] in WS: ctx = ctx + 0.5 * WS[r[6]]
            for p in (r[7] or []):
                if p in WS: ctx = ctx + 0.7 * WS[p]
            bind = foc
            if S is not None and not RS_AFTER:
                ej = [re.sub(r"[^가-힣]", "", w) for w in str(r[3]).split()]
                tgt = None
                for o in [r[4]] + list(r[8] or []) + list(r[9] or []):
                    if isobj(o):
                        f = nm(o)
                        if any(e.startswith(f) and len(e) - len(f) <= 2 for e in ej): tgt = o; break
                if tgt is None and foc is not None and rng.random() < RS_FOLLOW: tgt = foc
                if rng.random() < S(r[10]):
                    nsel["고름"] += 1
                    if tgt is None: nsel["버림"] += 1
                    elif tgt != foc: nsel["따라감"] += 1
                    bind = tgt
            if REF_T is not None and bind is not None:
                ej2 = [re.sub(r"[^가-힣]", "", w) for w in str(r[3]).split()]
                named = {o for o in {r[4]} | set(r[8] or []) | set(r[9] or []) if isobj(o) and any(e.startswith(nm(o)) and len(e) - len(nm(o)) <= 2 for e in ej2)}
                if bind in named and rng_ref.random() < P_SWAP:
                    comp = sorted(o for o in set(r[8] or []) | set(r[9] or []) if isobj(o) and o not in named)
                    bind = comp[int(rng_ref.integers(len(comp)))] if comp else None
                    nsel["버림"] += 1
                if COMPLOOK and named and bind not in named and len(hp.forms) and (not CL_AGE or rng_ref.random() < cl_p(r[10])):
                    nlook["다른곳"] += 1
                    cand = sorted({o for o in [bind] + list(r[8] or []) + list(r[9] or []) if o is not None and isobj(o)})
                    if cand:
                        sc = np.array([score(spec(WS[o]), r[3]) for o in cand])
                        if sc.max() - sc.min() > 1e-12:
                            best = [o for o, v in zip(cand, sc) if v >= sc.max() - 1e-12]
                            nb = best[int(rng_ref.integers(len(best)))]
                            if nb in named: nlook["고쳐짐"] += 1
                            bind = nb
            if S is not None and RS_AFTER:
                ej = [re.sub(r"[^가-힣]", "", w) for w in str(r[3]).split()]
                tgt = None
                for o in [r[4]] + list(r[8] or []) + list(r[9] or []):
                    if isobj(o):
                        f = nm(o)
                        if any(e.startswith(f) and len(e) - len(f) <= 2 for e in ej): tgt = o; break
                if tgt is None and foc is not None and rng.random() < RS_FOLLOW: tgt = foc
                if rng.random() < S(r[10]):
                    nsel["고름"] += 1
                    if tgt is None: nsel["버림"] += 1
                    elif tgt != bind: nsel["따라감"] += 1
                    bind = tgt
            if JA_S is not None and bind is not None and rng_ja.random() >= JA_S(r[10]):
                bind = None
            if DIAG_AT:
                ej = [re.sub(r"[^가-힣]", "", w) for w in str(r[3]).split()]
                for o in {r[4]} | set(r[8] or []) | set(r[9] or []):
                    if isobj(o):
                        f = nm(o)
                        if any(e.startswith(f) and len(e) - len(f) <= 2 for e in ej):
                            MENT[f] += 1
                            if o == bind: MENT_LOOK[f] += 1
            if NAMEMISS:
                ej4 = [re.sub(r"[^가-힣]", "", w) for w in str(r[3]).split()]
                nms4 = sorted({nm(o) for o in {r[4]} | set(r[8] or []) | set(r[9] or []) if isobj(o) and any(e.startswith(nm(o)) and len(e) - len(nm(o)) <= 2 for e in ej4)}, key=len, reverse=True)
                if nms4:
                    toks = str(r[3]).split(" ")
                    for ti, tok in enumerate(toks):
                        for f in nms4:
                            if f in tok and rng_miss.random() < (NM_Q(r[10]) if NM_Q else NAMEMISS):
                                if MISS_DROP:
                                    toks[ti] = tok.replace(f, "", 1); break
                                k = int(rng_miss.integers(len(f))); g = f[:k] + _SYLS[int(rng_miss.integers(len(_SYLS)))] + f[k + 1:]
                                toks[ti] = tok.replace(f, g, 1); break
                    r = list(r); r[3] = " ".join(toks)
            if NAMETHIN:
                ej3 = [re.sub(r"[^가-힣]", "", w) for w in str(r[3]).split()]
                nms = sorted({nm(o) for o in {r[4]} | set(r[8] or []) | set(r[9] or []) if isobj(o) and any(e.startswith(nm(o)) and len(e) - len(nm(o)) <= 2 for e in ej3)}, key=len, reverse=True)
                if nms: r = list(r); r[3] = thin_text(str(r[3]), nms)
            if _eta_pow is not None: _HM.ETA = 0.001 * (r[10] / 13.0) ** _eta_pow
            _FWC.CUR_AGE[0] = r[10]
            if INSCALE is not None and INSCALE < 1 and rng_in.random() >= INSCALE:
                continue
            hp.hear(r[3], WS[bind] if bind else None, ctx)
            if INSCALE is not None and INSCALE > 1 and rng_in.random() < INSCALE - 1:
                hp.hear(r[3], WS[bind] if bind else None, ctx)
            if SEGAUDIT and _last[0] is not None and r[10] < 24:
                text, us, sg = _last[0]; _last[0] = None
                ej = [re.sub(r"[^가-힣]", "", w) for w in str(r[3]).split()]
                for o in {r[4]} | set(r[8] or []) | set(r[9] or []):
                    if isobj(o):
                        f = nm(o)
                        if any(e.startswith(f) and len(e) - len(f) <= 2 for e in ej):
                            b = "a" if r[10] < 18 else "b"
                            AUD_M[(f, b)] += 1; AUD_G[(f, b)] += (f in us)
                            if f not in us and len(AUD_EX.setdefault(f, [])) < 4: AUD_EX[f].append((round(r[10], 1), text, sg))
while CUTS: evaluate(CUTS.pop(0), seen)
if NAMETHIN: print(json.dumps(dict(태그=out_tag, 이름솎기=nthin), ensure_ascii=False))
if COMPLOOK: print(json.dumps(dict(태그=out_tag, 눈옮김=nlook), ensure_ascii=False))
if AOA_TAG: json.dump(AOA_RC, open(f"/home/claude/m3/aoa_{AOA_TAG}.json", "w"), ensure_ascii=False)
if CDI_MARGIN: json.dump(MARG, open(f"/home/claude/m3/marg_{AOA_TAG}.json", "w"), ensure_ascii=False)
if NOUNKEEP is not None and NK_SET_ALL: print(json.dumps(dict(태그=out_tag, 이거바꿈=NKA_CNT), ensure_ascii=False), flush=True)
if SEGAUDIT:
    json.dump(dict(m={f"{k[0]}|{k[1]}": v for k, v in AUD_M.items()}, g={f"{k[0]}|{k[1]}": v for k, v in AUD_G.items()}, ex=AUD_EX), open(f"/tmp/segaudit_{out_tag}.json", "w"), ensure_ascii=False)
if S is not None or REF_T is not None: print(json.dumps(dict(태그=out_tag, 지칭선택=nsel), ensure_ascii=False))
