import numpy as np
from collections import Counter

PA_A, PA_C, PA_TAU, PA_S, PA_H = 0.167, 0.232, -0.669, 0.252, 0.031
import os as _os_if
_INFF = _os_if.environ.get("SIWON_INFF")
CUR_AGE = [None]
if _INFF:
    _IF_PTS = sorted((float(a), float(v)) for a, v in (x.split(":") for x in _INFF.split(",")))
def _alpha():
    if _INFF and CUR_AGE[0] is not None:
        return float(np.interp(CUR_AGE[0], [a for a, _ in _IF_PTS], [v for _, v in _IF_PTS]))
    return PA_A
KEEP, TOP, MAXSYL = 64, 10, 5
import os as _os_sc
SEGCHUNK = _os_sc.environ.get("SIWON_SEGCHUNK") == "1"
TPFB = _os_sc.environ.get("SIWON_TPFB") == "1"
_sd = _os_sc.environ.get("SIWON_SEGDEV")
if _sd:
    _sdp = sorted((float(x.split(":")[0]), float(x.split(":")[1])) for x in _sd.split(","))
    SEGDEV = lambda a, _p=_sdp: float(np.interp(a, [q for q, _ in _p], [v for _, v in _p]))
else:
    SEGDEV = None
_SD_RNG = np.random.default_rng(31)
import os as _os
USE_S = _os.environ.get("SIWON_FW_S", "1") == "1"


def units(text):
    out = set()
    for w in text.split():
        syl = "".join(ch for ch in w if 0xAC00 <= ord(ch) <= 0xD7A3)
        if not syl:
            continue
        for k in range(1, min(len(syl), MAXSYL) + 1):
            out.add(syl[:k])
    return out


class FastWord:
    def __init__(self):
        self.clock = 0.0
        self.t, self.d = {}, {}
        self.tail = {}
        self.co = {}
        self.ok = {}
        self.dirty = set()
        self.nu, self.N = Counter(), 0

    def tick(self, seconds, asleep):
        self.clock += seconds * (PA_H if asleep else 1.0)

    def B(self, u, now=None):
        now = self.clock if now is None else now
        t = self.t.get(u)
        if not t:
            return -np.inf
        x = np.maximum(now - np.asarray(t), 1.0)
        tot = float(np.sum(x ** (-np.asarray(self.d[u]))))
        tl = self.tail.get(u)
        if tl:
            n, t0, t1, ds = tl; dd = ds / n
            X0, X1 = max(1.0, now - t1), max(1.0, now - t0)
            tot += n * (X0 ** (-dd) if X1 - X0 < 1.0 else (X1 ** (1 - dd) - X0 ** (1 - dd)) / ((1 - dd) * (X1 - X0)))
        return float(np.log(tot)) if tot > 0 else -np.inf

    def add(self, focus, text, us=None):
        now = self.clock
        us = units(text) if us is None else us
        for u in us:
            m = self.B(u, now)
            _a = _alpha(); d = _a if not np.isfinite(m) else PA_C * float(np.exp(m)) + _a
            t = self.t.setdefault(u, []); dl = self.d.setdefault(u, [])
            t.append(now); dl.append(d)
            if len(t) > KEEP:
                n, t0, t1, ds = self.tail.get(u, (0, t[0], t[0], 0.0))
                self.tail[u] = (n + 1, min(t0, t[0]), max(t1, t[0]), ds + dl[0])
                del t[0]; del dl[0]
        if focus is not None and us:
            self.co.setdefault(focus, Counter()).update(us)
            self.nu.update(us); self.N += len(us)
            self.dirty.add(focus)

    def candidates(self, o):
        c = self.co.get(o)
        return [u for u, _ in c.most_common(TOP)] if c else []

    def retrieve(self, o, rng=None):
        best, bm = None, -np.inf
        c = self.co.get(o); no = sum(c.values()) if c else 0
        for u in self.ok.get(o, ()):
            m = self.B(u) + (float(np.log((c[u] / no) / (self.nu[u] / self.N))) if USE_S else 0.0)
            if m > bm or (m == bm and best is not None and len(u) > len(best)):
                best, bm = u, m
        if best is None:
            return None, 0.0
        return best, float(1.0 / (1.0 + np.exp(-(bm - PA_TAU) / PA_S)))


def meaning_gate(fw, objs, sigs, vec_of, all_sig_names):
    S = np.array([sigs[n] for n in all_sig_names], float)
    Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    idx = {n: i for i, n in enumerate(all_sig_names)}
    forms = sorted({u for o in objs for u in fw.candidates(o)})
    if not forms:
        return
    V = np.array([vec_of(u) for u in forms]); V = V - V.mean(0)
    sc = (V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)) @ Sn.T
    row = {u: i for i, u in enumerate(forms)}
    for o in objs:
        if o not in idx:
            continue
        j = idx[o]; keep = []
        for u in fw.candidates(o):
            r = sc[row[u]]
            if np.mean(np.delete(r, j) < r[j]) >= 0.8:
                keep.append(u)
        fw.ok[o] = keep


class Segmenter:
    def __init__(self):
        self.uni, self.bi = Counter(), Counter()

    @staticmethod
    def chunks(text):
        out, cur = [], []
        for ch in text:
            if 0xAC00 <= ord(ch) <= 0xD7A3:
                cur.append(ch)
            elif ch == " ":
                continue
            else:
                if cur: out.append(cur)
                cur = []
        if cur: out.append(cur)
        return out

    def segs(self, text, learn=True, known=None):
        out = []
        for c in self.chunks(text):
            if known:
                pieces, st, i = [], 0, 0
                while i < len(c):
                    hit = 0
                    for L in range(min(MAXSYL, len(c) - i), 1, -1):
                        if "".join(c[i:i + L]) in known:
                            hit = L; break
                    if hit:
                        if i > st: pieces.append((c[st:i], False))
                        pieces.append((c[i:i + hit], True)); i += hit; st = i
                    else:
                        i += 1
                if st < len(c): pieces.append((c[st:], False))
                for pc, kn in pieces:
                    out.extend(["".join(pc)] if kn else self._tp(pc))
                if learn:
                    self.uni.update(c[:-1]); self.bi.update(zip(c, c[1:]))
                    if TPFB: self.__dict__.setdefault("uni_b", Counter()).update(c[1:])
                continue
            tp, cut = self._cuts(c)
            st = 0
            for i in cut:
                out.append("".join(c[st:i + 1])); st = i + 1
            out.append("".join(c[st:]))
            if learn:
                self.uni.update(c[:-1]); self.bi.update(zip(c, c[1:]))
                if TPFB: self.__dict__.setdefault("uni_b", Counter()).update(c[1:])
        return out

    def _cuts(self, c):
        tp = [self.bi[(a, b)] / self.uni[a] if self.uni[a] else 0.0 for a, b in zip(c, c[1:])]
        if not TPFB:
            cut = [i for i in range(len(tp)) if len(tp) > 1 and (i == 0 or tp[i] < tp[i - 1]) and (i == len(tp) - 1 or tp[i] < tp[i + 1])]
            return tp, cut
        ub = self.__dict__.get("uni_b")
        if ub is None:
            ub = Counter()
            for (a, b), n in self.bi.items(): ub[b] += n
            self.uni_b = ub
        v = [(self.bi[(a, b)] / self.uni[a] if self.uni[a] else 0.0) / 2 + (self.bi[(a, b)] / ub[b] if ub[b] else 0.0) / 2 for a, b in zip(c, c[1:])]
        cut = [i for i in range(1, len(v) - 1) if v[i] < v[i - 1] and v[i] < v[i + 1]]
        return v, cut

    def _tp(self, c):
        out = []
        if not c: return out
        tp, cut = self._cuts(c)
        st = 0
        for i in cut:
            out.append("".join(c[st:i + 1])); st = i + 1
        out.append("".join(c[st:]))
        return out

    def units(self, text, learn=True, known=None):
        out = set()
        for w in self.segs(text, learn, known):
            for k in range(1, min(len(w), MAXSYL) + 1):
                out.add(w[:k])
        if SEGCHUNK:
            for c in self.chunks(text):
                if 2 <= len(c) <= MAXSYL:
                    out.add("".join(c))
        return out

    def units_dev(self, text, learn=True, known=None, age=None):
        out = set()
        m = SEGDEV(age) if (SEGDEV is not None and age is not None) else 1.0
        for c in self.chunks(text):
            ct = "".join(c)
            segs = self.segs(ct, learn, known)
            for i, w in enumerate(segs):
                if 0 < i < len(segs) - 1 and _SD_RNG.random() >= m:
                    continue
                for k in range(1, min(len(w), MAXSYL) + 1):
                    out.add(w[:k])
            if SEGCHUNK and 2 <= len(c) <= MAXSYL:
                out.add(ct)
        return out


def add_scene(fw, scene, us, n_obj):
    now = fw.clock
    us = list(us)
    for u in us:
        m = fw.B(u, now)
        _a = _alpha(); d = _a if not np.isfinite(m) else PA_C * float(np.exp(m)) + _a
        t = fw.t.setdefault(u, []); dl = fw.d.setdefault(u, [])
        t.append(now); dl.append(d)
        if len(t) > KEEP:
            n, t0, t1, ds = fw.tail.get(u, (0, t[0], t[0], 0.0))
            fw.tail[u] = (n + 1, min(t0, t[0]), max(t1, t[0]), ds + dl[0])
            del t[0]; del dl[0]
    if not scene or not us:
        return
    tw = fw.__dict__.setdefault("tw", Counter())
    inv = fw.__dict__.setdefault("inv", {})
    M = max(1, n_obj)
    for o in scene:
        ps = [((inv.get(u, {}).get(o, 0.0)) + 1.0 / M) / (tw[u] + 1.0) for u in us]
        z = sum(ps)
        c = fw.co.setdefault(o, Counter())
        for u, p in zip(us, ps):
            a = p / z
            c[u] += a; inv.setdefault(u, Counter())[o] += a; tw[u] += a
            fw.nu[u] += a; fw.N += a
        fw.dirty.add(o)
