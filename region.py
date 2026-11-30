import numpy as np
from .brain import Brain
from .hangul import V, SYL

import os as _os
REGIONS = [("감각", 48), ("얼굴·시선", 24), ("섬엽·대상", 24), ("편도체", 16), ("해마", 16), ("기저핵", 32), ("전두엽", 32),
           ("언어", int(_os.environ.get("SIWON_LANGN", "48")))]
AUD = _os.environ.get("SIWON_AUD") == "1"
if AUD:
    REGIONS = REGIONS + [("청각", 24)]
H_REGION = sum(n for _, n in REGIONS)

from .world import P as _P
S_GROUPS = {"욕구": (0, 7), "느린상태": (7, 10), "촉감": (10, 15), "모양": (15, 15 + _P), "목소리": (15 + _P, 21 + _P),
            "말투": (21 + _P, 25 + _P), "상대행동": (25 + _P, 37 + _P), "내바람": (37 + _P, 49 + _P), "좋고나쁨": (49 + _P, 50 + _P),
            "흥분": (50 + _P, 51 + _P), "나를봄": (51 + _P, 52 + _P), "상대얼굴": (52 + _P, 56 + _P), "내얼굴": (56 + _P, 61 + _P),
            "떠올림": (61 + _P, 62 + _P)}
if _os.environ.get("SIWON_NOVEL") == "1":
    S_GROUPS["새로움"] = (62 + _P, 63 + _P)

INPUTS = {"감각": ["소리", "촉감", "모양", "목소리", "말투"],
          "얼굴·시선": ["나를봄", "상대얼굴", "목소리", "말투", "상대행동"],
          "섬엽·대상": ["욕구", "느린상태", "촉감", "좋고나쁨", "흥분", "내얼굴", "상대얼굴"],
          "편도체": ["모양", "목소리", "말투", "상대얼굴", "흥분"],
          "해마": ["떠올림", "모양", "목소리"],
          "기저핵": ["욕구", "내바람", "좋고나쁨"],
          "전두엽": [],
          "언어": ["소리", "목소리", "말투", "상대행동", "내바람"]}
if AUD:
    INPUTS["청각"] = ["소리", "목소리", "말투"]
if _os.environ.get("SIWON_MULTI") == "1":
    _x0 = 62 + _P + (1 if "새로움" in S_GROUPS else 0)
    S_GROUPS["물건A"] = (_x0, _x0 + _P); S_GROUPS["물건B"] = (_x0 + _P, _x0 + 2 * _P)
    for _r in ("감각", "편도체", "해마"):
        INPUTS[_r] = INPUTS[_r] + ["물건A", "물건B"]
if _os.environ.get("SIWON_SNOV") == "1":
    _x1 = 62 + _P + (1 if "새로움" in S_GROUPS else 0) + (2 * _P if "물건A" in S_GROUPS else 0)
    S_GROUPS["소리새로움"] = (_x1, _x1 + 1)
    for _r in ("감각", "섬엽·대상", "편도체", "해마", "언어"):
        INPUTS[_r] = INPUTS[_r] + ["소리새로움"]
if "새로움" in S_GROUPS:
    for _r in ("감각", "섬엽·대상", "편도체", "해마", "언어"):
        INPUTS[_r] = INPUTS[_r] + ["새로움"]

LINKS = {"감각": ["얼굴·시선", "섬엽·대상", "편도체", "해마", "기저핵", "언어"],
         "얼굴·시선": ["편도체", "섬엽·대상", "해마", "기저핵", "전두엽", "언어"],
         "섬엽·대상": ["편도체", "기저핵", "전두엽", "언어", "얼굴·시선"],
         "편도체": ["섬엽·대상", "기저핵", "전두엽", "해마", "얼굴·시선"],
         "해마": ["전두엽", "기저핵", "언어", "편도체"],
         "기저핵": ["전두엽", "언어"],
         "전두엽": ["기저핵", "언어", "편도체", "얼굴·시선", "해마", "섬엽·대상"],
         "언어": ["전두엽", "감각", "기저핵", "얼굴·시선", "해마"]}

if AUD:
    LINKS["청각"] = ["감각", "언어", "해마"]
OUT_SPEECH = ["언어", "감각"]
OUT_VISION = ["감각", "해마"]
if AUD:
    OUT_VISION = ["청각"]
OUT_TOUCH = ["감각", "섬엽·대상"]
OUT_ACTION = ["기저핵", "전두엽"]
OUT_VALUE = ["기저핵", "편도체", "섬엽·대상"]
ACTION_STATE = ["욕구", "내바람"]
VALUE_STATE = ["욕구", "좋고나쁨"]

MATURE = {"감각": (0.6, 12), "기저핵": (0.6, 12), "편도체": (0.6, 12), "얼굴·시선": (0.5, 24),
          "섬엽·대상": (0.4, 24), "해마": (0.3, 24), "언어": (0.3, 36)}
if AUD:
    MATURE["청각"] = MATURE["감각"]


def _slices():
    out, i = {}, 0
    for name, n in REGIONS:
        out[name] = slice(i, i + n); i += n
    return out


SL = _slices()
LANG_IDX = np.arange(H_REGION)[SL["언어"]]
KWTA = float(_os.environ["SIWON_KWTA"]) if _os.environ.get("SIWON_KWTA") else None


import ctypes as _ct
try:
    _ADAM = _ct.CDLL(_os.path.join(_os.path.dirname(__file__), _os.environ.get("SIWON_ADAMLIB", "_adam.so"))).adam
    _ADAM.restype = None
    _ADAM.argtypes = [_ct.c_void_p] * 4 + [_ct.c_long] * 4 + [_ct.c_double] * 8
except OSError:
    _ADAM = None
try:
    _ADAM32 = _ct.CDLL(_os.path.join(_os.path.dirname(__file__), "_adam32.so")).adam32
    _ADAM32.restype = None
    _ADAM32.argtypes = [_ct.c_void_p] * 4 + [_ct.c_long] + [_ct.c_float] * 8
except OSError:
    _ADAM32 = None


def _rows(a):
    if a.ndim == 1:
        return 1, a.shape[0], 0
    assert a.ndim == 2 and a.strides[1] == 8
    return a.shape[0], a.shape[1], a.strides[0] // 8


def _adam_c(gx, m_, v_, px, sc, b1, b2, c1, c2, lr):
    if gx.ndim == 2 and gx.strides[1] != 8 or gx.ndim == 1 and gx.strides[0] != 8:
        gx = np.ascontiguousarray(gx)
    nr, nc, rg = _rows(gx); _, _, rs = _rows(m_)
    assert m_.strides == v_.strides == px.strides and m_.dtype == gx.dtype == np.float64
    _ADAM(gx.ctypes.data, m_.ctypes.data, v_.ctypes.data, px.ctypes.data, nr, nc, rg, rs,
          sc, b1, 1 - b1, b2, 1 - b2, c1, c2, lr)


def pfc_fraction(genome, age_m):
    eff = age_m * genome.get("전두엽", 1.0)
    return 0.1 + 0.4 * min(1.0, max(0.0, eff - 6.5) / 29.5)


class RegionalBrain(Brain):
    kind = "region"

    def __init__(self, H, De, Ds, Kc, seed):
        assert H == H_REGION
        super().__init__(H, De, Ds, Kc, seed)
        self._masks()
        for k, m in self.mk.items():
            self.p[k] = self.p[k] * m
        if SYL and not self.mk["Ws"].any():
            self._ws_off = True; self._zws = np.zeros_like(self.p["Ws"])
        for i in range(H)[SL["전두엽"]]:
            self.p["b"][i] = 2.0

    def _masks(self):
        H, De, Ds, Kc = self.H, self.De, self.Ds, self.Kc
        D = De + Ds
        mx = np.zeros((H, D))
        for reg, ins in INPUTS.items():
            for g in ins:
                if g == "소리":
                    mx[SL[reg], :De] = 1.0
                else:
                    a, b = S_GROUPS[g]; mx[SL[reg], De + a:De + b] = 1.0
        mh = np.zeros((H, H))
        for src, dsts in LINKS.items():
            mh[SL[src], SL[src]] = 1.0
            for d in dsts:
                mh[SL[d], SL[src]] = 1.0
        cols = lambda regs: np.isin(np.arange(H), np.concatenate([np.arange(H)[SL[r]] for r in regs])).astype(float)
        scols = lambda groups: np.isin(np.arange(Ds), np.concatenate([np.arange(*S_GROUPS[g]) for g in groups])).astype(float)
        self.mk = {"Wx": np.tile(mx, (3, 1)), "Wh": np.tile(mh, (3, 1)),
                   "Wo": np.tile(cols(OUT_SPEECH), (V, 1)), "Ws": np.zeros((V, Ds)),
                   "M": np.tile(cols(OUT_ACTION), (Kc, 1)), "Ms": np.tile(scols(ACTION_STATE), (Kc, 1)),
                   "wv": cols(OUT_VALUE), "wvs": scols(VALUE_STATE)}
        if "Wvis" in self.p:
            self.mk["Wvis"] = np.tile(cols(OUT_VISION), (self.p["Wvis"].shape[0], 1))
            self.mk["Wt"] = np.tile(cols(OUT_TOUCH), (self.p["Wt"].shape[0], 1))

    def _blocks(self):
        if getattr(self, "_blk", None) is None:
            self._blk = {}
            for k, m in self.mk.items():
                if k not in self.p or m.ndim != 2:
                    continue
                cols = np.flatnonzero(m.any(axis=0))
                rows_all = bool(m[:, cols].all()) if len(cols) else True
                if not rows_all:
                    continue
                runs, st = [], None
                for i, c in enumerate(cols):
                    if st is None: st = c
                    if i + 1 == len(cols) or cols[i + 1] != c + 1:
                        runs.append(slice(st, c + 1)); st = None
                self._blk[k] = runs
        return self._blk

    def train(self, h0, prev, nxt, S, w, mask, lr, acts=(), clip=5.0, vis=None):
        if SYL:
            return self._train_blocks(h0, prev, nxt, S, w, mask, lr, acts, clip, vis)
        g, nll, P = self.grads(h0, prev, nxt, S, w, mask, acts, vis=vis)
        for k, m in self.mk.items():
            if k in g:
                g[k] *= m
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        sc = min(1.0, clip / (norm + 1e-9))
        self.t += 1
        b1, b2 = 0.9, 0.999
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        if _ADAM32 is not None and self.p["Wx"].dtype == np.float32:
            for k in self.p:
                gk = g[k] if (g[k].dtype == np.float32 and g[k].flags.c_contiguous) else np.ascontiguousarray(g[k], np.float32)
                _ADAM32(gk.ctypes.data, self.m[k].ctypes.data, self.v[k].ctypes.data, self.p[k].ctypes.data, gk.size,
                        sc, b1, 1 - b1, b2, 1 - b2, c1, c2, lr)
            return nll, P
        if _ADAM is not None and _os.environ.get("SIWON_PYADAM") != "1" and self.p["Wx"].dtype == np.float64:
            for k in self.p:
                _adam_c(g[k], self.m[k], self.v[k], self.p[k], sc, b1, b2, c1, c2, lr)
            return nll, P
        for k in self.p:
            gk = g[k] * sc
            m_, v_ = self.m[k], self.v[k]
            m_ *= b1; t1 = (1 - b1) * gk; m_ += t1
            v_ *= b2; t1 = (1 - b2) * gk; t1 *= gk; v_ += t1
            vh = v_ / c2; np.sqrt(vh, out=vh); vh += 1e-8
            mh = m_ / c1; mh *= lr; mh /= vh
            self.p[k] -= mh
        return nll, P

    def _train_blocks(self, h0, prev, nxt, S, w, mask, lr, acts, clip, vis):
        g, nll, P = self.grads(h0, prev, nxt, S, w, mask, acts, vis=vis)
        blk = self._blocks()
        parts = {}
        for k in self.p:
            if k in blk:
                parts[k] = [(g[k][:, sl], self.m[k][:, sl], self.v[k][:, sl], self.p[k][:, sl]) for sl in blk[k]]
            else:
                if k in self.mk:
                    g[k] *= self.mk[k]
                parts[k] = [(g[k], self.m[k], self.v[k], self.p[k])]
        norm = np.sqrt(sum(float((x * x).sum()) for L in parts.values() for x, _, _, _ in L))
        sc = min(1.0, clip / (norm + 1e-9))
        self.t += 1
        b1, b2 = 0.9, 0.999
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        if _ADAM is not None:
            for L in parts.values():
                for gx, m_, v_, px in L:
                    _adam_c(gx, m_, v_, px, sc, b1, b2, c1, c2, lr)
            return nll, P
        for L in parts.values():
            for gx, m_, v_, px in L:
                gk = gx * sc
                m_ *= b1; t1 = (1 - b1) * gk; m_ += t1
                v_ *= b2; t1 = (1 - b2) * gk; t1 *= gk; v_ += t1
                vh = v_ / c2; np.sqrt(vh, out=vh); vh += 1e-8
                mh = m_ / c1; mh *= lr; mh /= vh
                px -= mh
        return nll, P

    def maturity(self, genome, age_m):
        m = np.zeros(self.H)
        for name, n in REGIONS:
            if name == "전두엽":
                f = pfc_fraction(genome, age_m)
            else:
                f0, full = MATURE[name]
                f = f0 + (1 - f0) * min(1.0, age_m / full)
            k = max(2, int(round(n * f)))
            m[np.arange(self.H)[SL[name]][:k]] = 1.0
        return m

    def _gate(self, hp, mask):
        if KWTA is None:
            return mask
        m = mask.copy()
        idx = LANG_IDX[mask[LANG_IDX] > 0]
        k = max(1, int(round(KWTA * len(idx))))
        if len(idx) > k:
            m[idx[np.argsort(np.abs(hp[idx]))[:-k]]] = 0.0
        return m

    def to_dict(self):
        d = super().to_dict(); d["kind"] = "region"
        return d


def brain_from_dict(d):
    if d.get("kind") == "region":
        b = RegionalBrain(d["H"], d["De"], d["Ds"], d["Kc"], 0)
    else:
        b = Brain(d["H"], d["De"], d["Ds"], d["Kc"], 0)
    b.t = d["t"]
    for name in ("p", "m", "v"):
        setattr(b, name, {k: v.astype(np.float64) for k, v in d[name].items()})
    return b
