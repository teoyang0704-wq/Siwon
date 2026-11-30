import numpy as np
from .fastword import FastWord, Segmenter, PA_TAU, PA_S, PA_H

ETA = 0.001
import os as _os
HCOMP = _os.environ.get("SIWON_HCOMP") == "1"
HSPEC = _os.environ.get("SIWON_HSPEC") == "1"
HCONC = _os.environ.get("SIWON_HCONC") == "1"
SEED = 2026
HNS = float(_os.environ.get("SIWON_HNS", "5"))
RETAGE = _os.environ.get("SIWON_RETAGE") == "1"
def _ret_factor(age):
    if not RETAGE or age is None:
        return 1.0
    a = min(max(age, 6.0), 18.0); R = 2.0 + (a - 6.0) * (11.0 / 12.0)
    return 13.0 / R


class Hippo:
    def __init__(self, P):
        self.P = P
        self.NS = int(round(HNS * P)); self.KS = max(1, int(round(0.03 * self.NS)))
        self.eta_scale = 21.0 / (2 * self.KS + 1)
        rs = np.random.default_rng(SEED)
        self.R_O = rs.normal(size=(self.NS, P)).astype(np.float32)
        self.R_C = rs.normal(size=(self.NS, P)).astype(np.float32)
        self.DIM = 2 * self.NS + 1
        self.seg, self.fw = Segmenter(), FastWord()
        self.idx, self.forms = {}, []
        self.Wt = np.zeros((self.DIM, 4096), np.float32)
        self.known = set()
        self.n = 0

    def start_tick(self, asleep):
        from .fastword import CUR_AGE as _CA0
        self.rf = _ret_factor(_CA0[0])
        self.T = getattr(self, "T", 0.0) + 1800.0 * (PA_H if asleep else 1.0) * self.rf
        self.k = 0; self.fw.clock = self.T

    def refresh_known(self):
        self.known = {u for u in self.fw.t if len(u) >= 2 and self.fw.B(u) >= PA_TAU}
        if HSPEC:
            fam = self.known | {u for u in self.fw.t if len(u) == 1 and self.fw.B(u) >= PA_TAU}
            self.fam_idx = np.array(sorted(self.idx[u] for u in fam if u in self.idx), int)
        if HCOMP:
            K = len(self.forms)
            self.cbar = self.KS * self.Wt[:self.NS, :K].mean(0)
            if HCONC:
                Wp = np.maximum(self.Wt[:self.NS, :K], 0).astype(np.float64); tot = Wp.sum(0)
                P_ = np.divide(Wp, tot, out=np.zeros_like(Wp), where=tot > 0)
                H = -(P_ * np.log(np.where(P_ > 0, P_, 1.0))).sum(0) / np.log(self.NS)
                self.conc = np.where(tot > 0, 1.0 - H, 0.0)
            ext = {}
            for j, u in enumerate(self.forms):
                for t in range(1, len(u)):
                    if u[:t] in self.idx:
                        ext.setdefault(u[:t], []).append(j)
            self.ext = ext

    def _kwta(self, z):
        return np.argpartition(z, -self.KS)[-self.KS:]

    def obj_cells(self, v):
        return self._kwta(self.R_O @ np.asarray(v, np.float32))

    def cells(self, obj_vec, ctx_vec):
        act = []
        if isinstance(obj_vec, (list, tuple)):
            for v in obj_vec:
                if v is not None: act += list(self.obj_cells(v))
            act = list(dict.fromkeys(act))
        elif obj_vec is not None:
            act += list(self.obj_cells(obj_vec))
        if ctx_vec is not None and np.any(ctx_vec):
            act += list(self.NS + self._kwta(self.R_C @ np.asarray(ctx_vec, np.float32)))
        return np.array(act + [2 * self.NS], int)

    def _ids(self, us):
        out = []
        for u in us:
            i = self.idx.get(u)
            if i is None:
                i = len(self.forms); self.idx[u] = i; self.forms.append(u)
                if i >= self.Wt.shape[1]:
                    self.Wt = np.concatenate([self.Wt, np.zeros((self.DIM, self.Wt.shape[1]), np.float32)], 1)
            out.append(i)
        return out

    def hear(self, text, obj_vec, ctx_vec):
        self.fw.clock = getattr(self, "T", 0.0) + 3.0 * getattr(self, "rf", 1.0) * min(getattr(self, "k", 0), 590); self.k = getattr(self, "k", 0) + 1
        from .fastword import SEGDEV as _SDV, CUR_AGE as _CA
        us = self.seg.units_dev(text, known=self.known, age=_CA[0]) if _SDV is not None else self.seg.units(text, known=self.known)
        self.fw.add(None, text, us)
        self.last_us = us
        if not us:
            return
        x = self.cells(obj_vec, ctx_vec)
        ii = self._ids(us); K = len(self.forms)
        a = self.Wt[x, :K].sum(0); y = np.zeros(K, np.float32); y[ii] = 1.0
        self.Wt[x, :K] += np.float32(ETA * getattr(self, "eta_scale", 1.0)) * (y - a)[None, :]
        self.n += 1

    def retrieve(self, obj_vec):
        K = len(self.forms)
        if K == 0 or obj_vec is None:
            return None, 0.0
        c = self.Wt[self.obj_cells(obj_vec), :K].sum(0)
        if HCOMP and getattr(self, "cbar", None) is not None:
            s = c.copy(); nb = min(K, len(self.cbar)); s[:nb] -= self.cbar[:nb]
            if HCONC and getattr(self, "conc", None) is not None:
                cc = np.zeros(K); m = min(K, len(self.conc)); cc[:m] = self.conc[:m]; s = s * cc
            if HSPEC:
                c0 = float(np.mean(self.cbar)) if len(self.cbar) else 1.0
                s[:nb] = s[:nb] / (self.cbar[:nb] + c0); s[nb:] = s[nb:] / c0
                fi = getattr(self, "fam_idx", None)
                if fi is not None:
                    keep = np.zeros(K, bool); keep[fi[fi < K]] = True; s[~keep] = -1e9
            i = int(np.argmax(s))
            while s[i] > 0:
                best = None
                for j in self.ext.get(self.forms[i], ()):
                    if j < K and s[j] > s[i] / 2 and (best is None or s[j] > s[best]):
                        best = j
                if best is None:
                    break
                i = best
            u = self.forms[i]
        else:
            i = int(np.argmax(c)); u = self.forms[i]
        m = self.fw.B(u)
        return u, float(1.0 / (1.0 + np.exp(-(m - PA_TAU) / PA_S))) if np.isfinite(m) else 0.0

    def __getstate__(self):
        d = dict(self.__dict__); d["Wt"] = self.Wt[:, :len(self.forms)].copy(); return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        K = self.Wt.shape[1]; cap = max(4096, 1 << (K - 1).bit_length()) if K else 4096
        W = np.zeros((self.DIM, cap), np.float32); W[:, :K] = self.Wt; self.Wt = W
