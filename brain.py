import os
import numpy as np
from .hangul import T_SP, EOU, V, T_SENS, N_SENS, COST, SYL, T_JONG
_COST = np.array(COST)
from .world import P as _PV

MODAL = os.environ.get("SIWON_MODAL") == "1"
LAM_VIS = 1.0


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


import ctypes as _ct
CGRU = os.environ.get("SIWON_CGRU") == "1" and os.environ.get("SIWON_KWTA") is None
_G = None
if CGRU:
    _G = _ct.CDLL(os.path.join(os.path.dirname(__file__), "_gru.so"))
    _vp, _l, _i = _ct.c_void_p, _ct.c_long, _ct.c_int
    _G.gru_step.argtypes = [_vp, _l, _l, _vp, _l, _vp, _vp, _vp, _l, _vp, _vp, _vp, _l, _vp, _l, _vp, _i, _i, _l, _l, _vp, _vp, _vp, _vp]
    _G.gru_forward.argtypes = [_vp, _vp, _vp, _vp, _l, _l] + [_vp] * 8
    _G.gru_backward.argtypes = [_vp] * 8 + [_l, _l] + [_vp] * 4
    for _f in (_G.gru_step, _G.gru_forward, _G.gru_backward): _f.restype = None


def _c(x):
    return np.ascontiguousarray(x, dtype=np.float64)


F32 = os.environ.get("SIWON_F32") == "1"
_F = np.float32 if F32 else np.float64


def _f(x):
    return np.asarray(x, dtype=_F)


import os as _os2
SUBST = _os2.environ.get("SIWON_SUBST") == "1"
_SUB_ON = {9: 3, 10: 4, 12: 3, 13: 4, 14: 16, 5: 11}


def _motor_pick(pr, rng, motor):
    t = int(rng.choice(V, p=pr))
    if motor is None:
        return t
    motor.note(t)
    if motor.ok[t]:
        return t
    if SUBST:
        if t in _SUB_ON and motor.ok[_SUB_ON[t]]:
            return _SUB_ON[t]
        if T_JONG <= t < T_JONG + 27:
            q = pr * motor.ok; q[T_JONG:T_JONG + 27] = 0.0; z = q.sum()
            if z > 0:
                return int(rng.choice(V, p=q / z))
    q = pr * motor.ok
    z = q.sum()
    if z <= 0:
        return EOU
    return int(rng.choice(V, p=q / z))

class Brain:
    def __init__(self, H, De, Ds, Kc, seed):
        r = np.random.default_rng(seed)
        D = De + Ds
        self.H, self.De, self.Ds, self.D, self.Kc = H, De, Ds, D, Kc
        self.p = {"E": r.normal(0, 0.1, (V, De)),
                  "Wx": r.normal(0, 1 / np.sqrt(D), (3 * H, D)),
                  "Wh": r.normal(0, 1 / np.sqrt(H), (3 * H, H)),
                  "b": np.zeros(3 * H),
                  "Wo": r.normal(0, 0.05, (V, H)), "Ws": np.zeros((V, Ds)), "bo": np.zeros(V),
                  "M": r.normal(0, 0.05, (Kc, H)), "Ms": np.zeros((Kc, Ds)), "m0": np.zeros(Kc),
                  "wv": np.zeros(H), "wvs": np.zeros(Ds), "bv": np.zeros(1)}
        if MODAL:
            self.p.update({"Wvis": r.normal(0, 0.05, (_PV, H)), "bvis": np.zeros(_PV),
                           "Wt": r.normal(0, 0.05, (N_SENS + 1, H)), "bt": np.zeros(N_SENS + 1)})
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    _ws_off = False

    def to32(self):
        for d in (self.p, self.m, self.v):
            for k in list(d):
                d[k] = d[k].astype(np.float32)
        if hasattr(self, "mk"):
            self.mk = {k: v.astype(np.float32) for k, v in self.mk.items()}

    def step(self, h, prev_tok, s, mask):
        p, H = self.p, self.H
        if F32:
            h, s, mask = _f(h), _f(s), _f(mask)
        if CGRU:
            s, h, mask = _c(s), _c(h), _c(mask)
            ho = np.empty(H); lg = np.empty(p["bo"].shape[0]); a = np.empty(3 * H); u = np.empty(3 * H)
            _G.gru_step(p["Wx"].ctypes.data, p["Wx"].shape[1], self.De, p["E"].ctypes.data, int(prev_tok), s.ctypes.data, p["b"].ctypes.data,
                        p["Wh"].ctypes.data, H, h.ctypes.data, mask.ctypes.data, p["Wo"].ctypes.data, lg.shape[0], p["Ws"].ctypes.data,
                        p["Ws"].shape[1], p["bo"].ctypes.data, int(bool(self._ws_off)), int("Wt" in p), T_SENS, T_SENS + N_SENS,
                        ho.ctypes.data, lg.ctypes.data, a.ctypes.data, u.ctypes.data)
            return ho, lg
        a = p["Wx"][:, :self.De] @ p["E"][prev_tok] + p["Wx"][:, self.De:] @ s + p["b"]
        u = p["Wh"] @ h
        z = _sig(a[:H] + u[:H]); r = _sig(a[H:2 * H] + u[H:2 * H])
        n = np.tanh(a[2 * H:] + r * u[2 * H:])
        hp = (1 - z) * n + z * h
        h = hp * self._gate(hp, mask)
        lg = (p["Wo"] @ h + p["bo"]) if self._ws_off else (p["Wo"] @ h + p["Ws"] @ s + p["bo"])
        if "Wt" in p:
            lg[T_SENS:T_SENS + N_SENS] = -1e9
        return h, lg

    def _gate(self, hp, mask):
        return mask

    def value(self, h, s):
        p = self.p
        return float(p["wv"] @ h + p["wvs"] @ s + p["bv"][0])

    def scores(self, h, C, s):
        sc = C @ (self.p["M"] @ h + self.p["Ms"] @ s + self.p["m0"])
        sc = sc - sc.max(); pi = np.exp(sc)
        return pi / pi.sum()

    def forward(self, h0, prev, S, mask, raw=False):
        p, H, T = self.p, self.H, len(prev)
        if F32:
            h0, S, mask = _f(h0), _f(S), _f(mask)
        X = np.concatenate([p["E"][prev], S], axis=1)
        A = X @ p["Wx"].T + p["b"]
        Z = np.empty((T, H), _F); R = np.empty((T, H), _F); N = np.empty((T, H), _F)
        Un = np.empty((T, H), _F); Hp = np.empty((T, H), _F); Hs = np.empty((T, H), _F); self._Mt = np.empty((T, H), _F)
        h = h0
        if CGRU:
            A = _c(A); h0c, mk = _c(h0), _c(mask); u = np.empty(3 * H)
            _G.gru_forward(A.ctypes.data, p["Wh"].ctypes.data, h0c.ctypes.data, mk.ctypes.data, T, H, Z.ctypes.data, R.ctypes.data,
                           N.ctypes.data, Un.ctypes.data, Hp.ctypes.data, Hs.ctypes.data, self._Mt.ctypes.data, u.ctypes.data)
        for t in (range(0) if CGRU else range(T)):
            u = p["Wh"] @ h
            z = _sig(A[t, :H] + u[:H]); r = _sig(A[t, H:2 * H] + u[H:2 * H])
            n = np.tanh(A[t, 2 * H:] + r * u[2 * H:])
            Hp[t] = h
            hp = (1 - z) * n + z * h
            self._Mt[t] = self._gate(hp, mask)
            h = hp * self._Mt[t]
            Z[t], R[t], N[t], Un[t], Hs[t] = z, r, n, u[2 * H:], h
        L = (Hs @ p["Wo"].T + p["bo"]) if self._ws_off else (Hs @ p["Wo"].T + S @ p["Ws"].T + p["bo"])
        if raw:
            return X, Z, R, N, Un, Hp, Hs, L
        L -= L.max(axis=1, keepdims=True)
        P = np.exp(L); P /= P.sum(axis=1, keepdims=True)
        return X, Z, R, N, Un, Hp, Hs, P

    def touch_logits(self, h):
        return self.p["Wt"] @ h + self.p["bt"]

    @staticmethod
    def touch_steps(prev, nxt):
        sp = (prev >= T_SENS) & (prev < T_SENS + N_SENS)
        return ((nxt >= T_SENS) & (nxt < T_SENS + N_SENS)) | ((nxt == EOU) & sp)

    def grads(self, h0, prev, nxt, S, w, mask, acts=(), lam_pi=0.3, lam_v=0.3, ent=0.03, vis=None):
        p, H, T = self.p, self.H, len(prev)
        if F32:
            h0, S, mask, w = _f(h0), _f(S), _f(mask), _f(w)
            if vis is not None: vis = _f(vis)
        fast = self._ws_off and "Wt" in p
        X, Z, R, N, Un, Hp, Hs, P = self.forward(h0, prev, S, mask, raw=fast)
        ar = np.arange(T)
        if fast:
            Lraw = P
            g = {"M": np.zeros_like(p["M"]), "Ms": np.zeros_like(p["Ms"]), "m0": np.zeros_like(p["m0"]),
                 "wv": np.zeros(H), "wvs": np.zeros(self.Ds), "bv": np.zeros(1)}
        else:
            nll = -np.log(P[ar, nxt] + 1e-12)
            dL = P.copy(); dL[ar, nxt] -= 1.0
            dL *= (w / T)[:, None]
            g = {"Wo": dL.T @ Hs, "Ws": (self._zws if self._ws_off else dL.T @ S), "bo": dL.sum(0), "M": np.zeros_like(p["M"]),
                 "Ms": np.zeros_like(p["Ms"]), "m0": np.zeros_like(p["m0"]), "wv": np.zeros(H), "wvs": np.zeros(self.Ds), "bv": np.zeros(1)}
        if "Wt" in p:
            tm = self.touch_steps(np.asarray(prev), np.asarray(nxt))
            Lm = Lraw if fast else ((Hs @ p["Wo"].T + p["bo"]) if self._ws_off else (Hs @ p["Wo"].T + S @ p["Ws"].T + p["bo"])); Lm[:, T_SENS:T_SENS + N_SENS] = -1e9
            Lm -= Lm.max(axis=1, keepdims=True); P = np.exp(Lm); P /= P.sum(axis=1, keepdims=True)
            nll = -np.log(P[ar, nxt] + 1e-12)
            dL = P.copy(); dL[ar, nxt] -= 1.0; dL[tm] = 0.0; dL *= (w / T)[:, None]
            g["Wo"], g["Ws"], g["bo"] = dL.T @ Hs, (self._zws if self._ws_off else dL.T @ S), dL.sum(0)
            Lt = Hs @ p["Wt"].T + p["bt"]; Lt -= Lt.max(axis=1, keepdims=True); Pt = np.exp(Lt); Pt /= Pt.sum(axis=1, keepdims=True)
            cls = np.where(nxt == EOU, N_SENS, np.clip(nxt - T_SENS, 0, N_SENS - 1))
            nll = np.where(tm, -np.log(Pt[ar, cls] + 1e-12), nll)
            dLt = Pt.copy(); dLt[ar, cls] -= 1.0; dLt[~tm] = 0.0; dLt *= (w / T)[:, None]
            g["Wt"], g["bt"] = dLt.T @ Hs, dLt.sum(0)
        dHo = dL @ p["Wo"]
        if "Wt" in p:
            dHo += dLt @ p["Wt"]
        if "Wvis" in p:
            if vis is not None:
                dpred = (2.0 * LAM_VIS / T) * (Hs @ p["Wvis"].T + p["bvis"] - vis)
                g["Wvis"], g["bvis"] = dpred.T @ Hs, dpred.sum(0); dHo += dpred @ p["Wvis"]
            else:
                g["Wvis"], g["bvis"] = np.zeros_like(p["Wvis"]), np.zeros_like(p["bvis"])
        na = max(1, len(acts))
        for a in acts:
            t = a["t"]; h = Hs[t]
            pi = self.scores(h, a["C"], S[t])
            ds = a["A"] * pi; ds[a["j"]] -= a["A"]
            lp = np.log(pi + 1e-12)
            ds = (ds + ent * pi * (lp - (pi * lp).sum())) * (lam_pi / na)
            dq = a["C"].T @ ds
            g["M"] += np.outer(dq, h); g["Ms"] += np.outer(dq, S[t]); g["m0"] += dq; dHo[t] += p["M"].T @ dq
            dv = (lam_v / na) * (p["wv"] @ h + p["wvs"] @ S[t] + p["bv"][0] - a["G"])
            g["wv"] += dv * h; g["wvs"] += dv * S[t]; g["bv"][0] += dv; dHo[t] += 0.1 * dv * p["wv"]
        dA = np.empty((T, 3 * H), _F); dU = np.empty((T, 3 * H), _F)
        dh_next = np.zeros(H, _F); WhT = p["Wh"].T
        if CGRU:
            dHo = _c(dHo); dhb = np.empty(H); dhn = np.empty(H)
            _G.gru_backward(dHo.ctypes.data, self._Mt.ctypes.data, Z.ctypes.data, R.ctypes.data, N.ctypes.data, Un.ctypes.data,
                            Hp.ctypes.data, p["Wh"].ctypes.data, T, H, dA.ctypes.data, dU.ctypes.data, dhb.ctypes.data, dhn.ctypes.data)
        for t in (range(0) if CGRU else range(T - 1, -1, -1)):
            dh = (dHo[t] + dh_next) * self._Mt[t]
            z, r, n = Z[t], R[t], N[t]
            dnp = dh * (1 - z) * (1 - n * n)
            dzp = dh * (Hp[t] - n) * z * (1 - z)
            drp = dnp * Un[t] * r * (1 - r)
            dA[t, :H], dA[t, H:2 * H], dA[t, 2 * H:] = dzp, drp, dnp
            dU[t, :H], dU[t, H:2 * H], dU[t, 2 * H:] = dzp, drp, dnp * r
            dh_next = dh * z + WhT @ dU[t]
        g["Wx"] = dA.T @ X; g["b"] = dA.sum(0); g["Wh"] = dU.T @ Hp
        g["E"] = np.zeros_like(p["E"]); np.add.at(g["E"], prev, dA @ p["Wx"][:, :self.De])
        return g, nll, P

    def train(self, h0, prev, nxt, S, w, mask, lr, acts=(), clip=5.0, vis=None):
        g, nll, P = self.grads(h0, prev, nxt, S, w, mask, acts, vis=vis)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        sc = min(1.0, clip / (norm + 1e-9))
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k in self.p:
            gk = g[k] * sc
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t); vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        return nll, P

    def sample(self, h, prev_tok, s, mask, allowed, temp, max_len, rng, max_words=None, mix=None, motor=None):
        if max_words is not None:
            return self._sample_words(h, prev_tok, s, mask, allowed, temp, max_len, rng, max_words, mix, motor)
        out, i, c = [], 0, 0
        while c < max_len:
            h, lg = self.step(h, prev_tok, s, mask)
            lg = lg / temp
            lg[~allowed] = -1e9
            if SYL:
                lg[_COST > max_len - c] = -1e9
            if i == 0:
                lg[EOU] = -1e9
            lg -= lg.max(); pr = np.exp(lg); pr /= pr.sum()
            if mix is not None:
                pr = mix(pr, out, h); pr[lg <= -1e8] = 0.0; pr /= pr.sum()
            prev_tok = _motor_pick(pr, rng, motor)
            out.append(prev_tok); i += 1; c += COST[prev_tok]
            if prev_tok == EOU:
                return out, h
        h, _ = self.step(h, prev_tok, s, mask)
        return out + [EOU], h

    def _sample_words(self, h, prev_tok, s, mask, allowed, temp, max_len, rng, max_words, mix=None, motor=None):
        h0, p0 = h, prev_tok
        out, words, last_cut = [], 0, 0
        i, c = -1, 0
        while c < max_len:
            i += 1
            h, lg = self.step(h, prev_tok, s, mask)
            lg = lg / temp
            lg[~allowed] = -1e9
            if SYL:
                lg[_COST > max_len - c] = -1e9
            if i == 0:
                lg[EOU] = -1e9
            lg -= lg.max(); pr = np.exp(lg); pr /= pr.sum()
            if mix is not None:
                pr = mix(pr, out, h); pr[lg <= -1e8] = 0.0; pr /= pr.sum()
            prev_tok = _motor_pick(pr, rng, motor); c += COST[prev_tok]
            if prev_tok == EOU:
                out.append(EOU); return out, h
            if T_SP <= prev_tok < EOU and out and not (T_SP <= out[-1] < EOU):
                words += 1
                if words >= max_words:
                    out.append(EOU); return out, h
                out.append(prev_tok); last_cut = len(out); continue
            out.append(prev_tok)
        keep = out if last_cut == 0 else out[:last_cut]
        h, prev_tok = h0, p0
        for t in keep:
            h, _ = self.step(h, prev_tok, s, mask); prev_tok = t
        h, _ = self.step(h, prev_tok, s, mask)
        return keep + [EOU], h

    def to_dict(self):
        return {"H": self.H, "De": self.De, "Ds": self.Ds, "Kc": self.Kc, "t": self.t,
                "p": {k: v.copy() for k, v in self.p.items()}, "m": {k: v.copy() for k, v in self.m.items()},
                "v": {k: v.copy() for k, v in self.v.items()}}

    @classmethod
    def from_dict(cls, d):
        b = cls(d["H"], d["De"], d["Ds"], d["Kc"], 0)
        b.t = d["t"]
        for name in ("p", "m", "v"):
            setattr(b, name, {k: v.astype(np.float64) for k, v in d[name].items()})
        return b
