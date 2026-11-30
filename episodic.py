import numpy as np

SPAN_AGE = [0.0, 2.0, 3.0, 6.0, 18.0, 36.0]
SPAN_DAYS = [0.5, 1.5, 5.0, 14.0, 91.0, 180.0]
K, CAP, W_EP = 8, 20000, 1.0


def span_days(age_m):
    return float(np.interp(age_m, SPAN_AGE, SPAN_DAYS, right=SPAN_DAYS[-1]))


class Episodic:
    def __init__(self):
        self.m = {}
        self.cache = {}
        self.g_ema, self.g_mad, self.n = 0.0, 0.05, 0

    def add(self, key, s, G, now, age_m):
        e = self.m.setdefault(key, [[], [], [], []])
        row = (np.asarray(s, float), float(G), float(now), span_days(age_m))
        for i in range(4):
            e[i].append(row[i])
        c = self.cache.get(key)
        if c is not None:
            n = c[6]
            if n == len(c[1]):
                c = tuple(np.concatenate([x, np.zeros((max(64, n // 4),) + x.shape[1:], x.dtype)]) for x in c[:6]) + (n,)
            c[0][n] = row[0]; c[1][n] = row[1]; c[2][n] = row[2]; c[3][n] = row[3]; c[4][n] = float(row[0] @ row[0])
            c[5][n] = row[0]
            self.cache[key] = c[:6] + (n + 1,)
        self.g_mad = 0.995 * self.g_mad + 0.005 * abs(G - self.g_ema); self.g_ema = 0.995 * self.g_ema + 0.005 * G
        self.n += 1
        if self.n > max(CAP, getattr(self, "next_prune", 0)):
            self._prune(now)
            self.next_prune = self.n + 2000

    def _prune(self, now):
        for key, e in self.m.items():
            T, S = np.array(e[2]), np.array(e[3])
            keep = np.exp(-(now - T) / S) > 0.02
            for i in range(4):
                e[i] = [x for x, k in zip(e[i], keep) if k]
        self.cache = {}
        self.n = sum(len(e[1]) for e in self.m.values())

    def values(self, s, keys, now):
        out = np.full(len(keys), np.nan)
        for i, key in enumerate(keys):
            e = self.m.get(key)
            if not e or len(e[1]) < K:
                continue
            if key not in self.cache:
                S0 = np.array(e[0])
                self.cache[key] = (S0, np.array(e[1]), np.array(e[2]), np.array(e[3]), np.einsum("ij,ij->i", S0, S0),
                                   S0.astype(np.float32), len(e[1]))
            S, G, T0, SP, SS, S32, n = self.cache[key]
            S, G, T0, SP, SS, S32 = S[:n], G[:n], T0[:n], SP[:n], SS[:n], S32[:n]
            w = np.exp(-(now - T0) / SP)
            ok = w > 0.05
            if ok.sum() < K:
                continue
            if ok.sum() > 64:
                a32 = SS.astype(np.float32) - 2.0 * (S32 @ s.astype(np.float32))
                a32[~ok] = np.inf
                cand = np.argpartition(a32, 63)[:64]
            else:
                cand = np.flatnonzero(ok)
            d2 = SS[cand] - 2.0 * (S[cand] @ s) + float(s @ s)
            idx = cand[np.argpartition(d2, K - 1)[:K]]
            ww = w[idx]
            out[i] = float((ww * G[idx]).sum() / ww.sum())
        return out

    def bias(self, s, keys, now):
        q = self.values(s, keys, now)
        ok = ~np.isnan(q)
        b = np.zeros(len(keys))
        if ok.sum() >= 2:
            b[ok] = W_EP * (q[ok] - q[ok].mean()) / (self.g_mad + 1e-6)
        return b


class WordEpisodic:
    def __init__(self):
        self.S = np.zeros((0, 0), np.float32); self.SS = np.zeros(0, np.float32); self.T = np.zeros(0); self.SP = np.zeros(0)
        self.seq = []; self.n = 0; self.ref = None

    def add(self, s, toks, now, age_m):
        s = np.asarray(s, np.float32)
        if self.n == 0:
            self.S = np.zeros((1024, s.size), np.float32); self.SS = np.zeros(1024, np.float32); self.T = np.zeros(1024); self.SP = np.zeros(1024)
        else:
            n = self.n; d2 = self.SS[:n] - 2.0 * (self.S[:n] @ s) + float(s @ s)
            w = np.exp(-(now - self.T[:n]) / self.SP[:n]); d2[w <= 0.05] = np.inf
            nn = float(max(d2.min(), 1e-9)) if np.isfinite(d2.min()) else None
            if nn is not None:
                self.ref = nn if self.ref is None else float(np.exp(0.99 * np.log(self.ref) + 0.01 * np.log(nn)))
            if n == len(self.SS):
                g = max(1024, n // 4)
                self.S = np.concatenate([self.S, np.zeros((g, s.size), np.float32)]); self.SS = np.concatenate([self.SS, np.zeros(g, np.float32)])
                self.T = np.concatenate([self.T, np.zeros(g)]); self.SP = np.concatenate([self.SP, np.zeros(g)])
        n = self.n
        self.S[n] = s; self.SS[n] = float(s @ s); self.T[n] = now; self.SP[n] = span_days(age_m); self.seq.append(tuple(int(t) for t in toks)); self.n += 1
        if self.n % 5000 == 0:
            keep = np.exp(-(now - self.T[:self.n]) / self.SP[:self.n]) > 0.02
            idx = np.flatnonzero(keep); m = len(idx)
            self.S[:m] = self.S[idx]; self.SS[:m] = self.SS[idx]; self.T[:m] = self.T[idx]; self.SP[:m] = self.SP[idx]
            self.seq = [self.seq[i] for i in idx]; self.n = m

    def recall(self, s, now):
        if self.n < K or self.ref is None:
            return []
        s = np.asarray(s, np.float32); n = self.n
        d2 = self.SS[:n] - 2.0 * (self.S[:n] @ s) + float(s @ s)
        w = np.exp(-(now - self.T[:n]) / self.SP[:n]); ok = w > 0.05
        if ok.sum() < K:
            return []
        d2 = np.where(ok, d2, np.inf); idx = np.argpartition(d2, K - 1)[:K]
        ww = w[idx] * np.exp(-np.maximum(d2[idx], 0.0) / self.ref)
        return [(self.seq[i], float(x)) for i, x in zip(idx, ww)]


def epi_mix(p_brain, rec, prefix):
    cnt, tot = {}, 0.0
    L0 = len(prefix)
    for seq, w in rec:
        if len(seq) > L0 and seq[:L0] == tuple(prefix):
            cnt[seq[L0]] = cnt.get(seq[L0], 0.0) + w; tot += w
    if tot <= 0:
        return p_brain
    lam = tot / (tot + 1.0)
    pe = np.zeros_like(p_brain)
    for t, c in cnt.items():
        pe[t] = c / tot
    return (1 - lam) * p_brain + lam * pe
