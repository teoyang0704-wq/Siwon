import numpy as np


def words_of(toks, lo, hi):
    out, cur = [], []
    for t in toks:
        cur.append(int(t))
        if lo <= t <= hi:
            if len(cur) > 1:
                out.append(tuple(cur))
            cur = []
    if cur:
        out.append(tuple(cur))
    return out


class Copier:
    def __init__(self, H, lo, hi, lr):
        self.w = np.zeros(H); self.b = 0.0; self.lo, self.hi, self.lr = lo, hi, lr
        self.buf = []
        self.cur = []
        self.pre = []
        self.n = 0

    def gate(self, h):
        z = float(self.w @ h) + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def pcopy(self, prefix, extra=()):
        cnt = {}
        L = len(prefix)
        for w in list(self.buf) + list(self.cur) + list(extra):
            if len(w) > L and list(w[:L]) == prefix:
                cnt[w[L]] = cnt.get(w[L], 0) + 1
        if not cnt:
            return None
        tot = float(sum(cnt.values()))
        return {t: c / tot for t, c in cnt.items()}

    def learn(self, h, pg, t):
        pc = self.pcopy(self.pre)
        if pc is not None:
            g = self.gate(h); a = pc.get(t, 0.0); q = (1 - g) * pg[t] + g * a
            gz = g * (1 - g) * (a - pg[t]) / max(q, 1e-12)
            self.w += self.lr * gz * h; self.b += self.lr * gz; self.n += 1
        self.step(t)

    def step(self, t):
        t = int(t)
        if self.lo <= t <= self.hi:
            if self.pre:
                self.cur.append(tuple(self.pre + [t]))
            self.pre = []
        else:
            self.pre.append(t)

    def end_utt(self, heard):
        if heard:
            self.buf = list(self.cur) + ([tuple(self.pre)] if self.pre else [])
        self.cur, self.pre = [], []

    def mix(self, pr, out, h, extra=0.0, only=None):
        pre = []
        for t in out:
            pre = [] if self.lo <= t <= self.hi else pre + [int(t)]
        cur = words_of(out[:len(out) - len(pre)], self.lo, self.hi) if len(out) > len(pre) else []
        save = self.cur; self.cur = cur
        pc = self.pcopy(pre); self.cur = save
        if pc is None:
            return pr
        g = self.gate(h) if only is None else float(only)
        if only is None and extra > 0:
            g = 1.0 - (1.0 - g) * (1.0 - extra)
        q = (1 - g) * pr
        for t, c in pc.items():
            q[t] += g * c
        return q
