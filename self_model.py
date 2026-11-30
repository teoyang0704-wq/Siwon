import numpy as np

KINDS = ["rest", "vocal", "person", "object", "point", "smile", "silly", "show", "away", "touch_self", "pat", "hug", "give"]
ENT_ACTS = ["가만히", "움직임", "웃음", "말/입", "우스운 얼굴", "얼굴 만짐", "바라봄", "아파함"]
MIRROR = {"rest": "가만히", "vocal": "말/입", "person": "바라봄", "object": "움직임", "point": "움직임", "smile": "웃음",
          "silly": "우스운 얼굴", "show": "움직임", "away": "움직임", "touch_self": "얼굴 만짐",
          "pat": "움직임", "hug": "움직임", "give": "움직임"}
HAND = {"object", "point", "show", "touch_self", "pat", "hug", "give"}
KAPPA = 1.0


class ForwardModel:

    def __init__(self, P=None):
        self.nk, self.na = len(KINDS), len(ENT_ACTS)
        self.N = {}
        self.S, self.M = np.zeros((self.nk, self.na)), np.zeros(self.nk)
        self.C = {}

    def _emp(self, e, k):
        n = self.N[e][k]; t = n.sum()
        return n / t if t > 0 else None

    def prior(self, k):
        return self.S[k] / self.M[k] if self.M[k] > 0 else np.full(self.na, 1.0 / self.na)

    def prob(self, k, e):
        pr = self.prior(k); n = self.N.get(e)
        if n is None:
            return pr
        return (n[k] + KAPPA * pr) / (n[k].sum() + KAPPA)

    def observe(self, kind, ent, act, cname=None):
        k, a = KINDS.index(kind), ENT_ACTS.index(act)
        ps = [self.prob(j, ent)[a] for j in range(self.nk)]
        c = ps[k] - np.mean([ps[j] for j in range(self.nk) if j != k])
        nm = cname or ent
        self.C[nm] = 0.98 * self.C.get(nm, 0.0) + 0.02 * c
        if ent not in self.N:
            self.N[ent] = np.zeros((self.nk, self.na))
        old = self._emp(ent, k)
        if old is None:
            self.M[k] += 1
        else:
            self.S[k] -= old
        self.N[ent][k, a] += 1
        self.S[k] += self._emp(ent, k)

    def to_dict(self):
        return {"N": {e: v.copy() for e, v in self.N.items()}, "S": self.S.copy(), "M": self.M.copy(), "C": dict(self.C)}

    @classmethod
    def from_dict(cls, P, d):
        f = cls(P)
        if "N" in d:
            f.N, f.S, f.M = {e: v.copy() for e, v in d["N"].items()}, d["S"].copy(), d["M"].copy()
        f.C = dict(d["C"]); return f


KIDD_B1, KIDD_B2 = -0.216, 0.269


def w_disengage(age_m):
    return float(np.clip(age_m - 3.0, 0.0, 1.0))


def attn_bias(fm, items, age_m):
    b = np.zeros(len(items)); w = w_disengage(age_m)
    idx = [i for i, (k, e) in enumerate(items) if e is not None]
    if w <= 0 or len(idx) < 2:
        return b
    H = []
    for i in idx:
        k, e = items[i]; p = fm.prob(KINDS.index(k), e)
        H.append(float(-(p * np.log2(np.clip(p, 1e-12, 1))).sum()))
    H = np.array(H); sd = H.std()
    if sd < 1e-9:
        return b
    z = (H - H.mean()) / sd
    b[idx] = -w * (KIDD_B1 * z + KIDD_B2 * z * z)
    return b
