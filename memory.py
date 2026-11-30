import numpy as np


class Memory:
    def __init__(self, cap=1200):
        self.eps, self.cap, self.next_id = [], cap, 0

    def store(self, day, age_m, summary, prev, nxt, S, w, sal, landmark=False):
        self.eps.append({"id": self.next_id, "day": day, "age_m": age_m, "summary": summary,
                         "prev": np.asarray(prev[:160], np.int16), "nxt": np.asarray(nxt[:160], np.int16),
                         "S": np.asarray(S[:160], np.float32), "w": np.asarray(w[:160], np.float32),
                         "sal": float(sal), "str": 1.6 if landmark else 1.0, "recalls": 0,
                         "landmark": landmark, "last": day, "drift": 0})
        self.next_id += 1

    def decay(self, day):
        keep = []
        for e in self.eps:
            tau = (8 + 4.5 * e["age_m"]) * (1 + 0.3 * min(e["recalls"], 8))
            e["str"] *= float(np.exp(-(day - e["last"]) / tau)); e["last"] = day
            if e["str"] > 0.04:
                keep.append(e)
        keep.sort(key=lambda e: e["str"] * e["sal"], reverse=True)
        self.eps = keep[:self.cap]

    def pick(self, rng, k):
        if not self.eps:
            return []
        p = np.array([e["str"] * e["sal"] for e in self.eps]); p = p / p.sum()
        idx = rng.choice(len(self.eps), size=min(k, len(self.eps)), replace=False, p=p)
        return [self.eps[i] for i in idx]

    def reconsolidate(self, e, P, body_now, rng):
        e["recalls"] += 1; e["str"] = min(3.0, e["str"] * 1.25)
        nb = len(body_now)
        e["S"][:, :nb] = 0.97 * e["S"][:, :nb] + 0.03 * body_now
        flip = np.where(rng.random(len(e["nxt"])) < 0.004)[0]
        for t in flip:
            guess = int(P[t].argmax())
            if guess != e["nxt"][t]:
                e["nxt"][t] = guess; e["drift"] += 1
                if t + 1 < len(e["prev"]):
                    e["prev"][t + 1] = guess

    def nearest(self, toks, min_score=0.35):
        q = set(zip(toks[:-1], toks[1:]))
        if len(q) < 2 or not self.eps:
            return None
        best, bs = None, min_score
        for e in self.eps:
            hs = set(zip(e["nxt"][:-1].tolist(), e["nxt"][1:].tolist()))
            sc = len(q & hs) / len(q) * min(1.5, e["str"])
            if sc > bs:
                best, bs = e, sc
        return best

    def to_dict(self):
        return {"eps": self.eps, "cap": self.cap, "next_id": self.next_id}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["cap"]); m.eps, m.next_id = d["eps"], d["next_id"]
        return m
