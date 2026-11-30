import numpy as np
from .hangul import CHO, JONG, T_JONG, T_JUNG, V

ON_PTS = [(12.0, 2.4), (18.0, 7.5), (24.0, 11.6)]
CO_PTS = [(12.0, 1.0), (18.0, 2.9), (24.0, 4.2)]
REP = {"ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄳ": "ㄱ", "ㄺ": "ㄱ", "ㄴ": "ㄴ", "ㄵ": "ㄴ", "ㄶ": "ㄴ",
       "ㄷ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
       "ㄹ": "ㄹ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ", "ㅁ": "ㅁ", "ㄻ": "ㅁ",
       "ㅂ": "ㅂ", "ㅍ": "ㅂ", "ㅄ": "ㅂ", "ㄿ": "ㅂ", "ㅇ": "ㅇ"}
CL = "ㄱㄴㄷㄹㅁㅂㅇ"
import os as _os
EMERGENT = _os.environ.get("SIWON_MOUTH_E") == "1"
TH_ON, TH_CO = 20000.0, 33000.0
TIEFIX = _os.environ.get("SIWON_AMPRIOR") == "1"
MANNERORD = _os.environ.get("SIWON_MANNERORD") == "1"
_TIERS = [[CHO.index(c) for c in "ㄱㄲㄴㄷㄸㅁㅂㅃㅋㅌㅍㅎ"], [CHO.index(c) for c in "ㅈㅉㅊ"], [CHO.index(c) for c in "ㅅㅆ"], [CHO.index("ㄹ")]]
NULL_ON = CHO.index("ㅇ")


def _interp(t, pts):
    return float(np.interp(t, [a for a, _ in pts], [r for _, r in pts]))


class Motor:
    def __init__(self, said=None):
        self.on = np.zeros(len(CHO)); self.co = np.zeros(len(CL))
        self.ok = np.ones(V, bool); self.age = None
        if said:
            for w, (_, n) in said.items():
                for ch in w:
                    self._count_syl(ch, n)

    def _count_syl(self, ch, n=1):
        o = ord(ch) - 0xAC00
        if not 0 <= o < 11172:
            return
        c = o // 588
        if c != NULL_ON:
            self.on[c] += n
        j = JONG[o % 28]
        if j:
            self.co[CL.index(REP[j])] += n

    def note(self, t):
        if 0 <= t < T_JUNG:
            if t != NULL_ON:
                self.on[t] += 1
        elif T_JONG <= t < T_JONG + 27:
            self.co[CL.index(REP[JONG[t - T_JONG + 1]])] += 1

    def update(self, age_m):
        self.age = age_m
        if EMERGENT:
            keep_on = {i for i in range(len(CHO)) if self.on[i] >= TH_ON} | {NULL_ON}
            keep_co = {CL[i] for i in range(len(CL)) if self.co[i] >= TH_CO}
        else:
            r_on = int(round(_interp(age_m, ON_PTS))); r_co = int(round(_interp(age_m, CO_PTS)))
            keep_on = set(np.argsort(-self.on, kind="stable")[:r_on].tolist()) | {NULL_ON}
            if TIEFIX: keep_on = {i for i in keep_on if self.on[i] > 0} | {NULL_ON}
            if MANNERORD:
                keep_on = {NULL_ON}; left = r_on
                for tier in _TIERS:
                    cand = sorted([i for i in tier if self.on[i] > 0], key=lambda i: -self.on[i])
                    take = cand[:left]; keep_on |= set(take); left -= len(take)
                    if left <= 0 or len(take) < len(cand): break
            keep_co = {CL[i] for i in np.argsort(-self.co, kind="stable")[:r_co]}
            if TIEFIX: keep_co = {c for c in keep_co if self.co[CL.index(c)] > 0}
        ok = np.ones(V, bool)
        for i in range(len(CHO)):
            ok[i] = i in keep_on
        for j in range(1, 28):
            ok[T_JONG + j - 1] = REP[JONG[j]] in keep_co
        self.ok = ok
        return keep_on, keep_co

    def repertoire(self):
        if EMERGENT:
            return ([CHO[i] for i in range(len(CHO)) if self.on[i] >= TH_ON and i != NULL_ON],
                    [CL[i] for i in range(len(CL)) if self.co[i] >= TH_CO])
        r_on = int(round(_interp(self.age or 0, ON_PTS))); r_co = int(round(_interp(self.age or 0, CO_PTS)))
        return ([CHO[i] for i in np.argsort(-self.on, kind="stable")[:r_on]],
                [CL[i] for i in np.argsort(-self.co, kind="stable")[:r_co]])
