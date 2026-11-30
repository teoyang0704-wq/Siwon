import numpy as np
from .hangul import CHO, JUNG, JONG, T_JUNG, T_JONG, T_SP, EOU, V, SYL, SYL_INV

TRAITS = ["호기심", "사교성", "예민함", "끈기", "순함", "활동성"]
_V_AGE = dict(zip(JUNG, [0, 3, 8, 16, 1, 4, 9, 16, 2, 11, 16, 13, 10, 1, 12, 16, 13, 10, 0, 18, 2]))
_C_AGE = dict(zip(CHO, [3, 9, 7, 7, 8, 17, 6, 6, 7, 19, 21, 0, 13, 13, 15, 12, 12, 11, 2]))
_F_AGE = {"ㅇ": 5, "ㅁ": 7, "ㄴ": 9, "ㄱ": 12, "ㅂ": 13, "ㄹ": 16, "ㄷ": 17}
_S_AGE = {" ": 8, ".": 0, "?": 10, "!": 0, ",": 8, "~": 0}
_LEN = [(0, 2), (2, 3), (4, 4), (7, 5), (10, 7), (13, 10), (16, 14), (20, 20), (24, 28), (30, 36), (36, 44)]
MOTOR = {"쥐기": 4.0, "앉기": 5.9, "기기": 8.3, "서기": 10.8, "가리키기": 10.5, "걷기": 12.0, "뛰기": 19.0}


def unlock_ages():
    if SYL:
        a = np.full(V, 999.0)
        for i, ch in enumerate(SYL_INV):
            c = ord(ch) - 0xAC00
            cho, jung, jong = c // 588, (c % 588) // 28, c % 28
            a[i] = max(_C_AGE[CHO[cho]], _V_AGE[JUNG[jung]], _F_AGE.get(JONG[jong], 20) if jong else 0)
        for i, c in enumerate(" .?!,~"):
            a[T_SP + i] = _S_AGE[c]
        a[EOU] = 0
        return a
    a = np.full(V, 999.0)
    for i, c in enumerate(CHO):
        a[i] = _C_AGE[c]
    for i, c in enumerate(JUNG):
        a[T_JUNG + i] = _V_AGE[c]
    for i in range(1, 28):
        a[T_JONG + i - 1] = _F_AGE.get(JONG[i], 20)
    for i, c in enumerate(" .?!,~"):
        a[T_SP + i] = _S_AGE[c]
    a[EOU] = 0
    return a


def make_genome(seed, mom, dad, brain_size=176, sex=None):
    r = np.random.default_rng(seed)
    g = {"seed": int(seed), "기질": {}}
    for t in TRAITS:
        mid = 0.5 * (mom[t] + dad[t])
        g["기질"][t] = float(np.clip(0.5 + 0.5 * (mid - 0.5) + r.normal(0, 0.10), 0.1, 0.9))

    def near1(sd):
        return float(np.clip(r.normal(1.0, sd), 1 - 2.5 * sd, 1 + 2.5 * sd))

    g["성별"] = sex or ("딸" if r.random() < 0.5 else "아들")
    g["몸"] = {"출생체중kg": round(float(np.clip(r.normal(3.3, 0.35), 2.6, 4.2)), 2),
              "대사": near1(0.08), "잠": near1(0.07), "발성발달": near1(0.08), "운동발달": near1(0.17)}
    g["뇌"] = {"크기": int(brain_size), "학습속도": near1(0.1)}
    g["외모"] = {"닮은사람": "엄마" if r.random() < 0.5 else "아빠", "쌍꺼풀": bool(r.random() < 0.4),
               "보조개": bool(r.random() < 0.25), "머리숱": "많음" if r.random() < 0.5 else "적음"}
    g["표정"] = {"발달": near1(0.12)}
    g["전두엽"] = near1(0.10)
    return g


def can_say(genome, age_m):
    eff = age_m * genome["몸"]["발성발달"]
    allowed = unlock_ages() <= eff
    n = 2
    for m, L in _LEN:
        if eff >= m:
            n = L
    return allowed, n


def words_cap(genome, age_m):
    eff = age_m * genome["몸"]["발성발달"]
    if eff < 17.0:
        return 1
    if eff < 24.0:
        return 2
    return None


def can_do(genome, age_m, skill):
    return age_m * genome["몸"]["운동발달"] >= MOTOR[skill]


def active_mask(genome, age_m):
    H = genome["뇌"]["크기"]
    m = np.zeros(H); m[:max(8, int(round(H * (0.35 + 0.65 * min(1.0, age_m / 24.0)))))] = 1.0
    return m


def body_size(genome, age_m):
    k = genome["몸"]["출생체중kg"] / 3.3
    w = (3.3 + 6.4 * (1 - np.exp(-age_m / 6.5)) + 0.19 * max(0.0, age_m - 12)) * (0.5 + 0.5 * k)
    h = 50 + 25.5 * (1 - np.exp(-age_m / 7.5)) + 0.85 * max(0.0, age_m - 12)
    return round(float(h), 1), round(float(w), 1)


def smile_cap(genome, age_m):
    eff = age_m * genome.get("표정", {}).get("발달", 1.0)
    return float(np.clip((eff - 1.1) / 1.3, 0.0, 1.0))


def laugh_cap(genome, age_m):
    eff = age_m * genome.get("표정", {}).get("발달", 1.0)
    return float(np.clip((eff - 3.0) / 1.5, 0.0, 1.0))


def anger_cap(genome, age_m):
    eff = age_m * genome.get("표정", {}).get("발달", 1.0)
    return float(np.clip((eff - 2.0) / 2.0, 0.0, 1.0))


def wm_sec(genome, age_m):
    eff = age_m * genome.get("전두엽", 1.0)
    return max(0.0, 2.0 * (eff - 6.5))
