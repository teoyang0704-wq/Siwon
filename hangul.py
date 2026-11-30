CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ",
        "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
SPECIAL = " .?!,~"
T_JUNG, T_JONG, T_SP, EOU = 19, 40, 67, 73
N_SENS, T_SENS, ACT, V = 10, 74, 84, 85

import os as _os
SYL = _os.environ.get("SIWON_SYL") == "1"
SYL_INV, SYL_ID, MISS = [], {}, [0]
if SYL:
    SYL_INV = list(open(_os.path.join(_os.path.dirname(__file__), "syl_inventory.txt"), encoding="utf-8").read().strip())
    SYL_ID = {c: i for i, c in enumerate(SYL_INV)}
    T_JUNG = T_JONG = 0
    T_SP = len(SYL_INV); EOU = T_SP + len(SPECIAL); T_SENS = EOU + 1; ACT = T_SENS + N_SENS; V = ACT + 1


def _jamo_len(ch):
    c = ord(ch) - 0xAC00
    return 3 if c % 28 else 2


COST = [1] * V
if SYL:
    for _i, _c in enumerate(SYL_INV):
        COST[_i] = _jamo_len(_c)


def encode(text):
    if SYL:
        out = []
        for ch in text:
            if ch in SYL_ID:
                out.append(SYL_ID[ch])
            elif ch in SPECIAL:
                out.append(T_SP + SPECIAL.index(ch))
            elif 0xAC00 <= ord(ch) <= 0xD7A3:
                MISS[0] += 1
        return out
    return _encode_jamo(text)


def _encode_jamo(text):
    out = []
    for ch in text:
        c = ord(ch)
        if 0xAC00 <= c <= 0xD7A3:
            c -= 0xAC00
            cho, r = divmod(c, 588)
            jung, jong = divmod(r, 28)
            out += [cho, T_JUNG + jung]
            if jong:
                out.append(T_JONG + jong - 1)
        elif ch in SPECIAL:
            out.append(T_SP + SPECIAL.index(ch))
    return out


def decode(toks):
    if SYL:
        s = []
        for t in toks:
            t = int(t)
            if t < T_SP:
                s.append(SYL_INV[t])
            elif t < EOU:
                s.append(SPECIAL[t - T_SP])
        return "".join(s)
    return _decode_jamo(toks)


def cv_syls(toks):
    if SYL:
        out = []
        for t in toks:
            if int(t) < T_SP:
                c = ord(SYL_INV[int(t)]) - 0xAC00
                cho, jung = c // 588, (c % 588) // 28
                if cho != 11:
                    out.append((cho, jung))
        return out
    return [(a, b) for a, b in zip(toks[:-1], toks[1:]) if a < T_JUNG and a != 11 and T_JUNG <= b < T_JONG]


def head_cost(toks, n):
    c, k = 0, 0
    for t in toks:
        c += COST[int(t)]
        if c > n:
            break
        k += 1
    return toks[:k]


def _decode_jamo(toks):
    s, i, n = [], 0, len(toks)
    while i < n:
        t = int(toks[i])
        if t < T_JUNG or t < T_JONG:
            if t < T_JUNG:
                if not (i + 1 < n and T_JUNG <= toks[i + 1] < T_JONG):
                    if t != 11:
                        s.append(CHO[t])
                    i += 1; continue
                cho, jung = t, int(toks[i + 1]) - T_JUNG; i += 2
            else:
                cho, jung = 11, t - T_JUNG; i += 1
            jong = 0
            if i < n and T_JONG <= toks[i] < T_SP:
                jong = int(toks[i]) - T_JONG + 1; i += 1
            s.append(chr(0xAC00 + (cho * 21 + jung) * 28 + jong))
        elif t < T_SP:
            s.append(JONG[t - T_JONG + 1]); i += 1
        elif t < EOU:
            s.append(SPECIAL[t - T_SP]); i += 1
        else:
            i += 1
    return "".join(s)


def has_final(word):
    c = ord(word[-1]) if word else 0
    return 0xAC00 <= c <= 0xD7A3 and (c - 0xAC00) % 28 != 0


def josa(word, pair):
    a, b = pair.split("/")
    return word + (a if has_final(word) else b)


def plain(text):
    return "".join(ch for ch in text if ch not in SPECIAL)
