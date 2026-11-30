import numpy as np

DEFAULT_FAMILY = {
    "성": "백", "이름": "시원",
    "사는곳": "인천의 20평대 아파트 (전세). 형제 없음.",
    "mom": {"이름": "윤서영", "나이": 33,
            "직업": "초등학교 방과후 미술 강사. 출산 뒤 쉬다가 아이가 13개월일 때 다시 일함",
            "기질": {"호기심": .65, "사교성": .70, "예민함": .60, "끈기": .50, "순함": .50, "활동성": .45},
            "양육": {"말수": .80, "다정함": .80, "눈치": .75, "걱정": .70, "참을성": .55, "장난기": .50},
            "잘아는것": ["그림", "식물", "요리"], "버릇": "혼잣말을 하고 자주 흥얼거림",
            "약점": "잠이 모자라면 예민해지고 잔소리가 늚"},
    "dad": {"이름": "백민재", "나이": 35,
            "직업": "자동차 부품 회사 품질관리. 평일 7시 반에 나가 7시에 돌아오고 가끔 야근",
            "기질": {"호기심": .50, "사교성": .40, "예민함": .35, "끈기": .70, "순함": .65, "활동성": .60},
            "양육": {"말수": .50, "다정함": .65, "눈치": .50, "걱정": .30, "참을성": .70, "장난기": .80},
            "잘아는것": ["자동차", "야구", "낚시"], "버릇": "말이 짧고 몸으로 놀아 줌",
            "약점": "피곤하면 말없이 휴대폰만 봄"},
    "grandma": {"이름": "김순자", "나이": 62, "직업": "시장에서 반찬가게를 함. 충청도 말씨",
                "양육": {"말수": .85, "다정함": .90, "눈치": .70, "걱정": .50, "참을성": .80, "장난기": .50}},
    "teacher": {"이름": "어린이집 선생님",
                "양육": {"말수": .60, "다정함": .70, "눈치": .50, "걱정": .40, "참을성": .70, "장난기": .50}},
}
CARERS = ["mom", "dad", "grandma", "teacher"]
BASEV = {"mom": (.5, 0, 0, 0), "dad": (-1.0, -.2, .1, -.1), "grandma": (.1, .1, .2, -.2), "teacher": (.4, 0, 0, 0),
         "kid": (1.8, .5, .6, .3), "doctor": (-.3, -.3, 0, 0), "other": (0, 0, .2, 0), "stranger": (0, 0, 0, 0),
         "self": (2.0, .5, 0, 0), "tv": (-.2, .3, .3, .5)}
TONE = {"cds": (.8, 1.0, 0, -.2), "play": (1.2, 1.5, .4, .3), "soothe": (.2, -.3, -.8, -.8),
        "praise": (1.4, 1.6, .6, .2), "firm": (-.6, -.5, .9, .3), "alarm": (1.5, .8, 1.8, 1.4),
        "flat": (-.2, -.9, -.4, -.2), "irritated": (.2, -.3, 1.0, .6), "adult": (-.3, -.4, 0, .3),
        "question": (.9, 1.2, 0, 0), "calm": (0, 0, -.2, -.2), "cry": (1.5, 1.0, 1.6, .5)}
TONE_KO = {"다정하게": "cds", "신나게": "play", "달래듯": "soothe", "칭찬하듯": "praise", "단호하게": "firm",
           "놀라서": "alarm", "무뚝뚝하게": "flat", "짜증내며": "irritated", "보통": "calm"}


class Parent:
    def __init__(self, key, sheet):
        self.key, self.c = key, sheet["양육"]
        self.fatigue, self.stress, self.joy = 0.1, 0.1, 0.0
        self.night_wakes, self.cries_heard = 0, 0

    def talk(self):
        return self.c["말수"] * (1 - 0.4 * self.fatigue)

    def attune(self):
        return self.c["눈치"] * (1 - 0.3 * self.fatigue)

    def responsive(self):
        return float(np.clip(0.35 + 0.5 * self.c["참을성"] - 0.4 * self.fatigue - 0.2 * self.stress, 0.1, 0.95))

    def p_irritated(self):
        return float(np.clip(1.3 * self.stress * (1 - self.c["참을성"]) + 0.3 * self.fatigue - 0.1, 0, 0.6))

    def p_play(self):
        return float(np.clip(0.35 + 0.5 * self.c["장난기"] - 0.5 * self.fatigue + 0.2 * self.joy, 0.1, 0.95))

    def end_day(self, rng, worked, baby_sick):
        self.fatigue = float(np.clip(0.5 * self.fatigue + 0.08 * self.night_wakes + (0.06 if worked else 0.0)
                                     + (0.06 if baby_sick else 0.0), 0, 1))
        shock = 0.25 if (worked and rng.random() < 0.15) else 0.0
        self.stress = float(np.clip(0.6 * self.stress + 0.005 * self.cries_heard + 0.15 * self.fatigue + shock, 0, 1))
        self.joy *= 0.7
        self.night_wakes, self.cries_heard = 0, 0

    def state(self):
        return {"fatigue": self.fatigue, "stress": self.stress, "joy": self.joy}


class Family:
    def __init__(self, sheet):
        self.sheet = sheet
        self.P = {k: Parent(k, sheet[k]) for k in CARERS}

    def prosody(self, who, tone, rng):
        b = np.array(BASEV.get(who, (0, 0, 0, 0))) + np.array(TONE.get(tone, TONE["calm"]))
        p = self.P.get(who)
        if p is not None:
            b = b + np.array([0, -0.6 * p.fatigue, -0.3 * p.fatigue + 0.4 * p.stress, 0.3 * p.stress])
        return b + rng.normal(0, 0.15, 4)

    def to_dict(self):
        return {k: (p.fatigue, p.stress, p.joy, p.night_wakes, p.cries_heard) for k, p in self.P.items()}

    def load_dict(self, d):
        for k, v in d.items():
            p = self.P[k]; p.fatigue, p.stress, p.joy, p.night_wakes, p.cries_heard = v
