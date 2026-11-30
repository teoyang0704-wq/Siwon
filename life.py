import os, re, pickle, gzip, json, datetime as dt
_pts = lambda e: (lambda P: ([a for a, _ in P], [v for _, v in P]))(sorted((float(x.split(":")[0]), float(x.split(":")[1])) for x in e[4:].split(","))) if e else None
_JA_PTS = _pts(os.environ.get("SIWON_JA_PTS")); _MISS_PTS = _pts(os.environ.get("SIWON_MISS_PTS"))
_NOUNKEEP = float(os.environ["SIWON_NOUNKEEP"]) if os.environ.get("SIWON_NOUNKEEP") else None
_NK_ALL = __import__("os").environ.get("SIWON_NOUNKEEP_SET") == "all"
_NK_PART = {"", "이", "가", "을", "를", "은", "는", "도", "랑", "이랑", "하고", "야", "아", "이야", "에", "에서", "으로", "로", "이네", "네",
            "이지", "지", "만", "이다", "다", "예요", "이에요", "이요", "요", "처럼", "부터", "까지", "한테", "에게", "의", "이고", "고", "이나", "나"}
_NK_JS = {"이": "가", "을": "를", "은": "는", "이랑": "랑", "으로": "로", "이야": "야", "아": "야", "이네": "네", "이지": "지", "이다": "다",
          "이에요": "예요", "이요": "요", "이고": "고", "이나": "나"}
_NK_NAMES = sorted({a for al in __import__("json").load(open("/tmp/cdi76_items.json")).values() for a in al}, key=len, reverse=True) if _NOUNKEEP is not None else []
from collections import Counter
import numpy as np
from .hangul import JONG, encode, decode, EOU, ACT, T_JUNG, T_JONG, T_SP, josa, plain, has_final, T_SENS, N_SENS, SYL, cv_syls, head_cost
from .brain import Brain
from .region import RegionalBrain, brain_from_dict, H_REGION, pfc_fraction
from .episodic import Episodic, WordEpisodic, epi_mix
from .imit import Copier
from .motor import Motor
from .hippo import Hippo, ETA as HIPPO_ETA
from .self_model import ForwardModel, MIRROR, HAND, KINDS as FM_KINDS, ENT_ACTS, attn_bias, KAPPA
ENT_ACTS_I = {a: i for i, a in enumerate(ENT_ACTS)}
from .given import make_genome, can_say, can_do, active_mask, body_size, MOTOR, TRAITS, smile_cap, laugh_cap, anger_cap, wm_sec, words_cap
from .memory import Memory
from .family import Family, DEFAULT_FAMILY, CARERS, BASEV, TONE, TONE_KO
from .speech import (Speech, SELF_TERM, PERSON_WORD, FOOD_WORDS, ELICIT, ADULT, TENSE, speech_stats, REQ, perspective)
from .world import World, P, VD, OBJ, SPOKEN, CAT, PLACE_KO, WHO_KO, DOL_ITEMS, FOOD, BODY, SEEABLE

NEEDS = ["hunger", "thirst", "fatigue", "discomfort", "pain", "lonely", "boredom"]
NEED_KO = dict(zip(NEEDS, ["배고픔", "목마름", "졸림", "찝찝함", "아픔", "외로움", "지루함"]))
NA = 12
NE = 12
DS = 7 + 3 + 5 + P + VD + 4 + 2 * NA + NE + 1
REC = DS - 1
NOVEL = os.environ.get("SIWON_NOVEL") == "1"
if NOVEL:
    DS += 1
NOV = REC + 1
MULTI = os.environ.get("SIWON_MULTI") == "1"
OA0 = REC + 1 + (1 if NOVEL else 0); OB0 = OA0 + P
if MULTI:
    DS += 2 * P
SNOV = os.environ.get("SIWON_SNOV") == "1"
SN0 = REC + 1 + (1 if NOVEL else 0) + (2 * P if MULTI else 0)
if SNOV:
    DS += 1
VPLAY = os.environ.get("SIWON_VPLAY") == "1"
RESP_P = 0.26 if os.environ.get("SIWON_RESP") == "1" else 1.0
NAMEFIRST = os.environ.get("SIWON_NAMEFIRST") == "1"
GAZE = os.environ.get("SIWON_GAZE") == "1"
JOINT = os.environ.get("SIWON_JOINT") == "1"
VISDELTA = os.environ.get("SIWON_VISDELTA") == "1"
VCH = int(os.environ.get("SIWON_RATE", "1"))
SEEABLE_BY_LEN = sorted(SEEABLE, key=len, reverse=True)
AWC_BEAT = 14053 / 16 / 12 if os.environ.get("SIWON_AWC") == "1" else 0.0
ADULTS = ("mom", "dad", "grandma", "teacher")
WEPI = os.environ.get("SIWON_WEPI") == "1"
NOSP = os.environ.get("SIWON_NOSP") == "1"
CURIO = os.environ.get("SIWON_CURIO") == "1"
LOOK2 = os.environ.get("SIWON_LOOK2") == "1"
CURIO2 = os.environ.get("SIWON_CURIO2") == "1"
LT_STAY = os.environ.get("SIWON_LT_STAY") == "1"
TRACE = os.environ.get("SIWON_TRACE") == "1"
LABELRESP = os.environ.get("SIWON_LABELRESP") == "1"
TALKOUT = int(os.environ.get("SIWON_TALKOUT", "1"))
CLS = os.environ.get("SIWON_CLS") == "1"
HN = os.environ.get("SIWON_HN") == "1"
HNONLY = os.environ.get("SIWON_HNONLY") == "1"
HN_ETA = float(os.environ.get("SIWON_HN_ETA", "0.001"))
HN_G0 = float(os.environ.get("SIWON_HN_G0", "0"))
HNMEAN = os.environ.get("SIWON_HNMEAN") == "1"
WCAPSEG = os.environ.get("SIWON_WCAPSEG") == "1"
LEX_GATE = os.environ.get("SIWON_LEXGATE") == "1"
PBIND = os.environ.get("SIWON_PBIND") == "1"
LEXSUB = os.environ.get("SIWON_LEXSUB") == "1"
BABBLE = os.environ.get("SIWON_BABBLE") == "1"
AUDMOTOR = os.environ.get("SIWON_AUDMOTOR") == "1"
DEAF = os.environ.get("SIWON_DEAF") == "1"
AM_K0, AM_ALPHA = 0.01, 7.4e-4
AM_DAILY = os.environ.get("SIWON_AM_DAILY") == "1"
AMPRIOR = os.environ.get("SIWON_AMPRIOR") == "1"
FINATT = os.environ.get("SIWON_FINATT") == "1"
AMP_NOINNATE = os.environ.get("SIWON_AMP_NOINNATE") == "1"
ECHOBEST = os.environ.get("SIWON_ECHOBEST") == "1"
AMCAP = os.environ.get("SIWON_AMCAP") == "1"
BABFREEZE = float(os.environ.get("SIWON_BABFREEZE", "0"))
ECHONEW = os.environ.get("SIWON_ECHONEW") == "1"
_FIN_INNATE = np.array([.0925 * .222, .081 * .778, .081 * .222, 0.0, .8265 * .778, .8265 * .222, .0925 * .778]); _FIN_INNATE /= _FIN_INNATE.sum()
_AMP_INNATE = np.zeros(19)
for _c, _v in {"ㅎ": .366, "ㅁ": .634 * .8265 * .778, "ㅂ": .634 * .8265 * .111, "ㅃ": .634 * .8265 * .111,
               "ㄴ": .634 * .081 * .778, "ㄷ": .634 * .081 * .111, "ㄸ": .634 * .081 * .111, "ㄱ": .634 * .0925 / 2, "ㄲ": .634 * .0925 / 2}.items():
    _AMP_INNATE["ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ".index(_c)] = _v
_AMP_INNATE /= _AMP_INNATE.sum()
if os.environ.get("SIWON_TENSEDEF") == "1":
    _C19 = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
    for _lax, _ten in (("ㅂ", "ㅃ"), ("ㄷ", "ㄸ"), ("ㄱ", "ㄲ")):
        _AMP_INNATE[_C19.index(_ten)] += _AMP_INNATE[_C19.index(_lax)]; _AMP_INNATE[_C19.index(_lax)] = 0.0
_BAB_AGES2 = [6.5, 10.5, 14.5, 18.5]
_BAB_LV2 = {1: [24.50, 13.38, 10.38, 5.22], 2: [44.89, 34.81, 32.86, 19.15], 3: [22.80, 32.06, 34.54, 29.01], 4: [0.80, 8.06, 8.48, 15.56], 5: [4.00, 11.70, 13.77, 30.13]}
_BAB_AGES = [10.5, 14.5, 18.5]
_BAB_LV = {1: [13.38, 10.38, 5.22], 2: [34.81, 32.86, 19.15], 3: [32.06, 34.54, 29.01], 4: [8.06, 8.48, 15.56], 5: [11.70, 13.77, 30.13]}
_BAB_CVCV = [0.55 / 3.90, 0.54 / 4.08, 0.67 / 7.40]
LEXV = os.environ.get("SIWON_LEXOUT", "0"); LEXOUT = LEXV in ("1", "2"); LEX_SHORT = 5 if LEXV == "1" else 3
MOUTH = os.environ.get("SIWON_MOUTH") == "1"
HIPPO = os.environ.get("SIWON_HIPPO") == "1"
BIGW = os.environ.get("SIWON_BIGW") == "1"
IMIT = os.environ.get("SIWON_IMIT") == "1"
CONT = os.environ.get("SIWON_CONT") == "1"
TALK = float(os.environ.get("SIWON_TALK", "0"))
OLDREPLAY = os.environ.get("SIWON_OLDREPLAY") == "1"
FOLLOW = float(os.environ.get("SIWON_FOLLOW", "0"))
REACT = float(os.environ.get("SIWON_REACT", "0"))
NOVATT = os.environ.get("SIWON_NOVATT") == "1"
NOV_LOGODDS = float(np.log(0.585 / 0.415))
CUR_RATIO = 45.9 / 28.1
SHOW_P = 0.44 if os.environ.get("SIWON_SHOW") == "1" else 0.0
REFT = float(os.environ["SIWON_REFT"]) if os.environ.get("SIWON_REFT") else None
REFT_SWAP = (1.0 - REFT / 0.96) if REFT is not None else 0.0
CL = os.environ.get("SIWON_CL") == "1"
RSF = os.environ.get("SIWON_RSF") == "1"
NAMETHIN = os.environ.get("SIWON_NAMETHIN") == "1"
HFB = os.environ.get("SIWON_HFB") == "1"
HFB2 = os.environ.get("SIWON_HFB2") == "1"
NT_KEEP = json.load(open(os.path.join(os.path.dirname(__file__), "name_keep.json"), encoding="utf-8"))["keep"] if NAMETHIN else {}
NT_NAMES = sorted(NT_KEEP, key=len, reverse=True)
_NT_JS = {"이": "가", "을": "를", "은": "는", "이랑": "랑", "으로": "로", "이야": "야", "아": "야", "이가": "가", "이는": "는", "이도": "도", "이를": "를", "이에요": "예요", "이지": "지", "이네": "네", "이다": "다"}
def _rs_s(a): return float(np.interp(a, [6, 9, 12, 15, 18], [0.086, 0.075, 0.135, 0.42, 1.0]))
CL_AGE = os.environ.get("SIWON_CL_AGE") == "1"
def _cl_p(a): return float(np.interp(a, [7.5, 11.5, 15.0, 19.0], [0.074, 0.055, 0.29, 0.33]))
A0 = 15 + P + VD + 4
E0 = A0 + 2 * NA
FACE_OF_TONE = {"cds": (.6, 0, 0), "play": (1, 0, 0), "praise": (1, 0, 0), "soothe": (.4, 0, 0), "question": (.5, 0, 0),
                "firm": (0, 1, 0), "irritated": (0, 1, 0), "alarm": (0, 0, 1), "flat": (0, .2, 0), "calm": (.2, 0, 0)}
BODY_PLAY = ("까꿍", "간질", "간지럼", "슈웅", "높이 높이", "잡으러", "이랴")
SILLY = ["우스운 얼굴", "이상한 소리", "머리에 물건 얹기", "가짜 재채기", "엉덩이 흔들기"]
SILLY_NEED = {"머리에 물건 얹기": ("쥐기", "앉기"), "엉덩이 흔들기": ("서기",)}
EYE = 0.004
CONTINGENT = 0.012
GLANCE = 0.25
AWAY_P = 0.08
HURT_P = 0.02
PAIN_BEATS = 4
TOUCH_P, TOUCH_SAME = 0.19, 0.74
MIRROR_P = 0.04
ME_KO = ["미소", "웃음", "울음", "화난 얼굴", "겁먹은 얼굴"]
EMO_WORDS = {"좋음": ("좋아", "재밌어", "웃겨"), "화남": ("싫어", "화나", "아니"), "겁": ("무서워",), "슬픔": ("슬퍼", "속상해")}
ACT_TYPES = ["REACH", "ARMS_UP", "GIVE", "SHOW", "HOLD", "ASK", "REFUSE", "TAKE"]
ACT_TGT = ["food", "drink", "object", "person"]
FOODW = ("맘마", "밥", "빵", "까까", "과자", "아이스크림", "키위", "바나나", "딸기", "사과", "떡", "계란", "김", "국", "당근", "이유식", "간식")
DRINKW = ("물", "우유", "주스")
HUGW = ("안아", "업어", "태워", "비행기", "무등", "안겨", "업혀")
KEY_ACT = {"interpret_obj": ("ASK", "object"), "interpret_food": ("ASK", "food"), "interpret_drink": ("ASK", "drink"),
           "interpret_hug": ("ASK", "person")}
KEY_FALLBACK = {"feed_milk": ("GIVE", "food"), "feed_solid": ("GIVE", "food"), "hungry": ("GIVE", "food"), "snack": ("GIVE", "food"),
                "water": ("GIVE", "drink"), "cuddle": ("HOLD", "person"), "sleep": ("HOLD", "person"), "soothe": ("HOLD", "person"),
                "pain": ("HOLD", "person"), "sick": ("HOLD", "person"), "night": ("HOLD", "person"), "obj": ("SHOW", "object"),
                "obj_join": ("SHOW", "object"), "answer": ("SHOW", "object"), "gift": ("GIVE", "object"), "book": ("SHOW", "object"),
                "no": ("TAKE", "object"), "no_take": ("TAKE", "object")}


def act_vec(a):
    v = np.zeros(NA)
    if a:
        v[ACT_TYPES.index(a[0])] = 1.0; v[8 + ACT_TGT.index(a[1])] = 1.0
    return v


def tag_line(text):
    if not text:
        return None
    tgt = ("drink" if any(w in text for w in DRINKW) else "food" if any(w in text for w in FOODW)
           else "person" if any(w in text for w in HUGW) else "object")
    if any(x in text for x in ("줄게", "줄까", "여기 있", "받아", "가져왔", "주께", "따라 줄")):
        return ("HOLD", "person") if tgt == "person" else ("GIVE", tgt)
    if any(x in text for x in ("줘", "주세요", "달라", "할래", "먹을래", "먹고 싶", "하고 싶", "배고파", "목말라")):
        if tgt == "person":
            return ("ARMS_UP", "person")
        if "배고파" in text and tgt == "object": tgt = "food"
        if "목말라" in text and tgt == "object": tgt = "drink"
        return ("REACH", tgt)
    if any(x in text for x in ("안 돼", "지지", "하지 마", "만지면")):
        return ("TAKE", "object")
    if any(x in text for x in ("싫어", "안 먹", "안 갈", "안 할", "안 올")):
        return ("REFUSE", tgt)
    return None


def want_of(needs, reaching=False):
    if reaching: return ("REACH", "object")
    if needs.get("hunger", 0) > 0.4: return ("REACH", "food")
    if needs.get("thirst", 0) > 0.4: return ("REACH", "drink")
    if needs.get("lonely", 0) > 0.4: return ("ARMS_UP", "person")
    return None
JOSA_ = ("", "가", "이", "를", "을", "는", "은", "도", "야", "에", "랑", "만", "좀", "으로", "로", "이랑", "에다", "까지")


_NAMED_FAST = {}
_JOSA_LENS = sorted({len(j) for j in JOSA_}, reverse=True)
_PUNCT = None


def named(text, names):
    import re as _re
    global _PUNCT
    if _PUNCT is None: _PUNCT = _re.compile(r"[^\w\s]")
    toks = _PUNCT.sub(" ", text).split()
    if names is SEEABLE_BY_LEN:
        ns = _NAMED_FAST.get(id(names))
        if ns is None or ns[0] != len(names):
            ns = (len(names), set(names)); _NAMED_FAST[id(names)] = ns
        for i, t in enumerate(toks):
            nx = toks[i + 1] if i + 1 < len(toks) else ""
            for k in range(len(t), 0, -1):
                n = t[:k]
                if t[k:] in JOSA_ and n in ns[1]:
                    if n == "코" and nx[:1] in ("자", "잘"): continue
                    if n == "눈" and nx[:1] in ("와", "온", "오", "내"): continue
                    return n
        return None
    for i, t in enumerate(toks):
        nx = toks[i + 1] if i + 1 < len(toks) else ""
        for n in names:
            if t.startswith(n) and t[len(n):] in JOSA_:
                if n == "코" and nx[:1] in ("자", "잘"): continue
                if n == "눈" and nx[:1] in ("와", "온", "오", "내"): continue
                return n
    return None
KC = P + 13
BEATS, GAMMA, LAMBDA, C_RED, C_STATE = 6, 0.9, 0.8, 0.3, 0.3
SOFT = {"face", "obj", "soothe", "cuddle", "babble", "busy", "sleep", "feed_milk", "feed_solid", "diaper", "night"}
EFFORT = {"rest": 0.0, "vocal": 0.006, "person": 0.006, "object": 0.012, "point": 0.006, "smile": 0.003, "silly": 0.010,
          "show": 0.008, "away": 0.002, "touch_self": 0.002, "pat": 0.008, "hug": 0.012, "give": 0.008}
if VPLAY:
    EFFORT["vocal"] = 0.0
CHAIN = {"face", "obj", "obj_join", "cuddle", "feed_milk", "feed_solid", "hungry", "book", "walk", "bath", "soothe", "sleep",
         "playground", "mart", "count", "color", "pretend", "chat24", "answer", "wake", "grandma", "teacher", "diaper", "pain",
         "mom_art", "mom_plant", "mom_cook", "dad_car", "dad_ball", "dad_fish", "rough", "praise", "babble", "water", "snack"}
KIND_KO = {"rest": "가만히 있기", "vocal": "소리 내기", "person": "사람 찾기", "object": "물건 탐색", "point": "가리키기",
           "smile": "웃어 보이기", "silly": "우스운 짓", "show": "들어 보여 주기", "away": "고개 돌리기",
           "touch_self": "자기 몸 만지기", "pat": "토닥이기", "hug": "안아 주기", "give": "물건 건네기"}
DOW = "월화수목금토일"
TURN_MAX = 4
REQ_RE = re.compile(r"(어디\s*있|줘|줄래|가져와|가지고\s*와|주세요)")
INTERJ = {"아이고", "아이구", "어머", "어우", "어이", "으아", "으이", "아으", "아우", "에이", "우와", "우아", "어어", "아아", "음", "앙",
          "엉", "잉", "응아", "아음", "아자", "오이"}


def W_nov(W, o):
    if o not in OBJ:
        return 0.0
    n = W.looked.get(o, 0) if hasattr(W, "looked") else 0
    return 1.0 / (1.0 + 0.3 * max(0, n - 1))


def snov_seq(L, toks):
    pre = getattr(L, "heard_pre", {}); out = []; cur = ()
    for t in toks:
        out.append(1.0 / (1.0 + 0.3 * max(0, pre.get(cur, 0) - 1)) if cur else 0.0)
        cur = () if (T_SP <= t <= EOU or t >= T_SENS) else cur + (t,)
    return out


def snov_learn(L, toks):
    pre = L.__dict__.setdefault("heard_pre", {}); cur = ()
    for t in toks:
        if T_SP <= t <= EOU or t >= T_SENS:
            cur = ()
        else:
            cur = cur + (t,); pre[cur] = pre.get(cur, 0) + 1


class Stream:

    def __init__(self, L, c, rng=None, index=True):
        self.L, self.c, self.rng, self.index = L, c, rng or L.rng, index
        self.prev, self.nxt, self.S, self.w, self.is_heard, self.own, self.decs = [], [], [], [], [], [], []
        self.h0 = L.h.copy()
        self.segs = []
        self.vis_ch = []
        self.prev_obj = None
        self.fl = {"held": 0.0, "feeding": 0.0, "motion": 0.0, "water": 0.0}
        self.people, self.place = list(c["people"]), c["place"]
        self.reach, self.far = L.world.scene(self.place, L.age_m, self.rng, L.can("기기"))
        self.focus = self.attend = self.cg = self.pending = self.touching = None
        self.food = None
        self.agenda, self.heard, self.said, self.label, self.sur = [], [], [], [], []
        self.pleasure, self.D_prev, self.landmark, self.crying = 0.0, L._D(), False, False
        self.reaching = False
        self.fm_prev, self.arrived = (dict(self.fl), set(self.reach), None), set()
        self.done_to_me, self.echoed, self.hugged_back = set(), False, False
        self.face = np.zeros(4)
        self.me = np.zeros(5)
        self.bpl, self.bar, self.z, self.startle = 0.0, 0.0, 1.0, 0.0
        self.blocked = None
        self._percept()

    def _percept(self):
        W = self.L.world
        v = 0.5 * W.sig[self.place]
        for p in self.people:
            v = v + 0.7 * W.sig[p]
        if self.focus:
            v = v + (W.touch_sig[self.focus] if self.touching == self.focus and self.focus in W.touch_sig else W.sig[self.focus])
        if self.food:
            v = v + W.food_eat[self.food]
        if TRACE:
            for wgt, o in zip((0.5, 0.25), getattr(self, "trail", [])):
                if o in W.sig and o != self.focus:
                    v = v + wgt * W.sig[o]
        self.percept = v

    def _hippo_obj(self):
        W, f = self.L.world, self.focus
        return W.sig[f] if (f is not None and f in W.sig and (f in OBJ or str(f).startswith("x:"))) else None

    def _hippo_ctx(self):
        W = self.L.world
        v = 0.5 * W.sig[self.place] if self.place in W.sig else np.zeros(P)
        for p in self.people:
            if p in W.sig: v = v + 0.7 * W.sig[p]
        return v

    def _objslots(self):
        W, z = self.L.world, np.zeros(P)
        f = self.focus if (self.focus in OBJ and self.focus in W.sig) else None
        a = z if f is None else (W.touch_sig[f] if (self.touching == f and f in W.touch_sig) else W.sig[f])
        near = [o for o in ([getattr(self, "prev_obj", None)] + list(self.reach) + list(self.far)) if o in OBJ and o in W.sig and o != f]
        return a, (W.sig[near[0]] if near else z)

    def look(self, obj, touch=False):
        if self.focus in OBJ and obj != self.focus:
            self.prev_obj = self.focus
            if TRACE:
                tr = [self.focus] + [o for o in getattr(self, "trail", []) if o != self.focus and o != obj]
                self.trail = tr[:2]
        if NOVEL and obj in OBJ and obj != self.focus:
            W = self.L.world; W.looked[obj] = W.looked.get(obj, 0) + 1
        self.touching = obj if (touch or (obj is not None and obj == self.touching)) else None
        self.focus = obj; self._percept()
        self.vis_ch.append((len(self.nxt), self._fvec()))

    def _fvec(self):
        W = self.L.world
        return W.sig[self.focus].copy() if self.focus in W.sig else np.zeros(P)

    def vis_targets(self):
        n = len(self.nxt); out = np.zeros((n, P)); cur = self._fvec(); last = {}
        for j, v in self.vis_ch:
            last[j] = v
        ch = sorted(last.items(), key=lambda x: x[0]); k = len(ch)
        for i in range(n - 1, -1, -1):
            while k > 0 and ch[k - 1][0] > i:
                cur = ch[k - 1][1]; k -= 1
            out[i] = cur
        if VISDELTA:
            now = np.zeros(P); k = 0
            for i in range(n):
                while k < len(ch) and ch[k][0] <= i:
                    now = ch[k][1]; k += 1
                out[i] = out[i] - now
        return out

    def feel(self, dv, da=0.0):
        self.pleasure += dv; self.bpl += dv; self.bar += da

    def my_want(self):
        if getattr(self, "handling", None) and os.environ.get("SIWON_EFF") == "1":
            return ("HOLD", "object")
        return want_of(self.L.body, self.reaching)

    def state(self, voice=None, pros=None, recall=0.0, act=None):
        b, s = self.L.body, np.zeros(DS)
        s[:7] = [b[k] for k in NEEDS]
        s[7], s[8], s[9] = b["stress"], b["sleep_debt"], float(self.L.sick)
        s[10:15] = [self.fl["held"], self.fl["feeding"], self.fl["motion"], float(self.c["dark"]), self.fl["water"]]
        s[15:15 + P] = self.percept + self.rng.normal(0, 0.04, P)
        if voice:
            s[15 + P:15 + P + VD] = self.L.world.voice[voice]
        if pros is not None:
            s[15 + P + VD:15 + P + VD + 4] = pros
        s[A0:A0 + NA] = act_vec(act)
        s[A0 + NA:A0 + 2 * NA] = act_vec(self.my_want())
        s[E0], s[E0 + 1] = b["val"], b["aro"]
        s[E0 + 2] = 1.0 if (self.attend or self.fl["held"]) else 0.0
        s[E0 + 3:E0 + 7] = self.face
        s[E0 + 7:E0 + 12] = self.me
        s[REC] = recall
        if NOVEL:
            s[NOV] = W_nov(self.L.world, self.focus)
        if MULTI:
            s[OA0:OA0 + P], s[OB0:OB0 + P] = self._objslots()
        return s

    def _push(self, toks, s, heard):
        L = self.L
        if len(toks):
            self.segs.append((len(self.nxt), L.h.copy()))
        sn = snov_seq(L, toks) if SNOV else None
        s0 = s
        im = None
        for i, t in enumerate(toks):
            s = s0
            if sn is not None and sn[i]:
                s = s0.copy(); s[SN0] = sn[i]
            if im is not None:
                s = s.copy(); s[15:15 + P] = s[15:15 + P] + im
            self.prev.append(L.last_tok); self.nxt.append(t); self.S.append(s)
            self.w.append(1.0 if heard else 0.0); self.is_heard.append(heard)
            L.h, lg = L.brain.step(L.h, L.last_tok, s, L.mask)
            if REACT and heard and "Wvis" in L.brain.p:
                vh = L.brain.p["Wvis"] @ L.h + L.brain.p["bvis"]; nv = float(np.linalg.norm(vh))
                im = (REACT * min(1.0, nv) / (nv + 1e-9)) * vh if nv > 1e-6 else None
            if IMIT and L.imit is None:
                L.imit = Copier(L.h.size, T_SP, EOU, 6e-4 * L.genome["뇌"]["학습속도"])
            if IMIT:
                cp = L.imit
                if heard and t < T_SENS:
                    g = lg.copy(); g[T_SENS:T_SENS + N_SENS] = -1e9; mx = g.max(); g = np.exp(g - mx); g /= g.sum()
                    cp.learn(L.h, g, t)
                elif t < T_SENS:
                    cp.step(t)
            if heard:
                if "Wt" in L.brain.p:
                    if L.brain.touch_steps(np.array([L.last_tok]), np.array([t]))[0]:
                        lg = L.brain.touch_logits(L.h); t = N_SENS if t == EOU else t - T_SENS
                    else:
                        lg = lg.copy(); lg[T_SENS:T_SENS + N_SENS] = -1e9
                m = lg.max(); self.sur.append(float(m + np.log(np.exp(lg - m).sum()) - lg[t]))
                t = self.nxt[-1]
            L.last_tok = t
        if IMIT and len(toks):
            L.imit.end_utt(heard)
        if SNOV and heard:
            snov_learn(L, toks)

    def hear(self, who, text, tone="cds", echo=False, to_baby=True, act="auto"):
        if not text:
            return
        L = self.L
        if DEAF and who != "self":
            if to_baby:
                self.spoke = getattr(self, "spoke", set()) | {who}
                if who in ADULTS:
                    self.cds_n = getattr(self, "cds_n", 0) + len(text.split())
            return
        if _NOUNKEEP is not None and _NK_ALL and to_baby and who not in ("self", "tv"):
            rnk = L.__dict__.setdefault("nk_rng", np.random.default_rng(57))
            if getattr(L, "_nk_alln", None) is None:
                W_ = L.world
                L._nk_alln = sorted({SPOKEN.get(o, str(o).replace("x:", "")).replace(" ", "") for o in W_.sig
                                      if isinstance(o, str) and (o in OBJ or o.startswith("x:")) and "#" not in o} | set(_NK_NAMES) - {""}, key=len, reverse=True)
            _tk = text.split(" "); _pos = []
            for _i, _w in enumerate(_tk):
                _p = re.sub(r"[^가-힣]", "", _w)
                for _n in L._nk_alln:
                    if _p.startswith(_n):
                        _sf = _p[len(_n):]
                        if _sf in _NK_PART and not (len(_n) == 1 and _sf in ("아", "로")): _pos.append((_i, _n, _p)); break
            if _pos and rnk.random() >= _NOUNKEEP:
                for _i, _n, _p in _pos:
                    _w = _tk[_i]; _k = _w.find(_p); _sf = _p[len(_n):]
                    if _k >= 0: _tk[_i] = _w[:_k] + "이거" + _NK_JS.get(_sf, _sf) + _w[_k + len(_p):]
                text = " ".join(_tk)
        elif _NOUNKEEP is not None and to_baby and who not in ("self", "tv"):
            rnk = L.__dict__.setdefault("nk_rng", np.random.default_rng(57)); _tk = text.split(" ")
            if any(any(re.sub(r"[^가-힣]", "", w).startswith(n) and len(re.sub(r"[^가-힣]", "", w)) - len(n) <= 2 for n in _NK_NAMES) for w in _tk) and rnk.random() >= _NOUNKEEP:
                for _i, _w in enumerate(_tk):
                    for _n in _NK_NAMES:
                        if _n in _w and len(re.sub(r"[^가-힣]", "", _w)) - len(_n) <= 2: _tk[_i] = _w.replace(_n, "이거", 1); break
                text = " ".join(_tk)
        if BABBLE and to_baby and who not in ("self", "tv"):
            vh = L.__dict__.setdefault("vowel_heard", np.zeros(21)); oh = L.__dict__.setdefault("onset_heard", np.zeros(T_JUNG))
            for t in encode(text):
                if T_JUNG <= t < T_JONG: vh[t - T_JUNG] += 1
                elif t < T_JUNG: oh[t] += 1
                elif FINATT and T_JONG <= t < T_JONG + 27:
                    from .motor import REP as _REP, CL as _CL
                    L.__dict__.setdefault("coda_heard", np.zeros(7))[_CL.index(_REP[JONG[t - T_JONG + 1]])] += 1
        if NAMETHIN and to_baby and who not in ("self", "tv"):
            rnt = L.__dict__.setdefault("nt_rng", np.random.default_rng(41)); out = []
            for tok in text.split(" "):
                core = re.sub(r"[^가-힣]", "", tok); rep = None
                for f in NT_NAMES:
                    if core.startswith(f) and len(core) - len(f) <= 2:
                        if rnt.random() >= NT_KEEP[f]:
                            i0 = tok.find(core); rep = tok[:i0] + "이거" + _NT_JS.get(core[len(f):], core[len(f):]) + tok[i0 + len(core):]
                        break
                out.append(rep if rep is not None else tok)
            text = " ".join(out)
        if to_baby:
            self.spoke = getattr(self, "spoke", set()) | {who}
            if who in ADULTS:
                self.cds_n = getattr(self, "cds_n", 0) + len(text.split())
        if echo:
            self.echoed = True
        if IMIT or HIPPO:
            self.lh_words = {plain(w) for w in text.split()} - {"", "…"}
            self.lh_seq = [plain(w) for w in text.split() if plain(w) not in ("", "…")]
        pros = L.fam.prosody(who, tone, self.rng)
        vo = who if self.rng.random() < 0.5 else None
        act = tag_line(text) if act == "auto" else act
        W, bt = L.world, None
        if W.more and to_baby:
            if self.fl["feeding"] > 0 or self.food:
                f = named(text, FOOD)
                if f and f != self.food:
                    self.food = f; self._percept()
            if who in ("mom", "dad", "grandma", "teacher") and who in self.people:
                part = named(text, BODY)
                if part and self.rng.random() < TOUCH_P:
                    bt = part if self.rng.random() < TOUCH_SAME else [x for x in BODY if x != part][int(self.rng.integers(len(BODY) - 1))]
        _ref_saved = None
        if REFT is not None and to_baby and who not in ("self", "tv") and self._hippo_obj() is not None:
            rr = L.__dict__.setdefault("ref_rng", np.random.default_rng(31))
            ej = [re.sub(r"[^가-힣]", "", w) for w in text.split()]
            def _rn(o): return SPOKEN.get(o, str(o).replace("x:", "")).replace(" ", "")
            def _ok(o): return o in W.sig and (o in OBJ or str(o).startswith("x:")) and "#" not in str(o)
            nmd = {o for o in {self.focus} | set(self.reach) | set(self.far) if _ok(o) and any(e.startswith(_rn(o)) and len(e) - len(_rn(o)) <= 2 for e in ej)}
            if self.focus in nmd and rr.random() < REFT_SWAP:
                comp = sorted(o for o in set(self.reach) | set(self.far) if _ok(o) and o not in nmd)
                _ref_saved = (self.focus, self.touching)
                self.focus = comp[int(rr.integers(len(comp)))] if comp else None; self.touching = None; self._percept()
                L.ref_n = getattr(L, "ref_n", 0) + 1
        _hip_none = False
        if RSF and to_baby and who not in ("self", "tv"):
            rr2 = L.__dict__.setdefault("rs_rng", np.random.default_rng(23))
            ej = [re.sub(r"[^가-힣]", "", w) for w in text.split()]
            def _rn2(o): return SPOKEN.get(o, str(o).replace("x:", "")).replace(" ", "")
            def _ok2(o): return o in W.sig and (o in OBJ or str(o).startswith("x:")) and "#" not in str(o)
            own = _ref_saved[0] if _ref_saved is not None else self.focus
            tgt = None
            for o in [own] + list(self.reach) + list(self.far):
                if o is not None and _ok2(o) and any(e.startswith(_rn2(o)) and len(e) - len(_rn2(o)) <= 2 for e in ej): tgt = o; break
            if tgt is None and own is not None and _ok2(own) and rr2.random() < 0.5: tgt = own
            if rr2.random() < _rs_s(L.age_m):
                L.rs_n = getattr(L, "rs_n", 0) + 1
                if tgt is None: _hip_none = True
                elif tgt != self.focus:
                    if _ref_saved is None: _ref_saved = (self.focus, self.touching)
                    self.focus = tgt; self.touching = None; self._percept()
        if CL and HIPPO and to_baby and who not in ("self", "tv") and len(L.hippo.forms) and getattr(L.hippo, "cbar", None) is not None:
            rr = L.__dict__.setdefault("ref_rng", np.random.default_rng(31))
            ej = [re.sub(r"[^가-힣]", "", w) for w in text.split()]
            def _rn(o): return SPOKEN.get(o, str(o).replace("x:", "")).replace(" ", "")
            def _ok(o): return o in W.sig and (o in OBJ or str(o).startswith("x:")) and "#" not in str(o)
            cand = sorted({o for o in [self.focus] + list(self.reach) + list(self.far) if o is not None and _ok(o)})
            nmd = {o for o in cand if any(e.startswith(_rn(o)) and len(e) - len(_rn(o)) <= 2 for e in ej)}
            if nmd and self.focus not in nmd and cand and (not CL_AGE or rr.random() < _cl_p(L.age_m)):
                hp = L.hippo; K = len(hp.forms); nb = min(K, len(hp.cbar))
                U = [hp.idx[u] for u in hp.seg.units(text, learn=False, known=hp.known) if u in hp.idx]
                sc = []
                for o in cand:
                    c = hp.Wt[hp.obj_cells(W.sig[o]), :K].sum(0).astype(np.float64); c[:nb] -= hp.cbar[:nb]
                    pos = float(np.sum(np.maximum(c[U], 0))) if U else 0.0
                    b = int(np.argmax(c))
                    if b not in set(U): pos -= max(0.0, float(c[b]))
                    sc.append(pos)
                sc = np.array(sc)
                if sc.max() - sc.min() > 1e-12:
                    best = [o for o, v in zip(cand, sc) if v >= sc.max() - 1e-12]
                    nbst = best[int(rr.integers(len(best)))]
                    if nbst != self.focus:
                        if _ref_saved is None: _ref_saved = (self.focus, self.touching)
                        self.focus = nbst; self.touching = None; self._percept()
                        L.cl_n = getattr(L, "cl_n", 0) + 1
        if bt: self.percept = self.percept + W.body_sig[bt]
        s_in = self.state(vo, pros, act=act)
        if bt: self.percept = self.percept - W.body_sig[bt]
        self._push(encode(text.replace(" ", "") if (NOSP and who != "self") else text) + [EOU], s_in, True)
        if HIPPO and to_baby and who not in ("self", "tv"):
            _hw = None if _hip_none else self._hippo_obj()
            if PBIND and _hw is None and not _hip_none and self.focus is None and who in W.sig and who in self.people:
                _hw = W.sig[who]
            if HFB and not _hip_none:
                _ex = ([W.food_eat[self.food]] if (self.food and self.food in W.food_eat) else []) + ([W.body_sig[bt]] if (bt and bt in W.body_sig) else [])
                if _ex:
                    if HFB2: _hw = ([_hw] if _hw is not None else []) + _ex
                    else:
                        for _x in _ex: _hw = _x if _hw is None else _hw + _x
            from . import fastword as _FWX
            _FWX.CUR_AGE[0] = L.age_m
            if _JA_PTS is not None and _hw is not None and self.rng.random() >= float(np.interp(L.age_m, *_JA_PTS)):
                _hw = None
            _htext = text
            if _MISS_PTS is not None and self.rng.random() < 1.0:
                _q = float(np.interp(L.age_m, *_MISS_PTS)); _names = sorted({SPOKEN.get(o, str(o).replace("x:", "")).replace(" ", "") for o in [self.focus] + list(getattr(self, "reach", []) or []) + list(getattr(self, "far", []) or []) if isinstance(o, str)}, key=len, reverse=True)
                _toks = _htext.split(" ")
                for _i, _tk in enumerate(_toks):
                    for _f in _names:
                        if _f and _f in _tk and self.rng.random() < _q:
                            _k = int(self.rng.integers(len(_f))); _g = _f[:_k] + chr(0xAC00 + 588 * int(self.rng.integers(19)) + 28 * int(self.rng.integers(21))) + _f[_k + 1:]
                            _toks[_i] = _tk.replace(_f, _g, 1); break
                _htext = " ".join(_toks)
            L.hippo.hear(_htext, _hw, self._hippo_ctx())
            if ECHONEW:
                self._just_bound = None
                if _hw is not None and not isinstance(_hw, list):
                    try:
                        _hp = L.hippo; _us = getattr(_hp, "last_us", None) or []
                        _x = _hp.obj_cells(_hw); _K = len(_hp.forms); _cb = getattr(_hp, "cbar", None)
                        _best, _bv = None, 0.0
                        for _u in set(_us):
                            _i = _hp.idx.get(_u)
                            if _i is None or _i >= _K: continue
                            _v = float(_hp.Wt[_x, _i].sum()) - (float(_cb[_i]) if (_cb is not None and _i < len(_cb)) else 0.0)
                            if _v > _bv and len(_u) >= 2: _best, _bv = _u, _v
                        self._just_bound = _best
                    except Exception:
                        self._just_bound = None
        if WEPI and who in ADULTS:
            L.wepi.add(s_in, encode(text) + [EOU], L.now(), L.age_m)
        if _ref_saved is not None:
            self.focus, self.touching = _ref_saved; self._percept()
        if to_baby and who not in ("self", "tv"):
            self.lastline = (who, text)
        if (to_baby and SHOW_P > 0 and who in ("mom", "dad", "grandma", "teacher") and who in self.people):
            n = named(text, SEEABLE_BY_LEN)
            k = W.thing_of(n, L.age_m) if n else None
            if k and k != self.focus and self.rng.random() < SHOW_P:
                self.look(k)
                if LT_STAY and k not in self.reach and k not in self.far:
                    self.far.append(k)
        if (GAZE and to_baby and who not in ("self", "tv")):
            dur = len(text.split()) / 2.3
            tau = 2.16
            if JOINT and self.focus in OBJ and named(text, [SPOKEN.get(self.focus, self.focus)]):
                tau = 2.16 + 2.3
            if self.rng.random() < 1.0 - np.exp(-dur / tau):
                vis = [o for o in list(self.reach) + list(self.far) if o in W.sig and o != self.focus]
                if vis:
                    wv = np.array([1.0 + 2.0 * np.tanh(W.likes.get(o, 0.0) / 25.0) for o in vis]); wv /= wv.sum()
                    self.look(vis[int(self.rng.choice(len(vis), p=wv))])
        self.heard.append((who, text))
        if (to_baby and os.environ.get("SIWON_GAME") == "1" and who in ("mom", "dad", "grandma", "teacher")
                and who in self.people and REQ_RE.search(text)):
            avail = list(W.available(self.place, L.age_m)) + ([self.focus] if self.focus in OBJ else [])
            nm = {SPOKEN[o]: o for o in avail if o in OBJ}
            nm.update({o: o for o in avail if o in OBJ})
            n = named(text, sorted(nm, key=len, reverse=True))
            if n:
                self.request = (nm[n], who, getattr(self, "ndec", 0))
        if to_baby:
            g, B = L.genome["기질"], L.body
            sat = max(0.0, 1.0 - 1.5 * B["social"])
            self.feel(0.02 * (0.5 + g["사교성"]) * float(np.clip(pros[1], 0, 1.5)) * float(pros[2] < 1.0) * sat,
                      0.12 * max(0.0, float(pros[2]) + 0.5) + 0.08 * max(0.0, float(pros[1])))
            B["social"] = min(1.0, B["social"] + 0.04 * (1.3 - g["사교성"]))
            if B["social"] > 0.7:
                B["stress"] = min(1.0, B["stress"] + 0.01 * (0.5 + g["예민함"]))
            startle = max(0.0, float(pros[2]) - 1.2) * 0.3 * (0.5 + g["예민함"])
            self.feel(-startle, 2.0 * startle); self.startle += startle
            L.body["stress"] = min(1.0, L.body["stress"] + startle)
            fc = FACE_OF_TONE.get(tone)
            if fc is not None and who not in ("tv", "self"):
                fp = L.fam.P.get(who)
                f = np.array(fc, float)
                if fp is not None:
                    f[0] = min(1.0, f[0] + 0.3 * fp.joy); f[1] = min(1.0, f[1] + 0.4 * max(0.0, fp.stress - 0.4))
                self.face[:3] = np.maximum(self.face[:3], f)
            if tone in ("firm", "irritated"):
                self.feel(-0.012 * (0.5 + g["예민함"]), 0.15)
            if any(k in text for k in BODY_PLAY):
                self.feel(0.01, 0.35)
        if self.index:
            if to_baby:
                L.recent.append(text)
            if not echo:
                L._index_heard(who, text)

    def sense(self, obj):
        self._push(self.L.world.sensation(obj, self.L.age_m, self.rng), self.state(), True)

    def _close(self):
        D = self.L._D()
        if self.decs:
            self.decs[-1]["r"] += C_RED * (self.D_prev - D) - C_STATE * D + self.pleasure
        self.D_prev, self.pleasure = D, 0.0

    def decide(self, cands):
        L = self.L
        self.ndec = getattr(self, "ndec", 0) + 1
        self._close()
        self.reaching = False
        self.handling = None
        C = np.array([c[2] for c in cands]); s = self.state()
        L.h, _ = L.brain.step(L.h, L.last_tok, s, L.mask)
        pi = L.brain.scores(L.h, C, s); V = L.brain.value(L.h, s)
        keys = [f"{c[0]}:{c[1]}" for c in cands]
        if getattr(L, "epi", None) is not None:
            b = L.epi.bias(s, keys, L.now())
            if b.any():
                lg = np.log(pi + 1e-12) + b; lg -= lg.max(); pi = np.exp(lg); pi /= pi.sum()
        if getattr(self, "goal", None) is not None:
            b = L._plan_bias(self.goal, cands)
            lg = np.log(pi + 1e-12) + b; lg -= lg.max(); pi = np.exp(lg); pi /= pi.sum()
        if NOVATT:
            nb = np.array([L._curio_r(c[1]) * NOV_LOGODDS if (c[0] in ("object", "point") and c[1] in OBJ) else 0.0 for c in cands])
            if nb.any():
                lg = np.log(pi + 1e-12) + nb; lg -= lg.max(); pi = np.exp(lg); pi /= pi.sum()
        if LOOK2 and getattr(self, "lastline", None):
            b = L._look_bias2(self, cands, s, *self.lastline)
            if b.any():
                lg = np.log(pi + 1e-12) + b; lg -= lg.max(); pi = np.exp(lg); pi /= pi.sum()
        if os.environ.get("SIWON_LOOK") == "1" and getattr(self, "lastline", None):
            b = L._look_bias(self, cands, s, *self.lastline)
            if b.any():
                lg = np.log(pi + 1e-12) + b; lg -= lg.max(); pi = np.exp(lg); pi /= pi.sum()
        self.lastline = None
        if os.environ.get("SIWON_ATTN") == "1":
            b = attn_bias(L.fm, [(c[0], L._ent_of(c[0], c[1])) for c in cands], L.age_m)
            if b.any():
                lg = np.log(pi + 1e-12) + b; lg -= lg.max(); pi = np.exp(lg); pi /= pi.sum()
        L.v_ema = 0.995 * L.v_ema + 0.005 * V
        j = int(self.rng.choice(len(cands), p=pi))
        self.prev.append(L.last_tok); self.nxt.append(ACT); self.S.append(s)
        self.w.append(0.0); self.is_heard.append(False)
        L.last_tok, L.v_last = ACT, V
        self.decs.append({"t": len(self.nxt) - 1, "C": C, "j": j, "V": V, "r": 0.0, "key": keys[j], "s": s})
        return j

    def _am_count(self):
        L = self.L; d = int(L.day)
        if L.__dict__.get("am_day") != d:
            if L.__dict__.get("am_day") is not None:
                L.am_vpd = 0.8 * float(L.__dict__.get("am_vpd", 70.0)) + 0.2 * float(L.__dict__.get("am_n", 0))
            L.am_day, L.am_n = d, 0
        L.am_n = L.__dict__.get("am_n", 0) + 1

    def _motor_babble(self):
        L, rng = self.L, self.rng; a = L.age_m
        if AUDMOTOR and AM_DAILY: self._am_count()
        if AUDMOTOR:
            w = np.array([float(np.interp(BABFREEZE if BABFREEZE > 0 else a, _BAB_AGES2, _BAB_LV2[k])) for k in (1, 2, 3, 4, 5)]); w /= w.sum()
            if rng.random() < w[0] + w[1]:
                lv = 1
            else:
                k_ = L.__dict__.setdefault("cb_k", AM_K0)
                _pc = min(k_, (w[3] + w[4]) / (w[2] + w[3] + w[4])) if AMCAP else k_
                lv = (4 if rng.random() < w[3] / (w[3] + w[4]) else 5) if rng.random() < _pc else 3
        else:
            w = np.array([float(np.interp(a, _BAB_AGES, _BAB_LV[k])) for k in (1, 2, 3, 4, 5)]); w /= w.sum()
            lv = 1 + int(rng.choice(5, p=w))
        if lv <= 2:
            return [EOU]
        vh = L.__dict__.get("vowel_heard")
        pv = (vh / vh.sum()) if (vh is not None and vh.sum() > 0) else np.ones(21) / 21
        ok = L.motor.ok if (MOUTH and L.motor is not None) else np.ones(EOU + 1, bool)
        ons = [i for i in range(T_JUNG) if ok[i] and i != 11]
        won = np.array([max(1.0, float(L.motor.on[i])) for i in ons]) if (ons and MOUTH and L.motor is not None) else np.ones(len(ons))
        if AUDMOTOR and ons:
            oh = L.__dict__.get("onset_heard")
            won = np.array([float(L.motor.on[i]) + 1.0 for i in ons]) if (MOUTH and L.motor is not None) else np.ones(len(ons))
            if oh is not None and not DEAF: won = won * np.array([float(oh[i]) + 1.0 for i in ons])
        def V(): return T_JUNG + int(rng.choice(21, p=pv))
        def C(): return ons[int(rng.choice(len(ons), p=won / won.sum()))] if ons else 11
        if AUDMOTOR and AMPRIOR:
            from .brain import _SUB_ON as _SUBO
            _k = float(L.__dict__.get("cb_k", AM_K0)); _oh = L.__dict__.get("onset_heard")
            _amb = np.array(_oh[:19], float) if (_oh is not None and not DEAF) else np.zeros(19)
            _amb[11] = 0.0
            _amb = _amb / _amb.sum() if _amb.sum() > 0 else _AMP_INNATE
            _pc = (1.0 - _k) * _AMP_INNATE + _k * _amb
            if AMP_NOINNATE:
                _u = np.ones(19); _u[11] = 0.0; _u /= _u.sum()
                _pc = _amb if (_oh is not None and np.sum(_oh[:19]) - _oh[11] > 0) else _u
            _okm = (MOUTH and L.motor is not None)
            def C():
                c = int(rng.choice(19, p=_pc))
                if not _okm: return c
                L.motor.note(c)
                if ok[c]: return c
                if c in _SUBO and ok[_SUBO[c]]: return _SUBO[c]
                cand = [i for i in range(19) if ok[i] and i != 11]
                if not cand: return 11
                w = _pc[cand]
                return cand[int(rng.choice(len(cand), p=w / w.sum()))] if w.sum() > 0 else cand[int(rng.integers(len(cand)))]
        out = []
        if lv == 3:
            out = [11, V()]
        elif lv == 4:
            c, v = C(), V(); out = [c, v]
            if rng.random() < float(np.interp(a, _BAB_AGES, _BAB_CVCV)): out += [c, v]
        else:
            fin = [t for t in range(T_JONG, T_SP) if ok[t] and JONG[t - T_JONG + 1] in "ㄱㄴㄷㄹㅁㅂㅇ"]
            for _ in range(int(rng.integers(2, 4))):
                out += [C(), V()]
                if AMPRIOR and FINATT and AUDMOTOR:
                    if rng.random() < 0.2:
                        _ch = L.__dict__.get("coda_heard")
                        _ca = np.array(_ch, float) if (_ch is not None and not DEAF) else np.zeros(7)
                        _ca = _ca / _ca.sum() if _ca.sum() > 0 else _FIN_INNATE
                        _pf = (1.0 - _k) * _FIN_INNATE + _k * _ca
                        if AMP_NOINNATE: _pf = _ca if (_ch is not None and np.sum(_ch) > 0) else np.ones(7) / 7
                        _ft = T_JONG + JONG.index("ㄱㄴㄷㄹㅁㅂㅇ"[int(rng.choice(7, p=_pf))]) - 1
                        if MOUTH and L.motor is not None: L.motor.note(_ft)
                        if ok[_ft]: out.append(_ft)
                elif fin and rng.random() < 0.2: out.append(fin[int(rng.integers(len(fin)))])
        if MOUTH and L.motor is not None:
            for t in out:
                if AUDMOTOR and AMPRIOR and t < T_JUNG: continue
                if FINATT and AMPRIOR and T_JONG <= t < T_JONG + 27: continue
                L.motor.note(t)
        if AUDMOTOR and lv >= 4 and not DEAF:
            if AM_DAILY:
                vpd = max(1.0, float(L.__dict__.get("am_vpd", 70.0)))
                if AMPRIOR: L.cb_k = L.__dict__.get("cb_k", AM_K0) + AM_ALPHA * (70.0 / vpd) * (1.0 - L.__dict__.get("cb_k", AM_K0))
                else: L.cb_k = L.__dict__.get("cb_k", AM_K0) + (0.0171 / vpd) * (1.0 - L.__dict__.get("cb_k", AM_K0))
            else:
                L.cb_k = L.__dict__.get("cb_k", AM_K0) + AM_ALPHA * (1.0 - L.__dict__.get("cb_k", AM_K0))
        return out + [EOU]

    def _lex_ok(self, w):
        L = self.L
        if not (MOUTH and L.motor is not None):
            return True
        return all(L.motor.ok[t] for t in encode(w))

    def _lex_best(self, u):
        L, W = self.L, self.L.world; hp = L.hippo
        here = [o for o in ([self.focus] + list(self.reach)) if o is not None and o in W.sig and (o in OBJ or str(o).startswith("x:"))]
        here += [q for q in self.people if q in W.sig and q != "tv"]
        for o in here[:14]:
            top, _ = hp.retrieve(W.sig[o])
            if top == u:
                return True
        return False

    def _lex_ref(self, u):
        L, W = self.L, self.L.world; hp = L.hippo
        i = hp.idx.get(u)
        if i is None or getattr(hp, "cbar", None) is None or i >= len(hp.cbar):
            return False
        here = [o for o in ([self.focus] + list(self.reach)) if o is not None and o in W.sig and (o in OBJ or str(o).startswith("x:"))]
        for o in here[:12]:
            c = float(hp.Wt[hp.obj_cells(W.sig[o]), i].sum())
            if c - float(hp.cbar[i]) > 0:
                return True
        return False

    def _lex_real(self, w):
        L = self.L
        if not (MOUTH and L.motor is not None):
            return list(encode(w))
        from .brain import _SUB_ON
        out = []
        for t in encode(w):
            if L.motor.ok[t]: out.append(t); continue
            if T_JONG <= t < T_SP: continue
            if t < T_JUNG and t in _SUB_ON and L.motor.ok[_SUB_ON[t]]: out.append(_SUB_ON[t]); continue
            return None
        return out

    def _lex_plan2(self, gate=True):
        L, rng, W = self.L, self.rng, self.L.world
        from .fastword import PA_TAU, PA_S
        hp = L.hippo; cands = []
        if LEX_GATE and not gate:
            return None
        sig = lambda m: 1.0 / (1.0 + np.exp(-(m - PA_TAU) / PA_S)) if np.isfinite(m) else 0.0
        for w in reversed(getattr(self, "lh_seq", [])):
            hit = next((w[:k] for k in range(min(len(w), 5), 1, -1) if w[:k] in hp.known), None)
            if hit:
                if (self._lex_real(hit) is not None if LEXSUB else self._lex_ok(hit)) and (self._lex_best(hit) if ECHOBEST else self._lex_ref(hit)) and rng.random() < sig(hp.fw.B(hit)): cands.append(hit)
                break
        if ECHONEW and getattr(self, "_just_bound", None) and self._just_bound not in cands:
            _jb = self._just_bound; self._just_bound = None
            if (self._lex_real(_jb) is not None if LEXSUB else self._lex_ok(_jb)): cands.insert(0, _jb)
        ov = self._hippo_obj()
        if ov is not None:
            u, pr = hp.retrieve(ov)
            if u and u not in cands and (self._lex_real(u) is not None if LEXSUB else self._lex_ok(u)) and rng.random() < pr:
                cands.append(u); self.recalled = u
        p = self.attend if (self.attend in W.sig and self.attend in self.people) else None
        if p is None and PBIND and self.focus is None:
            p = next((q for q in self.people if q in W.sig and q != "tv"), None)
        if p is not None:
            u, pr = hp.retrieve(W.sig[p])
            if u and u not in cands and (self._lex_real(u) is not None if LEXSUB else self._lex_ok(u)) and rng.random() < pr:
                cands.append(u)
        if not cands:
            return None
        k = getattr(L, "maxwords", None) or 3
        toks = []
        if AMPRIOR and MOUTH and L.motor is not None:
            for t in encode("".join(cands[:k])): L.motor.note(t)
        for t in (sum((self._lex_real(c) for c in cands[:k]), []) if LEXSUB else encode("".join(cands[:k]))):
            if MOUTH and L.motor is not None and not AMPRIOR: L.motor.note(t)
            toks.append(t)
        return toks + [EOU]

    def _lex_plan(self):
        L, rng, W = self.L, self.rng, self.L.world
        from .fastword import PA_TAU, PA_S
        hp = L.hippo; cands = []
        ov = self._hippo_obj()
        if ov is not None:
            u, pr = hp.retrieve(ov)
            if u and rng.random() < pr:
                cands.append(u); self.recalled = u
        p = self.attend if (self.attend in W.sig and self.attend in self.people) else None
        if p is not None:
            u, pr = hp.retrieve(W.sig[p])
            if u and u not in cands and rng.random() < pr:
                cands.append(u)
        for w in reversed(getattr(self, "lh_seq", [])):
            hit = next((w[:k] for k in range(min(len(w), 5), 0, -1) if w[:k] in hp.known), None)
            if hit and hit not in cands:
                m = hp.fw.B(hit)
                if np.isfinite(m) and rng.random() < 1.0 / (1.0 + np.exp(-(m - PA_TAU) / PA_S)):
                    cands.append(hit)
                break
        if not cands:
            return None
        k = getattr(L, "maxwords", None) or 3
        out = []
        for t in encode("".join(cands[:k])):
            if MOUTH and L.motor is not None:
                L.motor.note(t)
                if not L.motor.ok[t]:
                    if t < T_JUNG: t = 11
                    elif T_JONG <= t < T_SP: continue
            out.append(t)
        return out + [EOU]

    def babble(self):
        L = self.L
        s = self.state(act=self.my_want())
        saved_buf, self.recalled = None, None
        mean_open = True
        if HNMEAN and self.focus is not None and self._hippo_obj() is not None:
            if getattr(L, "hn_n", 0) == 0 and getattr(L, "hn_g", 0.0) == 0.0:
                L.hn_g = HN_G0
                if AUDMOTOR: L.hn_g = 0.13 * float(np.exp(0.17 * (L.age_m - 12.0)))
            mean_open = self.rng.random() < L.hn_g
            if not mean_open:
                W_ = L.world; f_ = self.focus
                fv = W_.touch_sig[f_] if (self.touching == f_ and f_ in W_.touch_sig) else W_.sig[f_]
                s = s.copy(); s[15:15 + P] = s[15:15 + P] - fv
                if MULTI: s[OA0:OA0 + P] = 0.0; s[OB0:OB0 + P] = 0.0
                if NOVEL: s[NOV] = 0.0
        _IMI = IMIT and L.imit is not None
        if HIPPO and _IMI and mean_open:
            u, pr = L.hippo.retrieve(self._hippo_obj())
            if u and self.rng.random() < pr:
                saved_buf = L.imit.buf; L.imit.buf = [tuple(encode(u)) + (EOU,)]; self.recalled = u
                L.hippo_n = getattr(L, "hippo_n", 0) + 1
        mixf = L.imit.mix if _IMI else None
        if HNONLY and getattr(L, "hn_n", 0) == 0 and getattr(L, "hn_g", 0.0) == 0.0:
            L.hn_g = HN_G0
        if HNMEAN and _IMI and self.recalled is not None:
            mixf = lambda pr, out, hh: L.imit.mix(pr, out, hh, only=0.999999)
        elif HNONLY and _IMI and self.recalled is not None:
            _go = 0.999999 if self.rng.random() < L.hn_g else 0.0
            mixf = lambda pr, out, hh, _go=_go: L.imit.mix(pr, out, hh, only=_go)
        elif HN and _IMI and self.recalled is not None and getattr(L, "hn_g", 0.0) > 0:
            mixf = lambda pr, out, hh: L.imit.mix(pr, out, hh, L.hn_g)
        plan = (self._lex_plan2(mean_open if (HNMEAN and self.focus is not None and self._hippo_obj() is not None) else (self.rng.random() < getattr(L, "hn_g", 0.0))) if LEXV == "2" else self._lex_plan()) if (LEXOUT and HIPPO) else None
        if plan is None and LEXOUT and BABBLE:
            plan = self._motor_babble()
        if plan is not None:
            toks = plan; h, pv = L.h, L.last_tok
            for t in toks:
                h, _ = L.brain.step(h, pv, s, L.mask); pv = t
        else:
            toks, h = L.brain.sample(L.h, L.last_tok, s, L.mask, L.allowed_raw if MOUTH else L.allowed, L.temp,
                                     (min(L.maxlen, LEX_SHORT) if LEXOUT else L.maxlen), self.rng,
                                     getattr(L, "maxwords", None), mixf, L.motor if MOUTH else None)
        if WCAPSEG and getattr(L, "maxwords", None) is not None and HIPPO:
            _t = decode(toks); _segs = [x for x in L.hippo.seg.segs(_t, learn=False, known=L.hippo.known) if x]
            if len(_segs) > L.maxwords:
                _keep = "".join(_segs[:L.maxwords]); _end = next((c for c in reversed(_t) if c in ".?!~"), "")
                toks = list(encode(_keep + _end))
                if not toks or toks[-1] != EOU: toks = toks + [EOU]
        if saved_buf is not None:
            L.imit.buf = saved_buf
        if _IMI:
            L.imit.end_utt(False)
        a = len(self.nxt)
        for t in toks:
            self.prev.append(L.last_tok); self.nxt.append(t); self.S.append(s)
            self.w.append(0.0); self.is_heard.append(False); L.last_tok = t
        L.h = h
        self.own.append([a, len(self.nxt), len(self.decs) - 1 if self.decs else None, 0.0])
        utt = decode(toks)
        if not plain(utt):
            utt = "…"
        if HN and self.recalled is not None:
            u = plain(self.recalled).replace(" ", "")
            if u and any(w == u or w.startswith(u) or (len(w) >= 2 and u.startswith(w)) for w in (plain(c) for c in utt.split())):
                L.hn_g = getattr(L, "hn_g", 0.0) + (HN_ETA if (HNONLY or HNMEAN) else HIPPO_ETA) * (1.0 - getattr(L, "hn_g", 0.0)); L.hn_n = getattr(L, "hn_n", 0) + 1
        self.said.append(utt)
        if self.index:
            for ch in utt.split():
                w = plain(ch)
                if w and w != "…":
                    e = L.said.setdefault(w, [L.day, 0]); e[1] += 1
                    imi = (IMIT or HIPPO) and any(w == x or (len(x) >= 2 and (x in w or w in x)) for x in getattr(self, "lh_words", ()))
                    if (IMIT or HIPPO) and not imi:
                        e = L.__dict__.setdefault("said_sp", {}).setdefault(w, [L.day, 0]); e[1] += 1
                    if HIPPO and not imi and self.focus is not None:
                        nm = SPOKEN.get(self.focus, str(self.focus).replace("x:", "")).replace(" ", "")
                        if nm and (w == nm or w.startswith(nm) or (len(w) >= 2 and nm.startswith(w))):
                            e = L.__dict__.setdefault("said_ctx", {}).setdefault(nm, [L.day, 0]); e[1] += 1
                        elif TALKOUT > 1 or os.environ.get("SIWON_LOGOUT") == "1":
                            on = named(w, SEEABLE_BY_LEN)
                            if on and on != nm:
                                e = L.__dict__.setdefault("said_out", {}).setdefault(on, [L.day, 0]); e[1] += 1
        return toks, utt

    def laugh(self):
        L = self.L
        a = len(self.nxt)
        self._push(encode("까르르!" if L.age_m < 12 else "히히!") + [EOU],
                   self.state("self", L.fam.prosody("self", "play", self.rng)), False)
        self.own.append([a, len(self.nxt), None, 0.0])

    def cry(self):
        L = self.L
        self.me[2] = 1.0
        if os.environ.get("SIWON_EMP") == "learn":
            L.cry_assoc = getattr(L, "cry_assoc", 0.0) + 0.05 * (min(1.0, L._distress()) - getattr(L, "cry_assoc", 0.0))
        a = len(self.nxt)
        self._push(encode("응애!" if L.age_m < 6 else "으앙!") + [EOU],
                   self.state("self", L.fam.prosody("self", "cry", self.rng)), False)
        self.own.append([a, len(self.nxt), None, 0.0])
        self.crying = True


class Life:
    VERSION = "0.2"

    @classmethod
    def new(cls, save_dir="save", family=None, birth=None, genome_seed=1, life_seed=1, brain_size=176, sex=None,
            daycare_from=13, grandma_weekday=2, real_speech=None):
        L = cls()
        L.dir = save_dir
        fam = family or DEFAULT_FAMILY
        L.cfg = {"family": fam, "name": fam["이름"], "birth": birth or dt.date.today().isoformat(),
                 "genome_seed": genome_seed, "life_seed": life_seed, "daycare_from": daycare_from,
                 "grandma_weekday": grandma_weekday, "real_speech": real_speech, "talk_bonus": 1.0,
                 "sense": os.environ.get("SIWON_SENSE", "0"),
                 "objseed": int(os.environ.get("SIWON_OBJSEED", "0")) or None, "P": P, "H": H_REGION, "novel": NOVEL, "multi": MULTI, "snov": SNOV, "rate": VCH, "visdelta": VISDELTA, "vplay": VPLAY, "resp": RESP_P, "gaze": GAZE, "namefirst": NAMEFIRST, "joint": JOINT, "cats": os.environ.get("SIWON_CATS") == "1", "awc": AWC_BEAT > 0, "aud": os.environ.get("SIWON_AUD") == "1", "nosp": NOSP, "syl": SYL, "sharp": os.environ.get("SIWON_SHARP") == "1", "trace": TRACE, "talk": TALK, "react": REACT, "follow": FOLLOW, "oldreplay": OLDREPLAY, **({"cont": True} if CONT else {}), **({"imit": True} if IMIT else {}), **({"hippo": True} if HIPPO else {}), **({"bigw": True} if BIGW else {}), **({"cls": True} if CLS else {}), **({"talkout": TALKOUT} if TALKOUT > 1 else {}), **({"labelresp": True} if LABELRESP else {}), **({"mouth": True} if MOUTH else {}), **({"hn": True} if HN else {}), **({"f32": True} if os.environ.get("SIWON_F32") == "1" else {})}
        L.genome = make_genome(genome_seed, fam["mom"]["기질"], fam["dad"]["기질"], brain_size, sex)
        if os.environ.get("SIWON_BRAIN") == "region":
            brain_size = H_REGION
            L.brain = RegionalBrain(H_REGION, 24, DS, KC, genome_seed + 1000)
        else:
            L.brain = Brain(brain_size, 24, DS, KC, genome_seed + 1000)
        if os.environ.get("SIWON_F32") == "1":
            L.brain.to32()
        L.memory = Memory()
        L.rng = np.random.default_rng(life_seed)
        L.day, L.h, L.last_tok, L.v_last, L.v_ema = 0, np.zeros(brain_size), EOU, 0.0, 0.0
        L.body = dict({k: 0.0 for k in NEEDS}, hunger=0.3, fatigue=0.2, stress=0.1, sleep_debt=0.0, social=0.0, asleep=False, sleepy=False,
                      val=0.0, aro=0.2)
        L.heard, L.said, L.vocab, L.diary, L.probes, L.miles = {}, {}, {}, [], [], []
        L.sur_ema, L.word_news, L.done, L.lp, L.recent, L.bumps = None, Counter(), set(), {}, [], []
        L.choices = Counter()
        L.met, L.jokes, L.td_mad = Counter(), {}, 0.05
        L.epi = Episodic() if os.environ.get("SIWON_EPI") == "1" else None
        L.wepi = WordEpisodic() if WEPI else None
        L.said_sp = {}
        L.hippo = Hippo(P) if HIPPO else None; L.said_ctx = {}
        L.imit = None
        L._setup(None, None)
        return L

    def _setup(self, world_state, fam_state):
        self.world = World(self.cfg)
        self.fam = Family(self.cfg["family"])
        if world_state:
            self.world.load_dict(world_state); self.fam.load_dict(fam_state)
        g = self.genome
        self.sp = Speech(self.cfg["name"], g["외모"]["닮은사람"], g["성별"])
        self.real_note = ""
        rs = os.environ.get("SIWON_REALSPEECH") or self.cfg.get("real_speech")
        if rs and os.path.exists(rs):
            try:
                n = self.sp.load_real(rs)
                self.real_note = f"진짜 부모 말 자료 {n}문장을 읽었습니다."
            except Exception as e:
                self.real_note = f"진짜 부모 말 자료를 읽지 못했습니다({type(e).__name__}). 내장 문장을 씁니다."
        t = g["기질"]
        self.temp = 0.8 + 0.4 * t["호기심"]
        self.wd = {"hunger": 1.5, "thirst": 1.0, "fatigue": 0.4, "discomfort": 1.0, "pain": 2.5,
                   "lonely": 1.2 * (0.5 + t["사교성"]), "boredom": 0.7 * (0.5 + t["호기심"])}
        self.chat_rng, self.chat_h, self.last_reply, self.last_recall = np.random.default_rng(), None, "", None
        self.sick = False
        r = np.random.default_rng(4242)
        self.xsig = {v: (lambda x: x / np.linalg.norm(x))(r.normal(size=P)) for v in SILLY + ["거울 속 아이", "내 손", "다른 아기 손"]}
        if not hasattr(self, "fm"):
            self.fm = ForwardModel(P)
        if not hasattr(self, "corr_n"):
            self.corr_n, self.selfc, self.otherc = Counter(), {}, {}
        self._refresh()

    def now(self):
        return self.day + getattr(self, "tick_now", 0) / 48.0

    def _refresh(self):
        self.age_m = self.day / 30.44
        self.mask = (self.brain.maturity(self.genome, self.age_m) if hasattr(self.brain, "maturity")
                     else active_mask(self.genome, self.age_m))
        self.allowed, self.maxlen = can_say(self.genome, self.age_m)
        if MOUTH:
            if getattr(self, "motor", None) is None:
                self.motor = Motor(getattr(self, "said", None))
            a = self.allowed.copy(); a[:T_JUNG] = True; a[T_JONG:T_JONG + 27] = True
            self.motor.update(self.age_m)
            self.allowed_raw = a; self.allowed = a & self.motor.ok
        self.maxwords = words_cap(self.genome, self.age_m) if os.environ.get("SIWON_WORDCAP") == "1" else None

    def can(self, skill):
        return can_do(self.genome, self.age_m, skill)

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        st = {"version": self.VERSION, "cfg": self.cfg, "genome": self.genome, "brain": self.brain.to_dict(),
              "memory": self.memory.to_dict(), "rng": self.rng.bit_generator.state, "world": self.world.to_dict(),
              "fam": self.fam.to_dict()}
        for k in ("day", "h", "last_tok", "v_last", "v_ema", "body", "heard", "said", "vocab", "diary", "probes", "miles",
                  "sur_ema", "done", "lp", "recent", "bumps"):
            st[k] = getattr(self, k)
        st["word_news"], st["choices"] = dict(self.word_news), dict(self.choices)
        if SNOV:
            st["heard_pre"] = getattr(self, "heard_pre", {})
        st["met"], st["jokes"], st["td_mad"] = dict(self.met), self.jokes, self.td_mad
        st["fm"] = self.fm.to_dict()
        if CURIO:
            st["curio"] = getattr(self, "curio", {})
            st["curio_p"] = getattr(self, "curio_p", 0.0)
        st["corr_n"], st["selfc"] = dict(self.corr_n), {k: list(v) for k, v in self.selfc.items()}
        st["otherc"] = {e: {k: list(v) for k, v in t.items()} for e, t in self.otherc.items()}
        if getattr(self, "epi", None) is not None:
            self.epi.cache = {}; self.epi.wcache = {}; st["epi"] = self.epi
        if getattr(self, "wepi", None) is not None:
            st["wepi"] = self.wepi
        if getattr(self, "imit", None) is not None:
            st["imit"] = self.imit; st["said_sp"] = getattr(self, "said_sp", {})
        if getattr(self, "motor", None) is not None:
            st["motor"] = self.motor
        if HN:
            st["hn_g"] = getattr(self, "hn_g", 0.0); st["hn_n"] = getattr(self, "hn_n", 0)
        if getattr(self, "hippo", None) is not None:
            st["hippo"] = self.hippo; st["said_ctx"] = getattr(self, "said_ctx", {}); st["hippo_n"] = getattr(self, "hippo_n", 0)
            st["said_sp"] = getattr(self, "said_sp", {}); st["cls_n"] = getattr(self, "cls_n", 0); st["said_out"] = getattr(self, "said_out", {})
        for _k in ("cb_k", "vowel_heard", "onset_heard", "am_vpd", "coda_heard"):
            if _k in self.__dict__: st[_k] = self.__dict__[_k]
        tmp = os.path.join(self.dir, "life.tmp")
        with gzip.open(tmp, "wb", compresslevel=1) as f:
            pickle.dump(st, f)
        os.replace(tmp, os.path.join(self.dir, "life.pkl.gz"))
        with open(os.path.join(self.dir, "일기.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(self._fmt(e) for e in self.diary))

    @classmethod
    def load(cls, save_dir="save"):
        with gzip.open(os.path.join(save_dir, "life.pkl.gz"), "rb") as f:
            st = pickle.load(f)
        L = cls(); L.dir = save_dir
        L.cfg, L.genome = st["cfg"], st["genome"]
        assert L.cfg.get("H", 240) == H_REGION or st["brain"].get("kind") != "region", f"언어 구역 크기가 다름: SIWON_LANGN을 맞춰야 함(뇌 {L.cfg.get('H')})"
        assert L.cfg.get("P", 16) == P, f"이 아이는 감각 칸 {L.cfg.get('P', 16)}개로 자랐음: SIWON_P={L.cfg.get('P', 16)}로 열어야 함"
        assert L.cfg.get("novel", False) == NOVEL, "이 아이는 '처음 본다' 신호 조건이 다름: SIWON_NOVEL을 맞춰야 함"
        assert L.cfg.get("multi", False) == MULTI, "이 아이는 '물건 따로 보기' 조건이 다름: SIWON_MULTI를 맞춰야 함"
        assert L.cfg.get("snov", False) == SNOV, "이 아이는 '처음 듣는다' 조건이 다름: SIWON_SNOV를 맞춰야 함"
        assert L.cfg.get("visdelta", False) == VISDELTA, "이 아이는 '바뀜 예측' 조건이 다름: SIWON_VISDELTA를 맞춰야 함"
        assert L.cfg.get("cats", False) == (os.environ.get("SIWON_CATS") == "1"), "이 아이는 '한 이름에 여러 물건' 조건이 다름: SIWON_CATS를 맞춰야 함"
        assert L.cfg.get("awc", False) == (AWC_BEAT > 0), "이 아이는 '어른 말의 양' 조건이 다름: SIWON_AWC를 맞춰야 함"
        assert L.cfg.get("aud", False) == (os.environ.get("SIWON_AUD") == "1"), "이 아이는 '청각 구역' 조건이 다름: SIWON_AUD를 맞춰야 함"
        assert L.cfg.get("nosp", False) == NOSP, "이 아이는 '띄어쓰기 없이 듣기' 조건이 다름: SIWON_NOSP를 맞춰야 함"
        assert L.cfg.get("syl", False) == SYL, "이 아이는 '음절 단위로 듣기' 조건이 다름: SIWON_SYL을 맞춰야 함"
        L.heard_pre = st.get("heard_pre", {})
        L.brain, L.memory = brain_from_dict(st["brain"]), Memory.from_dict(st["memory"])
        if os.environ.get("SIWON_F32") == "1":
            L.brain.to32()
        L.rng = np.random.default_rng(); L.rng.bit_generator.state = st["rng"]
        for k in ("day", "h", "last_tok", "v_last", "v_ema", "body", "heard", "said", "vocab", "diary", "probes", "miles",
                  "sur_ema", "done", "lp", "recent", "bumps"):
            setattr(L, k, st[k])
        L.word_news, L.choices = Counter(st["word_news"]), Counter(st["choices"])
        L.met, L.jokes, L.td_mad = Counter(st.get("met", {})), st.get("jokes", {}), st.get("td_mad", 0.05)
        L.fm = ForwardModel.from_dict(P, st["fm"]) if "fm" in st else ForwardModel(P)
        L.curio = st.get("curio", {})
        L.curio_p = st.get("curio_p", 0.0)
        L.corr_n, L.selfc = Counter(st.get("corr_n", {})), {k: list(v) for k, v in st.get("selfc", {}).items()}
        L.otherc = {e: {k: list(v) for k, v in t.items()} for e, t in st.get("otherc", {}).items()}
        L.epi = st.get("epi", Episodic() if os.environ.get("SIWON_EPI") == "1" else None)
        L.said_sp = st.get("said_sp", {})
        L.hippo = st.get("hippo") or (Hippo(P) if HIPPO else None)
        L.said_ctx = st.get("said_ctx", {}); L.hippo_n = st.get("hippo_n", 0); L.cls_n = st.get("cls_n", 0); L.said_out = st.get("said_out", {})
        for _k in ("cb_k", "vowel_heard", "onset_heard", "am_vpd", "coda_heard"):
            if _k in st: L.__dict__[_k] = st[_k]
        if os.environ.get("SIWON_CBK_INIT"): L.cb_k = float(os.environ["SIWON_CBK_INIT"])
        L.imit = st.get("imit") or (Copier(L.h.size, T_SP, EOU, 6e-4 * L.genome["뇌"]["학습속도"]) if IMIT else None)
        L.wepi = st.get("wepi") or (WordEpisodic() if WEPI else None)
        L.hn_g = st.get("hn_g", 0.0); L.hn_n = st.get("hn_n", 0)
        if MOUTH:
            L.motor = st.get("motor") or Motor(L.said); L._refresh()
        if os.environ.get("SIWON_SENSE_MORE") == "1" and L.cfg.get("sense") in (True, "1"):
            L.cfg = dict(L.cfg, sense="more")
        L._setup(st["world"], st["fam"])
        return L

    @classmethod
    def open(cls, save_dir="save", **kw):
        if os.path.exists(os.path.join(save_dir, "life.pkl.gz")):
            L = cls.load(save_dir)
            print(f"저장된 삶을 이어갑니다: {L.cfg['family']['성']}{L.cfg['name']}, 생후 {L.day}일")
        else:
            L = cls.new(save_dir, **kw)
            n = L.cfg["name"]
            print(f"{L.cfg['family']['성']}{n}{'이' if has_final(n) else ''}가 태어났습니다. ({L.cfg['birth']}, {L.genome['성별']})")
        if L.real_note:
            print(L.real_note)
        print()
        return L

    def _D(self):
        b = self.body
        return sum(self.wd[k] * b[k] * b[k] for k in NEEDS) + 0.6 * b["stress"] ** 2

    def _distress(self):
        b = self.body
        m = max(b["hunger"], 0.8 * b["thirst"], 0.8 * b["fatigue"], b["discomfort"], 1.2 * b["pain"], 0.85 * b["lonely"])
        dread = float(np.clip(0.3 * (self.v_ema - self.v_last), 0.0, 0.25))
        return m + 0.3 * b["stress"] + dread

    def _cry_thr(self):
        return 0.8 - 0.25 * self.genome["기질"]["예민함"] + min(0.12, 0.006 * self.age_m)

    def _advance_body(self, c, tick):
        B, G, am, rng, t = self.body, self.genome, self.age_m, self.rng, c["t"]
        night, debt = c["dark"], B["sleep_debt"]
        hr = (0.16 - 0.08 * min(1, am / 12)) * G["몸"]["대사"]
        if B["asleep"]:
            hr *= 0.6 if am < 4 else 0.25
        B["hunger"] = min(1.0, B["hunger"] + hr)
        if am >= 6 and not B["asleep"]:
            B["thirst"] = min(1.0, B["thirst"] + 0.04)
        B["pain"] *= 0.85
        if t.get("teething") and rng.random() < 0.06:
            B["pain"] = max(B["pain"], 0.45)
        if t.get("sick"):
            B["discomfort"] = min(1.0, B["discomfort"] + 0.03)
            if rng.random() < 0.05:
                B["pain"] = max(B["pain"], 0.3)
        if am < 30 and rng.random() < 0.10:
            B["discomfort"] = min(1.0, B["discomfort"] + 0.35)
        mx = max(B["hunger"], B["thirst"], B["discomfort"], B["pain"], B["lonely"])
        B["stress"] = float(np.clip(B["stress"] * (0.90 if B["asleep"] else 0.97) + 0.03 * max(0.0, mx - 0.5) + 0.006 * debt, 0, 1))
        urgent = max(B["hunger"], B["discomfort"], B["pain"]) > self._cry_thr()
        if B["asleep"]:
            B["fatigue"] = max(0.0, B["fatigue"] - 0.11)
            rested = B["fatigue"] <= (0.05 if night else 0.3)
            if urgent or (rested and (not night or am < 3)) or (tick == 13 and B["fatigue"] < 0.4):
                B["asleep"] = False
        else:
            ar = (0.21 - 0.15 * min(1, am / 12)) * G["몸"]["잠"] * (1 + 0.4 * debt)
            B["fatigue"] = min(1.0, B["fatigue"] + ar * (1.5 if night and am >= 3 else 1.0))
            if not urgent and ((B["sleepy"] and B["fatigue"] > 0.4) or B["fatigue"] > 0.88):
                B["asleep"] = True
            B["sleepy"] = False

    def live(self, days=30, verbose=1, save_every=10):
        for i in range(days):
            self._day()
            e = self.diary[-1]
            if verbose >= 2 or (verbose == 1 and (e["firsts"] or e["day"] % 7 == 0)):
                print(self._fmt(e, short=(verbose == 1)))
            if (i + 1) % save_every == 0:
                self.save()
        self.save()
        if verbose:
            print(f"— 저장됨: 생후 {self.day}일 ({self.age_m:.1f}개월) —")

    def _day(self):
        self._refresh()
        if HIPPO:
            self.hippo.refresh_known()
        if CURIO and getattr(self, "curio_today", None):
            ct = self.curio_today; self.curio_p = ct[0] / max(1, ct[1]); self.curio_today = [0, 0]
        buf = getattr(self, "day_buf", None)
        if os.environ.get("SIWON_REPLAY") == "1" and buf:
            rr = np.random.default_rng(int(self.cfg.get("life_seed", 0)) * 7919 + self.day)
            items = buf
            if OLDREPLAY:
                from .episodic import span_days
                ob = [x for x in getattr(self, "old_buf", []) if self.day - x[0] <= span_days(self.age_m)]
                k = min(len(buf) // 2, len(ob))
                old = [ob[i][1] for i in rr.choice(len(ob), size=k, replace=False)] if k else []
                items = [buf[i] for i in rr.permutation(len(buf))[:len(buf) - k]] + old
                f32 = lambda x: x.astype(np.float32) if isinstance(x, np.ndarray) and x.dtype == np.float64 else x
                pa = min(1.0, 300.0 / (max(1, len(buf)) * span_days(self.age_m)))
                ob += [(self.day, tuple(f32(z) for z in it)) for it in buf if rr.random() < pa]
                if len(ob) > 300:
                    ob = [ob[i] for i in sorted(rr.choice(len(ob), size=300, replace=False))]
                self.old_buf = ob
            for i in rr.permutation(len(items)):
                h0, prev, nxt, S, w, lr = items[i][:6]
                vi = items[i][6] if len(items[i]) > 6 else None
                if CLS and HIPPO and MULTI and len(S) and np.asarray(w).max() > 0:
                    ov = np.asarray(S[0][OA0:OA0 + P], float)
                    if np.any(ov):
                        u, pr = self.hippo.retrieve(ov)
                        if u and rr.random() < pr:
                            tk = encode(u) + [EOU]; n = len(tk)
                            prev = np.array([EOU] + tk[:-1]); nxt = np.array(tk); S = np.array([S[0]] * n); w = np.ones(n)
                            vi = None if vi is None else np.array([vi[0]] * n); h0 = np.zeros_like(h0)
                            self.cls_n = getattr(self, "cls_n", 0) + 1
                self.brain.train(h0, prev, nxt, S, w, self.mask, lr, acts=(), vis=vi)
        self.day_buf = []
        W = self.world
        W.plan_day(self.day, self.age_m, self.rng)
        self.sick = bool(W.today.get("sick"))
        self.today = {"cries": 0, "awake": 0, "sleep": 0, "utts": [], "words": Counter(), "firsts": [],
                      "sur": [], "events": list(W.today["notes"]), "tokens": 0, "acts": Counter(), "explored": Counter(),
                      "nos": 0, "rew": [], "val": [], "emo": Counter(), "kn": Counter(), "kw": Counter()}
        self.cands, self.chat_h = [], None
        for sk in MOTOR:
            if self.can(sk):
                self._milestone("m:" + sk, f"{sk} 시작")
        for tick in range(48):
            self._tick(tick)
        self._night()
        T, d = self.today, W.today
        u = T["utts"]
        idx = sorted(set(np.linspace(0, len(u) - 1, min(6, len(u))).astype(int).tolist())) if u else []
        fam = self.fam.P
        self.diary.append({"day": self.day, "date": d["date"], "dow": d["dow"], "age_m": round(self.age_m, 1),
                           "awake_h": T["awake"] / 2, "sleep_h": T["sleep"] / 2, "cries": T["cries"], "events": T["events"],
                           "utts": [u[i] for i in idx], "n_utts": len(u), "words": dict(T["words"]), "firsts": T["firsts"],
                           "tokens": T["tokens"], "acts": dict(T["acts"]), "explored": dict(T["explored"].most_common(3)),
                           "nos": T["nos"], "stress": round(self.body["stress"], 2), "debt": round(self.body["sleep_debt"], 2),
                           "mom": (round(fam["mom"].fatigue, 2), round(fam["mom"].stress, 2)),
                           "dad": (round(fam["dad"].fatigue, 2), round(fam["dad"].stress, 2)),
                           "surprise": float(np.mean(T["sur"])) if T["sur"] else None,
                           "reward": float(np.mean(T["rew"])) if T["rew"] else 0.0,
                           "value": float(np.mean(T["val"])) if T["val"] else 0.0, "emo": dict(T["emo"]),
                           "kn": dict(T["kn"]), "kw": dict(T["kw"]), "rel": round(getattr(self, "rel", 0.0), 3),
                           "cry_test": self.cry_test(),
                           "contingency": {k: round(v, 3) for k, v in self.fm.C.items()},
                           "corr": dict(self.corr_n), "selfc": {k: list(v) for k, v in self.selfc.items()},
                           "otherc": {e: {k: list(v) for k, v in t.items()} for e, t in self.otherc.items()},
                           "assoc": {"낯섦": round(getattr(self, "w_unf", 0.0), 4),
                                     "의사": round(getattr(self, "w_id", {}).get("doctor", 0.0), 4),
                                     "친척 어른": round(getattr(self, "w_id", {}).get("other", 0.0), 4),
                                     "기준": round(-1.5 * getattr(self, "r_mad", 0.02), 4)}})
        if self.day % 7 == 0:
            self.probes.append(self.probe())
        self.day += 1
        self._refresh()

    def _milestone(self, key, text):
        if key in self.done:
            return
        self.done.add(key); self.miles.append((self.day, text)); self.today["firsts"].append(text)

    def _tick(self, tick):
        c = self.world.context(tick); B, rng, T, fam = self.body, self.rng, self.today, self.fam
        self.tick_now = tick
        self._advance_body(c, tick)
        if HIPPO:
            self.hippo.start_tick(self.body["asleep"])
        if B["asleep"]:
            self.h = np.zeros_like(self.h); self.last_tok, self.v_last = EOU, 0.0
            T["sleep"] += 1
            if B["hunger"] < 0.6 and B["pain"] < 0.2 and rng.random() < 0.08 * max(0.0, 1.0 - self.age_m / 4):
                T["emo"]["잠결 미소"] += 1
                self._milestone("e:sleep_smile", "잠결에 배냇짓 미소를 지음")
                if "mom" in c["people"] and not c["parents_asleep"] and rng.random() < 0.3:
                    fam.P["mom"].joy = min(1.0, fam.P["mom"].joy + 0.05)
            return
        T["awake"] += 1
        away = False
        if (os.environ.get("SIWON_AWAY", "1") == "1" and c.get("place") == "home" and "mom" in c["people"]
                and not c["parents_asleep"] and not c.get("event") and rng.random() < AWAY_P):
            c = dict(c); c["people"] = [p for p in c["people"] if p != "mom"]; away = True
            T["emo"]["엄마가 잠깐 다른 방에"] += 1
        st = Stream(self, c)
        if (os.environ.get("SIWON_MIRROR", "1") == "1" and c.get("place") == "home" and not c["parents_asleep"]
                and rng.random() < MIRROR_P):
            st.mirror = True; st.percept = st.percept + 0.7 * self.xsig["거울 속 아이"]
            T["emo"]["거울 앞"] += 1
        d0 = self._D()
        adults = [p for p in c["people"] if p in CARERS and not (c["parents_asleep"] and p in ("mom", "dad"))]
        crying = self._distress() > self._cry_thr()
        rec = getattr(self, "cry_rec", None)
        if rec and rec[0] and os.environ.get("SIWON_TRANSFER") == "1":
            for k in (rec[1] or {"rest"}):
                v = self.selfc.setdefault(k, [0, 0]); v[0] += int(crying); v[1] += 1
        if crying:
            st.cry(); T["cries"] += 1; B["stress"] = min(1.0, B["stress"] + 0.02)
            for p in c["people"]:
                if p in fam.P:
                    fam.P[p].cries_heard += 1
        cg = None
        if adults:
            wts = np.array([{"mom": .6, "dad": .5, "grandma": .5, "teacher": 1.0}[a] for a in adults])
            cg = adults[int(rng.choice(len(adults), p=wts / wts.sum()))]
        elif crying and away:
            cg = "mom"; st.hear("mom", "엄마 여기 있어. 왔어, 왔어.", "soothe"); st.label.append("엄마가 자리를 비우자 울어서 엄마가 돌아옴")
        elif crying and rng.random() < 0.75:
            cg = "mom" if rng.random() < 0.65 else "dad"
            fam.P[cg].night_wakes += 1
            st.label.append("밤중에 깨서 울자 " + SELF_TERM[cg] + "가 옴")
            self._say(st, cg, "night")
        st.cg = cg
        prev = getattr(self, "prev_people", set())
        st.arrived = set(c["people"]) - prev
        for p in c["people"]:
            self.met[p] += 1
        mine, _ = self._mine()
        if mine and mine in prev and mine not in c["people"]:
            self._separation(st, mine)
        self.prev_people = set(c["people"])
        if crying and cg and rng.random() < 0.25 * fam.P[cg].talk():
            if B["lonely"] >= max(B[k] for k in NEEDS[:5]) and B["lonely"] > 0.3:
                self._say(st, cg, "label_sad")
        ag = []
        if cg:
            if c["event"]:
                ag += self._event_moves(st, c, cg)
            wait = 1.0 - 0.7 * min(1.0, self.age_m / 18)
            if crying or (max(B[k] for k in NEEDS[:6]) > 0.5 and rng.random() < 0.6 * fam.P[cg].attune() * wait):
                ag += self._care_moves(st, cg)
            if c["routine"]:
                ag += self._routine_moves(st, c, cg)
            elif not c["event"] and not ag:
                ag += self._free_moves(st, c, cg)
        else:
            st.label.append("혼자 깨어 있음")
        if ("mom" in c["people"] and not c["parents_asleep"] and os.environ.get("SIWON_HURT", "1") == "1"
                and rng.random() < HURT_P):
            def hurt(st_):
                st_.hear("mom", self.sp.say("hurt", self.age_m, rng, "mom"), "alarm")
                st_.face[:] = 0.0; st_.face[2] = 1.0; st_.pain = PAIN_BEATS; st_.pain_thanked = False; st_.label.append("엄마가 아파함")
                self._contagion(st_, "mom", "alarm")
                self.today["emo"]["엄마가 아파함"] += 1
            ag.insert(min(1, len(ag)), hurt)
        st.agenda = ag
        st.attend = cg if ag else None
        soc, cur = 0.5 + self.genome["기질"]["사교성"], 0.5 + self.genome["기질"]["호기심"]
        for _ in range(BEATS):
            if st.agenda:
                st.attend = cg
                st.agenda.pop(0)(st)
            elif st.attend and rng.random() < 0.5:
                st.attend = None
            if "kid" in st.people:
                self._kids(st)
            if getattr(st, "pain", 0) > 0:
                st.moaned = True
                st.hear("mom", self.sp.say("hurt_moan", self.age_m, rng, "mom"), "cry", to_baby=False, act=None)
                st.face[2] = 1.0
                self._contagion(st, "mom", "cry")
                st.pain -= 1
            n0 = len(st.heard)
            st.cds_n = 0
            if TRACE:
                st.trail = []
            self._baby_beat(st)
            if AWC_BEAT:
                self._fill_talk(st, n0)
            if TALK:
                self._fill_cds(st)
            if st.attend or st.fl["held"]:
                who = st.attend if st.attend else st.cg
                B["lonely"] = max(0.0, B["lonely"] - 0.06 * (0.6 + 0.4 * self._bond(who)))
            else:
                B["lonely"] = min(1.0, B["lonely"] + 0.018 * soc)
            B["boredom"] = min(1.0, B["boredom"] + 0.02 * cur)
            B["social"] *= 0.8
        self.cry_rec = (crying, set(st.done_to_me))
        self._finish_tick(st, d0)

    def _finish_tick(self, st, d0):
        st._close()
        if not st.nxt:
            return
        G, T, decs = self.genome, self.today, st.decs
        v_end = self.brain.value(self.h, st.state())
        ret = v_end
        for i in range(len(decs) - 1, -1, -1):
            d = decs[i]
            nxtV = decs[i + 1]["V"] if i + 1 < len(decs) else v_end
            ret = d["r"] + GAMMA * ((1 - LAMBDA) * nxtV + LAMBDA * ret)
            d["G"], d["A"] = ret, float(np.clip(ret - d["V"], -2.0, 3.0))
        for d in decs:
            T["rew"].append(d["r"]); T["val"].append(d["V"])
            if getattr(self, "epi", None) is not None:
                self.epi.add(d["key"], d["s"], d["G"], self.now(), self.age_m)
        w = np.array(st.w)
        for a, b, di, ok in st.own:
            if di is not None and ok:
                w[a:b] = float(np.clip(decs[di]["A"], 0.0, 2.0)) * ok
        prev, nxt, S = np.array(st.prev), np.array(st.nxt), np.array(st.S)
        lr = 6e-4 * G["뇌"]["학습속도"] * (1 - 0.4 * self.body["sleep_debt"])
        vis = st.vis_targets() if "Wvis" in self.brain.p else None
        if os.environ.get("SIWON_EVENTLR") == "1" and len(st.segs) > 1:
            nll = np.zeros(len(nxt)); bnd = [i for i, _ in st.segs] + [len(nxt)]
            if bnd[0] > 0:
                bnd = [0] + bnd; segs = [(0, st.h0)] + list(st.segs)
            else:
                segs = list(st.segs)
            cm = getattr(st, "cur_marks", []) if CURIO else []
            if CURIO:
                pp = getattr(self, "curio_p", 0.0); lo_f = 1.0 / (1.0 + (CUR_RATIO - 1.0) * pp); hi_f = CUR_RATIO * lo_f
                self.__dict__.setdefault("curio_today", [0, 0])
            for k, (i, hk) in enumerate(segs):
                j = bnd[k + 1]
                if j <= i:
                    continue
                lr_k = lr
                if CURIO:
                    c = 0.0
                    for t0, ent, cv in cm:
                        if t0 <= i: c = cv
                    hi = c >= 0.5; lr_k = lr * (hi_f if hi else lo_f)
                    self.curio_today[0] += int(hi); self.curio_today[1] += 1
                sub = [dict(d, t=max(d["t"], 0) - i) for d in decs if i <= max(d["t"], 0) < j]
                vk = None if vis is None else vis[i:j]
                nl, _ = self.brain.train(hk, prev[i:j], nxt[i:j], S[i:j], w[i:j], self.mask, lr_k, acts=sub, vis=vk)
                nll[i:j] = nl
                if os.environ.get("SIWON_REPLAY") == "1":
                    self.day_buf = getattr(self, "day_buf", []) + [(np.array(hk, copy=True), prev[i:j], nxt[i:j], S[i:j], w[i:j].copy(), lr_k, vk)]
        else:
            nll, _ = self.brain.train(st.h0, prev, nxt, S, w, self.mask, lr, acts=decs, vis=vis)
            if os.environ.get("SIWON_REPLAY") == "1":
                self.day_buf = getattr(self, "day_buf", []) + [(np.array(st.h0, copy=True), prev, nxt, S, w.copy(), lr, vis)]
        hm = np.array(st.is_heard)
        if CURIO:
            self._curio_note(st, nll, hm, nxt)
        z = 1.0
        if hm.any():
            sur = float(nll[hm].mean()); T["sur"].append(sur)
            self.sur_ema = sur if self.sur_ema is None else 0.98 * self.sur_ema + 0.02 * sur
            z = sur / (self.sur_ema + 1e-9)
        t = G["기질"]
        rsum = sum(abs(d["r"]) for d in decs)
        sal = 1.2 * max(0.0, z - 1.0) * (0.5 + t["호기심"]) + abs(self._D() - d0) * (0.5 + t["예민함"]) + 0.5 * rsum
        heard = st.heard[0][1] if st.heard else ""
        summary = f"{PLACE_KO[st.place]}에서 {', '.join(dict.fromkeys(st.label)) or '놀았음'}."
        if heard:
            summary += f" 들은 말: “{heard}”"
        if st.said:
            summary += f" 내 소리: “{st.said[0]}”"
        T["tokens"] += len(nxt)
        self.cands.append((sal + (2.0 if st.landmark else 0.0), summary, prev, nxt, S, w, st.landmark))

    def _night(self):
        B, T, W = self.body, self.today, self.world
        self.cands.sort(key=lambda x: -x[0])
        keep = [c for c in self.cands if c[6]] + [c for c in self.cands if not c[6]][:3]
        for sal, summary, prev, nxt, S, w, lm in keep:
            self.memory.store(self.day, self.age_m, summary, prev, nxt, S, w, max(sal, 0.05), lm)
        self.memory.decay(self.day)
        target = 16.0 - 4.5 * min(1.0, self.age_m / 24)
        short = max(0.0, (target - T["sleep"] / 2) / target)
        B["sleep_debt"] = float(np.clip(0.8 * B["sleep_debt"] + 0.6 * short, 0, 1))
        needs = np.array([B[k] for k in NEEDS[:5]])
        lr = 3e-4 * self.genome["뇌"]["학습속도"]
        for e in self.memory.pick(self.rng, int(round(6 * (1 - 0.5 * B["sleep_debt"])))):
            S = e["S"].astype(float); S[:, REC] = 1.0
            _, Pm = self.brain.train(np.zeros_like(self.h), e["prev"].astype(int), e["nxt"].astype(int), S,
                                     e["w"].astype(float), self.mask, lr)
            self.memory.reconsolidate(e, Pm, needs, self.rng)
        t = W.today
        self.fam.P["dad"].end_day(self.rng, t["work"], self.sick)
        self.fam.P["mom"].end_day(self.rng, t["work"] and W.ever_dc, self.sick)
        self.fam.P["grandma"].end_day(self.rng, True, False)
        self.fam.P["teacher"].end_day(self.rng, t["work"], False)
        for o in W.likes:
            W.likes[o] *= 0.985
        W.fresh = {o: 0.7 * v for o, v in W.fresh.items()}
        self.jokes = {k: 0.8 * v for k, v in self.jokes.items() if v > 0.05}
        self.recent = self.recent[-3000:]

    def _feat(self, sig, kind):
        f = np.zeros(KC)
        if sig is not None:
            f[:P] = sig
        f[P + kind] = 1.0
        return f

    def _candidates(self, st):
        W = self.world
        out = [("rest", None, self._feat(None, 0)), ("vocal", None, self._feat(None, 1))]
        out += [("person", p, self._feat(W.sig[p], 2)) for p in st.people if p != "tv"]
        out += [("object", o, self._feat(W.sig[o], 3)) for o in st.reach]
        if self.can("가리키기"):
            out += [("point", o, self._feat(W.sig[o], 4)) for o in st.far]
        near = [p for p in st.people if p != "tv"]
        if near and smile_cap(self.genome, self.age_m) > 0.5:
            p = st.attend if st.attend in near else near[int(self.rng.integers(len(near)))]
            out.append(("smile", p, self._feat(W.sig[p], 5)))
        sv = self._sillies()
        if sv:
            v = sv[int(self.rng.integers(len(sv)))]
            out.append(("silly", v, self._feat(self.xsig[v], 6)))
        if near and self.can("쥐기") and self.can("앉기") and st.focus in st.reach:
            out.append(("show", st.focus, self._feat(W.sig[st.focus], 7)))
        if st.attend in near:
            out.append(("away", st.attend, self._feat(W.sig[st.attend], 8)))
        out.append(("touch_self", None, self._feat(None, 9)))
        if near and os.environ.get("SIWON_COMFORT") == "1":
            p = st.attend if st.attend in near else near[int(self.rng.integers(len(near)))]
            if self.can("앉기"):
                out.append(("pat", p, self._feat(W.sig[p], 10)))
            if self.can("기기"):
                out.append(("hug", p, self._feat(W.sig[p], 11)))
            if self.can("가리키기") and st.reach:
                out.append(("give", p, self._feat(W.sig[p], 12)))
        if getattr(st, "mirror", False):
            out.append(("person", "mirror", self._feat(self.xsig["거울 속 아이"], 2)))
            if smile_cap(self.genome, self.age_m) > 0.5:
                out.append(("smile", "mirror", self._feat(self.xsig["거울 속 아이"], 5)))
        return out

    def _baby_beat(self, st):
        B, T, g = self.body, self.today, self.genome["기질"]
        cands = self._candidates(st)
        seen = 1 if (st.attend or st.fl["held"]) else 0
        if (os.environ.get("SIWON_COMFORT") == "1" and getattr(st, "pain", 0) > 0 and "mom" in st.people
                and self._cry_k("mom", "cry") > 0):
            st.goal = ("mom", "아파함", False)
        kind, tgt, _ = cands[st.decide(cands)]
        if CURIO:
            ent = tgt if (kind in ("object", "point", "show") and tgt in OBJ) else None
            st.__dict__.setdefault("cur_marks", []).append((len(st.nxt), ent, self._curio_r(ent) if ent else 0.0))
        main_n = st.ndec
        st.goal = None
        if getattr(st, "mirror", False):
            T["emo"]["거울 앞 고르기"] += 1
            T["emo"]["거울 앞: 거울 아이"] += tgt == "mirror"
            T["emo"]["거울 앞: 사람"] += tgt in self.fam.P
        T["acts"][kind] += 1
        st.last_act = (kind, tgt)
        if getattr(st, "pain", 0) > 0:
            T["emo"]["아픈 엄마 앞 기회"] += 1
            if tgt == "mom" and kind in ("person", "smile", "show", "pat", "hug", "give"):
                T["emo"]["아파하는 엄마에게 다가감"] += 1
                T["emo"]["아픈 엄마 위로 행동"] += kind in ("pat", "hug", "give")
                self._milestone("e:comfort", f"아파하는 엄마에게 처음 다가감({KIND_KO[kind]})")
                if not st.pain_thanked:
                    st.hear("mom", self.sp.say("comforted", self.age_m, self.rng, "mom"), "praise"); st.pain_thanked = True
                if os.environ.get("SIWON_WORLD", "A") == "A":
                    st.pain = 0; st.face[2] = 0.0
            elif kind == "away":
                T["emo"]["아픈 엄마 앞: 고개 돌림"] += 1
            elif kind in ("object", "silly", "point"):
                T["emo"]["아픈 엄마 앞: 딴짓"] += 1
        if any(p in self.fam.P for p in st.people):
            T["kn"][kind] += 1; T["kw"][kind] += seen; T["kn"]["*"] += 1; T["kw"]["*"] += seen
        st.pleasure -= EFFORT[kind] * (1 + 1.5 * B["fatigue"]) * (1.3 - 0.6 * g["활동성"])
        if kind == "vocal":
            self._vocal(st)
        elif kind == "person":
            self._engage(st, tgt)
        elif kind == "object":
            self._explore(st, tgt)
        elif kind == "point":
            self._point(st, tgt)
        elif kind == "smile":
            self._smile_at(st, tgt)
        elif kind == "silly":
            self._silly(st, tgt)
        elif kind == "show":
            self._show(st, tgt)
        elif kind == "away":
            self._away(st, tgt)
        elif kind == "touch_self":
            st.label.append("자기 몸을 만짐")
        elif kind in ("pat", "hug", "give"):
            self._comfort(st, kind, tgt)
        else:
            self._rest(st)
        self._see_effects(st, kind, tgt)
        rq = getattr(st, "request", None)
        if rq is not None and rq[2] < main_n:
            X, who, _ = rq; st.request = None
            if who in st.people:
                nmx = SPOKEN.get(X, X)
                if kind in ("object", "point", "show") and tgt == X:
                    T["emo"]["찾기 맞힘"] += 1
                    st.hear(who, f"그렇지! {nmx} 여기 있네.", "praise")
                elif kind in ("object", "point", "show") and tgt in OBJ:
                    T["emo"]["찾기 틀림"] += 1
                    st.hear(who, f"아니, 그건 {josa(SPOKEN.get(tgt, tgt), '이야/야')}. {josa(nmx, '은/는')} 여기 있어.", "cds"); st.look(X)
                else:
                    T["emo"]["찾기 안 함"] += 1
                    st.hear(who, f"{nmx} 여기 있네.", "cds"); st.look(X)
        if os.environ.get("SIWON_VOICE") == "1" and kind != "vocal":
            vc = cands[:2]
            for _ in range(VCH):
                if st.decide(vc) == 1:
                    T["emo"]["놀며 말하기"] += 1
                    st.pleasure -= EFFORT["vocal"] * (1 + 1.5 * B["fatigue"]) * (1.3 - 0.6 * g["활동성"])
                    self._vocal(st)
        st.z = 1.0
        if st.sur:
            sur = float(np.mean(st.sur)); st.sur = []
            st.z = sur / (self.sur_ema + 1e-9) if self.sur_ema else 1.0
            key = st.focus or ("말:" + (st.label[-1] if st.label else ""))
            ef, es = self.lp.get(key, (sur, sur))
            ef, es = 0.7 * ef + 0.3 * sur, 0.95 * es + 0.05 * sur
            self.lp[key] = (ef, es)
            B["boredom"] = max(0.0, B["boredom"] - (1.2 * max(0.0, es - ef) + 0.003))
        self._affect(st)

    def _listener(self, st):
        if st.attend:
            return st.attend
        if st.cg and self.rng.random() < 0.5 * self.fam.P[st.cg].talk():
            return st.cg
        return None

    def _vocal(self, st):
        cg = self._vocal_once(st)
        for _ in range(TALKOUT - 1):
            cg = self._vocal_once(st) or cg
        if os.environ.get("SIWON_TURNS") == "1" and cg is not None:
            g, B, n = self.genome["기질"], self.body, 1
            self.today["emo"]["대화 덩어리"] += 1
            while cg is not None and n < TURN_MAX:
                if st.decide([("rest", None, self._feat(None, 0)), ("vocal", None, self._feat(None, 1))]) != 1:
                    break
                st.pleasure -= EFFORT["vocal"] * (1 + 1.5 * B["fatigue"]) * (1.3 - 0.6 * g["활동성"])
                self.today["emo"]["덩어리 안 이어 말하기"] += 1
                cg = self._vocal_once(st); n += 1

    def _vocal_once(self, st):
        toks, utt = st.babble()
        T, B, rng, sp = self.today, self.body, self.rng, self.sp
        T["utts"].append(utt)
        W = self.world
        key = "소리:" + plain(utt)[:3]
        B["boredom"] = max(0.0, B["boredom"] - 0.08 / (1.0 + 0.3 * W.fresh.get(key, 0.0)))
        W.fresh[key] = W.fresh.get(key, 0.0) + 1.0
        syl = cv_syls(toks)
        if syl:
            self._milestone("cv", f"첫 자음 옹알이: “{utt}”")
            if any(x == y for x, y in zip(syl[:-1], syl[1:])):
                self._milestone("redup", f"같은 소리를 되풀이하는 옹알이: “{utt}”")
        target, st.pending = st.pending, None
        cg = self._listener(st)
        if cg is not None and RESP_P < 1.0 and rng.random() > RESP_P:
            cg = None
        if cg is None:
            return None
        st.attend = cg
        if rng.random() > np.clip((self.age_m - 4.0) / 3.0, 0, 1):
            if not self._fuss(st, cg) and rng.random() < 0.5:
                self._echo(st, utt, cg)
            return cg
        words = sp.recognize(utt, B["hunger"] > 0.35, "mom" in st.people)
        if os.environ.get("SIWON_REALWORD") == "1":
            words = words + [w for w in self._real_words(utt) if w not in words]
        for x in words:
            self._note_word(x, utt, st)
        if words:
            st.own[-1][3] = 1.0 / (1.0 + max(T["words"][w] for w in words) / 3.0)
        if len(words) >= 2:
            self._milestone("two", f"두 낱말을 이어 말함: “{utt}”")
        par, child = perspective(utt, sp.name)
        if child and any(w in REQ for w in words):
            self._milestone("req", f"자기 입장에서 처음 요청함: “{utt}”")
        if target is not None:
            if target in words:
                st.hear(cg, ["맞아, {}!", "{}! 잘했어!", "옳지, {}."][int(rng.integers(3))].format(target), "praise")
                self._news(target, cg)
            elif rng.random() < 0.6:
                st.hear(cg, f"{target}. {target}.", "cds")
        elif self.age_m >= 14 and child and any(w in REQ for w in words):
            self._news(words[0], cg)
            self._request(st, cg, words)
        elif self.age_m >= 14 and par and words:
            self._recast(st, cg, words)
        elif words:
            self._news(words[0], cg)
            self._respond_word(st, cg, words[0])
        elif (LABELRESP and FOLLOW and st.focus is not None and (st.focus in OBJ or str(st.focus).startswith("x:"))
              and st.focus in self.world.sig and rng.random() < FOLLOW):
            o = SPOKEN.get(st.focus, str(st.focus).replace("x:", ""))
            cand = getattr(self, "_cds_idx", (None, {}))[1].get(o) if FOLLOW else None
            st.hear(cg, cand[int(rng.integers(len(cand)))] if cand else f"{o}!", "cds")
            self.labelresp_n = getattr(self, "labelresp_n", 0) + 1
        elif not self._fuss(st, cg) and rng.random() < 0.5:
            self._echo(st, utt, cg)
        return cg

    def _real_words(self, utt):
        out = []
        for ch in re.split(r"[ .?!,~]+", utt):
            if not ch or ch in INTERJ or self.sp.recognize(ch):
                continue
            if len(ch) < 2:
                continue
            if self.heard.get(ch, (0, 0, 0, 0))[3] >= 5 and ch not in out:
                out.append(ch)
        return out

    def _request(self, st, cg, words):
        content = [w for w in words if w not in REQ and w not in ("응", "네", "이거") and w not in PERSON_WORD]
        if "놀자" in words or ("같이" in words and not content[1:]):
            st.hear(cg, "그래, 같이 놀자!", "play", act=("SHOW", "person")); st.agenda = self._play_moves(st, cg, 2) + st.agenda
        elif content:
            self._respond_word(st, cg, content[0])
        elif "이거" in words and st.focus:
            self._respond_word(st, cg, SPOKEN.get(st.focus, "이거"))
        else:
            st.hear(cg, "뭐 줄까?", "question", act=("ASK", "object"))

    def _recast(self, st, cg, words):
        B, rng = self.body, self.rng
        me = SELF_TERM.get(cg, "엄마")
        if "안아" in words:
            st.hear(cg, f"안아 달라고? '{me}, 안아 줘' 해야지.", "cds", act=("ASK", "person")); st.pending = "안아"
            if rng.random() < self.fam.P[cg].attune():
                st.fl["held"] = 1.0; B["lonely"] = max(0.0, B["lonely"] - 0.3)
        elif any(w in FOOD_WORDS for w in words):
            st.hear(cg, "맘마 달라고? '맘마 줘' 해 봐.", "cds", act=("ASK", "food")); st.pending = "맘마"
        elif "물" in words:
            st.hear(cg, "물 달라고? '물 줘' 해 봐.", "cds", act=("ASK", "drink")); st.pending = "물"
        else:
            self._news(words[0], cg)
            self._respond_word(st, cg, words[0])

    def _fuss(self, st, cg):
        need = max(self.body[k] for k in NEEDS[:6])
        if need > 0.35 and not st.agenda and self.rng.random() < 0.6 * self.fam.P[cg].attune():
            if not self._interpret(st, cg):
                self._say(st, cg, "soothe")
            st.agenda = self._care_moves(st, cg)
            return True
        return False

    def _interpret(self, st, cg):
        if self.age_m < 6 or self.rng.random() > 0.7:
            return False
        w = st.my_want()
        key = {("REACH", "food"): "interpret_food", ("REACH", "drink"): "interpret_drink",
               ("ARMS_UP", "person"): "interpret_hug"}.get(w)
        if key is None:
            return False
        self._say(st, cg, key)
        return True

    def _echo(self, st, utt, cg):
        core = plain(decode(encode(utt)))[:4]
        if core and self.rng.random() < 0.15:
            st.hear(cg, f"{core}? {core}~", "play", echo=True, act=None)
        else:
            self._say(st, cg, "babble")

    def _news(self, w, cg):
        n = self.word_news[w]; self.word_news[w] += 1
        if n < 5 and cg in self.fam.P:
            self.fam.P[cg].joy = min(1.0, self.fam.P[cg].joy + 0.25)

    def _note_word(self, w, utt, st):
        B, apt = st.L.body, None
        o = self.sp.w2o.get(w)
        if w in FOOD_WORDS: apt = B["hunger"] > 0.35 or st.fl["feeding"] > 0
        elif w == "물": apt = B["thirst"] > 0.25
        elif w in PERSON_WORD: apt = PERSON_WORD[w] in st.people
        elif w in ("아파",): apt = B["pain"] > 0.2
        elif w == "안아": apt = B["lonely"] > 0.25
        elif w in ("좋아", "재밌어", "웃겨"): apt = B["val"] > 0.15
        elif w in ("화나", "싫어"): apt = B["val"] < -0.05 or st.me[3] > 0.2
        elif w == "무서워": apt = st.me[4] > 0.2 or (B["aro"] > 0.5 and B["val"] < 0)
        elif w in ("슬퍼", "속상해"): apt = B["val"] < -0.1
        elif w == "봐": apt = st.focus is not None
        elif o: apt = o == st.focus or o in st.reach or o in st.far
        v = self.vocab.setdefault(w, {"first": self.day, "n": 0, "apt": 0, "judged": 0, "first_utt": utt})
        v["n"] += 1; self.today["words"][w] += 1
        if apt is not None:
            v["judged"] += 1; v["apt"] += int(apt)
        self._milestone("w:" + w, f"부모가 처음 알아들은 “{w}” (낸 소리: “{utt}”)")

    def _respond_word(self, st, cg, w):
        B, sp, rng, am = self.body, self.sp, self.rng, self.age_m
        pick = lambda xs: xs[int(rng.integers(len(xs)))]
        o = sp.w2o.get(w)
        if w in FOOD_WORDS:
            if st.fl["feeding"]:
                st.hear(cg, pick(["응, 맘마.", "그래, 먹자.", "맛있지?"]))
            elif B["hunger"] > 0.35:
                st.hear(cg, f"{w}? 배고파? {w} 줄게.", "question"); st.agenda = self._feed_moves(st, cg)[1:] + st.agenda
            else:
                st.hear(cg, pick([f"{w}? 아까 먹었잖아.", f"{w} 또 먹고 싶어?"]))
        elif w == "물":
            if am >= 6 and B["thirst"] > 0.2:
                st.hear(cg, "물? 물 줄게. 여기 물."); B["thirst"] = 0.0
            else:
                st.hear(cg, "물? 아까 마셨잖아.")
        elif w == "까까":
            if am >= 9 and B["hunger"] > 0.2 and rng.random() < 0.7:
                st.hear(cg, "까까? 까까 줄까? 여기."); B["hunger"] = max(0.0, B["hunger"] - 0.2)
            else:
                st.hear(cg, "까까는 밥 먹고 먹자.", "firm"); st.blocked = ("word", "까까")
        elif w in PERSON_WORD:
            who = PERSON_WORD[w]
            if who == cg:
                st.hear(cg, pick([f"응, {w}야!", f"{w} 불렀어?", f"{w} 여기 있어.", f"{w}라고 했어? 아이고 예뻐."]), "praise")
                st.fl["held"] = 1.0; B["lonely"] = max(0.0, B["lonely"] - 0.4)
            elif who in st.people:
                st.hear(cg, f"{w} 저기 있네.")
            else:
                st.hear(cg, pick([f"{w} 금방 와.", f"{w} 보고 싶어?"]))
        elif w == "안아":
            st.hear(cg, "안아 줘? 이리 와."); st.fl["held"] = 1.0; B["lonely"] = max(0.0, B["lonely"] - 0.5)
        elif w == "아파":
            if B["pain"] > 0.2:
                st.hear(cg, "아파? 어디가 아파? 호 해 줄게.", "soothe"); st.agenda = self._pain_moves(st, cg) + st.agenda
            else:
                st.hear(cg, "아파? 어디가?", "question")
        elif w in ("싫어", "아니"):
            if st.agenda and rng.random() < 0.6:
                st.agenda = []; st.hear(cg, f"{w}? 알았어, 그만할게.")
            else:
                st.hear(cg, "그래도 해야 돼.", "firm"); st.blocked = ("agenda", None)
        elif w in ("더", "또"):
            st.hear(cg, f"{w}? 또 할까?", "play"); st.agenda = self._play_moves(st, cg, 2) + st.agenda
        elif w == "코":
            if B["fatigue"] > 0.5:
                st.hear(cg, "졸려? 코 자자.", "soothe"); st.agenda = self._sleep_moves(st, cg) + st.agenda
            else:
                st.hear(cg, "코? 코 여기 있네.")
        elif w in ("쉬", "응가") and am >= 18:
            st.hear(cg, f"{w} 마려워? 가자.", "question"); B["discomfort"] = 0.0
        elif w in ("웃겨", "재밌어"):
            st.hear(cg, "웃겨? 하하, 그치?" if w == "웃겨" else "재밌어? 또 하자!", "play"); st.face[0] = 1.0
            if w == "재밌어": st.agenda = self._play_moves(st, cg, 2) + st.agenda
        elif w == "화나":
            self._say(st, cg, "label_angry")
        elif w in ("슬퍼", "속상해"):
            self._say(st, cg, "label_sad"); st.fl["held"] = 1.0; B["lonely"] = max(0.0, B["lonely"] - 0.3)
        elif w == "봐":
            st.attend = cg
            if st.focus and st.focus in st.reach: self._say(st, cg, "show_back", obj=st.focus)
            else: st.hear(cg, "응, 보고 있어.", "cds")
        elif w in ("이거", "뭐야") and st.focus:
            st.hear(cg, sp.say("answer", max(am, 16), rng, cg, st.focus))
        elif o:
            if o in self.world.available(st.place, am):
                if OBJ[o][3]:
                    self._say(st, cg, "no_take", obj=o)
                else:
                    st.hear(cg, sp.fill("{o}? {o} 줄까? 여기 {o}.", cg, o), "question")
                    if o in st.far: st.far.remove(o)
                    if o not in st.reach: st.reach.append(o)
                    st.look(o)
            else:
                st.hear(cg, sp.fill("{o}? {o_un} 여기 없어.", cg, o))
        elif w == sp.name:
            st.hear(cg, sp.fill("응, {ni}. 우리 {ni}.", cg), "praise")
        else:
            R = {"네": "옳지, 네 했어.", "응": "응, 그래.", "안녕": "안녕! 인사도 잘하네.", "빠빠이": "빠빠이~",
                 "주세요": "주세요 했어? 여기 있어.", "줘": "줘? 주세요 해야지.", "좋아": "좋아? 엄마도 좋아.",
                 "무서워": "무서워? 괜찮아, 안아 줄게.", "고마워": "아이고 예뻐라.", "같이": "같이 할까?",
                 "뜨거": "맞아, 뜨거워. 조심해."}
            if w not in R and os.environ.get("SIWON_REALWORD") == "1":
                st.hear(cg, f"{w}? 그래, {w}.", "cds")
            else:
                st.hear(cg, R.get(w, "응, 그래."))

    def _engage(self, st, p):
        B, rng, fam = self.body, self.rng, self.fam
        if p == "mirror":
            st.label.append("거울 속 아이를 봄"); st.feel(EYE * (0.5 + self.genome["기질"]["사교성"]), 0.03)
            return
        if p == "kid":
            self._say(st, "kid", "kid"); B["lonely"] = max(0.0, B["lonely"] - 0.1)
        elif p not in fam.P:
            if rng.random() < 0.4:
                st.hear(p, self.sp.fill("{ni} 안녕?", p), "cds")
            self._approach(st, p)
        elif c_asleep(st, p):
            return
        elif st.attend == p or rng.random() < fam.P[p].responsive():
            st.attend = p
            need = max(B[k] for k in NEEDS[:6])
            if need > 0.35 and not st.agenda and rng.random() < fam.P[p].attune():
                self._interpret(st, p)
                st.agenda = self._care_moves(st, p)
            elif rng.random() < 0.5:
                self._say(st, p, "face")
            else:
                self._say(st, p, "cuddle"); st.fl["held"] = 1.0
            B["lonely"] = max(0.0, B["lonely"] - 0.3)
        else:
            self._say(st, p, "busy", tone="flat"); st.blocked = ("person", p)

    def _explore(self, st, o):
        W, rng, T = self.world, self.rng, self.today
        st.look(o, touch=True); W.seen[o] += 1; W.likes[o] += 1.0; T["explored"][o] += 1; self.choices[o] += 1
        st.handling = o
        nov = 1.0 / (1.0 + 0.3 * W.fresh.get(o, 0.0))
        if CURIO:
            nov = self._curio_r(o)
        W.fresh[o] = W.fresh.get(o, 0.0) + 1.0
        self.body["boredom"] = max(0.0, self.body["boredom"] - 0.12 * nov)
        st.sense(o)
        cg = st.attend or (st.cg if st.cg and rng.random() < GLANCE else None)
        if OBJ[o][3]:
            if cg and rng.random() < 0.8:
                self._say(st, cg, "no_take", obj=o); st.reach.remove(o); st.look(None); T["nos"] += 1
                st.blocked = ("obj", o)
            return
        if cg and rng.random() < self.fam.P[cg].talk():
            line = self.sp.obj_line(o, rng, cg) if rng.random() < 0.3 else None
            if line:
                st.hear(cg, line, "cds")
            else:
                self._say(st, cg, "obj_join" if rng.random() < 0.25 else "obj", obj=o)
            if OBJ[o][5] == cg and rng.random() < 0.4:
                self._say(st, cg, self._domain_key(cg, o))
        if self.can("기기") and rng.random() < 0.05 * (0.5 + self.genome["기질"]["활동성"]):
            self._bump(st, float(rng.uniform(0.25, 0.6)))

    def _bump(self, st, pain):
        B, rng = self.body, self.rng
        B["pain"] = min(1.0, B["pain"] + pain)
        st.label.append("쿵 부딪힘")
        cg = st.cg
        react = None
        if cg:
            react = "alarm" if rng.random() < self.fam.P[cg].c["걱정"] * (0.5 + pain) else "calm"
            self._say(st, cg, "bump_alarm" if react == "alarm" else "bump_calm")
        self.v_last = self.brain.value(self.h, st.state())
        cried = self._distress() > self._cry_thr()
        if cried:
            st.cry(); self.today["cries"] += 1
        self.bumps.append((self.day, round(pain, 2), react, cried))
        if cg:
            st.fl["held"] = 1.0; B["pain"] *= 0.6

    def _point(self, st, o):
        st.look(o)
        cg = self._listener(st)
        if not cg:
            return
        if OBJ[o][3]:
            self._say(st, cg, "no"); st.blocked = ("obj", o)
            return
        st.reaching = True
        self._say(st, cg, "interpret_obj", obj=o)
        if self.rng.random() < 0.75:
            st.far.remove(o); st.reach.append(o)
            st.hear(cg, self.sp.fill("여기 {o}.", cg, o), "cds", act=("GIVE", "object"))
            if CURIO:
                self.body["boredom"] = max(0.0, self.body["boredom"] - 0.12 * self._curio_r(o))

    def _rest(self, st):
        rng, sp = self.rng, self.sp
        if st.c.get("tv") and rng.random() < 0.3:
            st.hear("tv", sp.say("tv", self.age_m, rng, "tv"), "adult", to_baby=False)
        elif not st.c["parents_asleep"] and rng.random() < 0.35:
            self._overhear(st)

    def _comfort(self, st, kind, p):
        st.label.append(f"{WHO_KO.get(p, p)}에게 {KIND_KO[kind]}")
        if p in self.fam.P:
            st.attend = p
        if kind == "give" and st.reach:
            st.reach.pop(0)
        if p in self.fam.P and getattr(st, "pain", 0) <= 0:
            st.face[0] = 1.0; st.feel(CONTINGENT * (0.5 + self.genome["기질"]["사교성"]), 0.05)
            if self.rng.random() < 0.5:
                st.hear(p, self.sp.say("comfort_back", self.age_m, self.rng, p), "praise")
            if kind == "hug" and os.environ.get("SIWON_TRANSFER") == "1" and self.rng.random() < self.fam.P[p].attune():
                st.fl["held"] = 1.0; st.hugged_back = True

    def _curio_r(self, ent):
        c = getattr(self, "curio", {}).get(ent)
        if not c:
            return 1.0
        today = c["t"] if c["d"] == self.day else []
        if c["s"] is None:
            if len(today) < 2:
                return 1.0
            return float(np.clip((today[0] - today[-1]) / (today[0] + 1e-9), 0.0, 1.0))
        cur = float(np.mean(today)) if today else c["s"]
        return float(np.clip((c["s"] - cur) / (c["s"] + 1e-9), 0.0, 1.0))

    def _curio_note(self, st, nll, hm, nxt=None):
        from .episodic import span_days
        marks = getattr(st, "cur_marks", [])
        cur = self.__dict__.setdefault("curio", {})
        for k, (t0, ent, _) in enumerate(marks):
            if ent is None:
                continue
            t1 = marks[k + 1][0] if k + 1 < len(marks) else len(nll)
            sel = hm[t0:t1]
            if CURIO2 and nxt is not None:
                nm = set(encode(SPOKEN.get(ent, "")))
                tk = nxt[t0:t1]
                sel = (sel & np.isin(tk, list(nm))) | ((tk >= T_SENS) & (tk < T_SENS + N_SENS))
            if not sel.any():
                continue
            e = float(nll[t0:t1][sel].mean())
            c = cur.setdefault(ent, {"s": None, "d": self.day, "t": []})
            if c["d"] != self.day:
                if c["t"]:
                    m = float(np.mean(c["t"])); a = 1.0 / max(1.0, span_days(self.age_m))
                    c["s"] = m if c["s"] is None else (1 - a) * c["s"] + a * m
                c["d"], c["t"] = self.day, []
            c["t"].append(e)

    def _look_bias2(self, st, cands, s, who, text):
        W = self.world
        toks = head_cost(encode(text.replace(" ", "") if NOSP else text), 40)
        pros = np.array(BASEV.get(who, BASEV["mom"])) + np.array(TONE["cds"])
        base = 0.5 * W.sig[st.place] + sum(0.7 * W.sig[p] for p in st.people if p in W.sig)

        def S(x):
            x = x.copy()
            if who in W.voice: x[15 + P:15 + P + VD] = W.voice[who]
            x[15 + P + VD:15 + P + VD + 4] = pros
            h, last, tot = np.zeros_like(self.h), EOU, 0.0
            for t in toks:
                h, lg = self.brain.step(h, last, x, self.mask)
                m = lg.max(); tot += float(m + np.log(np.exp(lg - m).sum()) - lg[t]); last = t
            return tot
        b = np.zeros(len(cands))
        idx = [i for i, c in enumerate(cands) if c[0] in ("object", "point") and c[1] in W.sig and c[1] in OBJ]
        if not idx or not toks:
            return b
        here = S(s)
        f = st.focus if (st.focus in W.sig and st.focus in OBJ) else None
        for i in idx:
            o = cands[i][1]
            if o == f:
                continue
            x = s.copy(); x[15:15 + P] = base + W.sig[o]
            if MULTI:
                x[OA0:OA0 + P] = W.sig[o]; x[OB0:OB0 + P] = W.sig[f] if f else s[OB0:OB0 + P]
            if NOVEL:
                x[NOV] = W_nov(W, o)
            b[i] = here - S(x)
        return b

    def _look_bias(self, st, cands, s, who, text):
        W = self.world
        toks = head_cost(encode(text), 40)
        pros = np.array(BASEV.get(who, BASEV["mom"])) + np.array(TONE["cds"])
        base = 0.5 * W.sig[st.place] + sum(0.7 * W.sig[p] for p in st.people)

        def S(v):
            x = s.copy(); x[15:15 + P] = v
            if who in W.voice: x[15 + P:15 + P + VD] = W.voice[who]
            x[15 + P + VD:15 + P + VD + 4] = pros
            h, last, tot = np.zeros_like(self.h), EOU, 0.0
            for t in toks:
                h, lg = self.brain.step(h, last, x, self.mask)
                m = lg.max(); tot += float(m + np.log(np.exp(lg - m).sum()) - lg[t]); last = t
            return tot
        b = np.zeros(len(cands))
        idx = [i for i, c in enumerate(cands) if c[0] in ("object", "point") and c[1] in W.sig]
        if idx:
            s0 = S(base)
            for i in idx:
                b[i] = s0 - S(base + W.sig[cands[i][1]])
        return b

    @staticmethod
    def _ent_of(kind, tgt):
        if tgt is None or kind in ("away", "silly"):
            return None
        return "거울 속 아이" if tgt == "mirror" else tgt

    def _plan_bias(self, goal, cands):
        ent, act = goal[0], goal[1]
        want = goal[2] if len(goal) > 2 else True
        a = ENT_ACTS_I[act]
        p = np.array([self.fm.prob(FM_KINDS.index(c[0]), ent)[a] for c in cands])
        if act == "아파함" and os.environ.get("SIWON_TRANSFER") == "1":
            oc, sc = self.otherc.get(ent, {}), self.selfc
            rate = lambda tab, k: (tab[k][0] / tab[k][1], tab[k][1]) if k in tab and tab[k][1] else (None, 0)
            tot = [sum(v[0] for v in oc.values()), sum(v[1] for v in oc.values())]
            p0 = tot[0] / tot[1] if tot[1] else 0.5
            bm, _ = rate(oc, "rest"); bm = p0 if bm is None else bm
            bs, _ = rate(sc, "rest")
            out = []
            for c in cands:
                key = c[0] if c[1] in (ent, None) else "other"
                pm, nm = rate(oc, key)
                ps, ns = rate(sc, c[0]) if key != "other" else (None, 0)
                w = (self.corr_n[c[0]] / (self.corr_n[c[0]] + KAPPA)) * ns if (ps is not None and bs is not None) else 0.0
                if os.environ.get("SIWON_NOSELF") == "1":
                    w = 0.0
                tr = float(np.clip(bm + (ps - bs), 0.0, 1.0)) if w else 0.0
                out.append(((pm * nm if nm else 0.0) + w * tr + KAPPA * p0) / (nm + w + KAPPA))
            p = np.array(out)
        p = p if want else 1.0 - p
        p = np.clip(p, 0.01, 0.99); lo = np.log(p / (1 - p))
        return pfc_fraction(self.genome, self.age_m) * (lo - lo.mean())

    def _see_effects(self, st, kind, tgt):
        fm, W = self.fm, self.world
        perc = os.environ.get("SIWON_PERC") == "1"
        vis = float(np.clip(self.age_m - 2.0, 0.0, 1.0)) if perc else 1.0
        if not hasattr(self, "prng"):
            self.prng = np.random.default_rng(int(self.cfg.get("life_seed", 0)) + 777)
        see = self.prng.random(2) < vis
        hand = "움직임" if (kind in HAND or (kind == "silly" and tgt in ("머리에 물건 얹기", "엉덩이 흔들기"))) else "가만히"
        if see[0]:
            fm.observe(kind, "내 손", hand)
        if getattr(st, "mirror", False) and see[1]:
            fm.observe(kind, "거울 속 아이", MIRROR[kind])
        spoke = getattr(st, "spoke", set())
        fl0, r0, a0 = st.fm_prev
        moved = set(st.arrived); st.arrived = set()
        giver = st.cg if st.cg in st.people else st.attend
        new = [o for o in st.reach if o not in r0]
        if giver and (new or any(st.fl[k] > fl0.get(k, 0.0) + 0.5 for k in ("held", "feeding", "water"))):
            moved.add(giver)
        if st.attend != a0:
            moved |= {x for x in (a0, st.attend) if x}
        for p in st.people:
            if p in self.fam.P:
                acts = (["웃음"] if (st.face[0] >= 1.0 and p == st.attend) else []) + (["말/입"] if p in spoke else []) \
                    + (["움직임"] if p in moved else []) \
                    + (["아파함"] if (p == "mom" and getattr(st, "pain", 0) > 0 and os.environ.get("SIWON_COMFORT") == "1") else [])
                for a in acts or ["가만히"]:
                    fm.observe(kind, p, a)
        if perc and st.c.get("tv"):
            fm.observe(kind, "tv", "움직임", "텔레비전")
        for o in sorted(set(st.reach[:3]) | set(new) | ({st.focus} if st.focus else set())):
            mv = (kind == "object" and tgt == o) or o in new
            fm.observe(kind, o, "움직임" if mv else "가만히", "물건")
        if os.environ.get("SIWON_TRANSFER") == "1":
            cn = self.corr_n
            if getattr(st, "mirror", False) and see[1]:
                cn[kind] += 1
            if kind == "smile" and st.face[0] >= 1.0:
                cn["smile"] += 1
            if kind == "vocal" and getattr(st, "echoed", False):
                cn["vocal"] += 1
            if kind == "hug" and getattr(st, "hugged_back", False):
                cn["hug"] += 1
            st.echoed = st.hugged_back = False
            if getattr(st, "moaned", False) and "mom" in st.people:
                key = kind if tgt in ("mom", None) else "other"
                v = self.otherc.setdefault("mom", {}).setdefault(key, [0, 0]); v[0] += int(st.pain > 0); v[1] += 1
            st.moaned = False
            dm = st.done_to_me
            if st.fl["held"] > fl0.get("held", 0.0) + 0.5:
                dm |= {"hug", "pat"}
            if spoke:
                dm.add("vocal")
            if st.fl["feeding"] > fl0.get("feeding", 0.0) + 0.5:
                dm.add("give")
            if st.face[0] >= 1.0 and st.attend in self.fam.P:
                dm.add("smile")
        st.fm_prev = (dict(st.fl), set(st.reach), st.attend)
        st.spoke = set()

    def _sillies(self):
        return [v for v in SILLY if all(self.can(k) for k in SILLY_NEED.get(v, ()))]

    def _watcher(self, st):
        if st.attend and st.attend in st.people:
            return st.attend
        if st.fl["held"] and st.cg in st.people:
            return st.cg
        return None

    def _affect(self, st):
        B, G, rng, am = self.body, self.genome, self.rng, self.age_m
        D = self._D()
        r = st.pleasure + C_RED * (st.D_prev - D) - C_STATE * D
        V1 = self.brain.value(self.h, st.state())
        V0 = st.decs[-1]["V"] if st.decs else V1
        td = r + GAMMA * V1 - V0
        self.td_mad = 0.99 * self.td_mad + 0.01 * abs(td)
        vb, vs = getattr(self, "v_ema", 0.0), getattr(self, "v_sd", 0.05)
        expected = V0 > vb + 0.5 * vs
        self.v_ema = 0.995 * vb + 0.005 * V0; self.v_sd = 0.995 * vs + 0.005 * abs(V0 - vb)
        tgt = td + V0
        tb = getattr(self, "t_ema", 0.0)
        self.t_ema = 0.995 * tb + 0.005 * tgt
        self.t_var = 0.995 * getattr(self, "t_var", 1.0) + 0.005 * (tgt - tb) ** 2
        self.e_var = 0.995 * getattr(self, "e_var", 1.0) + 0.005 * td ** 2
        rel = float(np.clip(1.0 - self.e_var / (self.t_var + 1e-9), 0, 1))
        self.rel = rel
        bpl, bar, z, startle, blocked = st.bpl, st.bar, st.z, st.startle, st.blocked
        st.bpl = st.bar = st.startle = 0.0; st.blocked = None
        iv = float(np.tanh(8 * bpl + 3 * (st.D_prev - D))) - 0.8 * D
        B["val"] = float(np.clip(0.6 * B["val"] + 0.4 * iv, -1, 1))
        stim = bar + 0.7 * st.fl["motion"] + 0.4 * max(0.0, z - 1.0)
        ia = stim + 0.5 * self._distress() + 0.4 * B["social"]
        B["aro"] = float(np.clip(0.6 * B["aro"] + 0.4 * min(1.5, ia), 0, 1))
        st.me *= 0.3; st.face *= 0.5
        w = self._watcher(st)
        if w is not None:
            st.feel(EYE * (0.5 + self.genome["기질"]["사교성"]), 0.03)
            B["stress"] = max(0.0, B["stress"] - 0.005)
            if not hasattr(self, "bond"): self.bond = {}
            b = self.bond.get(w, 0.0)
            good = 1.0 + 2.0 * float(st.pleasure > 0 or self._distress() < 0.3)
            self.bond[w] = b + 0.002 * good * (1.0 - b)
        safe = w in self.fam.P and B["stress"] < 0.45 and self._distress() < 0.5
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))
        re, rm = getattr(self, "r_ema", 0.0), getattr(self, "r_mad", 0.02)
        self.r_ema = 0.995 * re + 0.005 * r; self.r_mad = 0.995 * rm + 0.005 * abs(r - re)
        if not hasattr(self, "cont"): self.cont, self.w_id, self.w_unf = {}, {}, 0.0
        act = getattr(st, "last_act", None)
        key = f"{act[0]}:{act[1]}" if act else None
        c = self.cont.get(key) if key else None
        learned = c is not None and c[0] >= 30 and c[1] > re + 0.5 * rm
        broke = c is not None and r < c[1] - 2.5 * max(c[2], 1e-3)
        if key:
            c = self.cont.setdefault(key, [0, r, rm]); c[0] += 1
            c[2] = 0.95 * c[2] + 0.05 * abs(r - c[1]); c[1] = 0.95 * c[1] + 0.05 * r
        for p in st.people:
            if p in self.fam.P or p in ("tv", "kid"):
                continue
            u = self._unf(p)
            err = (r - re) - (self.w_id.get(p, 0.0) + self.w_unf * u)
            self.w_id[p] = self.w_id.get(p, 0.0) + 0.05 * err; self.w_unf += 0.05 * u * err
        distress = r < re - 2.5 * rm and B["aro"] > 0.3
        if learned and broke and B["aro"] > 0.3:
            self._express(st, "angry", w, blocked)
        elif startle > 0.05:
            self._express(st, "fear", w, "큰 소리")
        elif distress:
            self.today["emo"]["괴로움(갈라지기 전)"] += 1
        else:
            ls = 5 * bpl + 1.5 * min(1.0, stim) * (B["val"] > 0) + 1.0 * max(0.0, z - 1.0) * (B["val"] > -0.1)
            cs = smile_cap(G, am)
            if safe and rng.random() < laugh_cap(G, am) * sig(4 * (ls - 1.6)):
                self._express(st, "laugh", w)
            elif cs > 0 and bpl > 0 and rng.random() < cs * sig(4 * (25 * bpl + 0.8 * B["val"] - 0.8)):
                self._express(st, "smile", w)

    def _bond(self, p):
        return getattr(self, "bond", {}).get(p, 0.0) if p else 0.0

    def _mine(self):
        b = getattr(self, "bond", {})
        fam = {p: v for p, v in b.items() if p in self.fam.P}
        if not fam:
            return None, 0.0
        p = max(fam, key=fam.get)
        return p, fam[p]

    def _notice(self):
        return 1.0 - np.exp(-wm_sec(self.genome, self.age_m) / 3.0)

    def _separation(self, st, gone):
        g = self.genome["기질"]
        pr = self._notice() * self._bond(gone) * (0.4 + 0.6 * g["예민함"])
        if pr <= 0 or self.rng.random() >= pr:
            return
        T, B = self.today, self.body
        T["emo"]["분리 불안"] += 1
        B["stress"] = min(1.0, B["stress"] + 0.2 * pr); B["lonely"] = min(1.0, B["lonely"] + 0.2 * pr)
        self._milestone("e:sep", f"처음 분리 불안 — {WHO_KO.get(gone, gone)}가 떠나자 찾으며 욺")
        st.me[2] = 1.0
        if self.rng.random() < pr:
            st.cry(); T["cries"] += 1

    def _unf(self, p):
        return 1.0 / (1.0 + self.met[p] / 300.0)

    def _approach(self, st, p):
        if p in self.fam.P or p in ("tv", "kid") or not hasattr(self, "w_id"):
            return
        u = self._unf(p)
        exp = self.w_id.get(p, 0.0) + self.w_unf * u
        th = -1.5 * getattr(self, "r_mad", 0.02)
        g = self.genome["기질"]
        mine, mb = self._mine()
        safe = 0.6 if (st.fl["held"] and st.cg == mine) else 0.0
        disc = u * self._notice() * mb * (1.0 - safe) * (0.4 + 0.6 * g["예민함"])
        if disc > 0 and self.rng.random() < disc:
            exp = min(exp, th * (1.0 + disc))
        if exp < th:
            k = min(1.0, exp / th - 1.0)
            st.feel(0.5 * exp, 0.3 + 0.3 * k)
            w = st.cg if st.cg in st.people else None
            self.today["emo"]["낯가림" if p != "doctor" else "의사를 무서워함"] += 1
            self._express(st, "fear", w, "낯선 사람" if p != "doctor" else "의사")
            if self.rng.random() < 0.5 * k * (1.0 - 0.5 * st.fl["held"]):
                st.cry(); self.today["cries"] += 1

    def _express(self, st, kind, w, cause=None):
        T, B, am = self.today, self.body, self.age_m
        st.me[{"smile": 0, "laugh": 1, "angry": 3, "fear": 4}[kind]] = 1.0
        ko = {"smile": "미소", "laugh": "웃음", "angry": "화", "fear": "겁"}[kind]
        T["emo"][ko + ("(사람 앞)" if w else "")] += 1
        what = st.label[-1] if st.label else "그냥"
        if kind == "smile" and w:
            self._milestone("e:smile", f"사람 얼굴을 보고 처음 미소 지음(사회적 미소) — {WHO_KO.get(w, w)}")
        elif kind == "laugh":
            st.laugh()
            self._milestone("e:laugh", f"처음 소리 내어 웃음 — {what}")
        elif kind == "angry":
            why = {"obj": "물건을 빼앗겨서", "person": "어른이 바빠서 안 놀아 줘서", "word": "달라는 걸 안 줘서",
                   "agenda": "하기 싫은 걸 시켜서"}.get(cause[0], "") if cause else "기대한 일이 안 일어나서"
            self._milestone("e:angry", f"처음 화난 얼굴 — {why}")
            if st.me[2] > 0.25 or self._distress() > 0.6:
                kind = "tantrum"; st.cry(); T["cries"] += 1; T["emo"]["떼쓰기"] += 1
                self._milestone("e:tantrum", f"처음 떼를 씀 — {why}")
        elif kind == "fear":
            self._milestone("e:fear:" + str(cause), f"처음 겁먹은 얼굴 — {cause}")
        self._react(st, kind, w, cause)

    def _react(self, st, kind, w, cause=None):
        rng, B, soc = self.rng, self.body, 0.5 + self.genome["기질"]["사교성"]
        if w is None:
            return
        if w not in self.fam.P:
            if kind in ("smile", "laugh") and rng.random() < 0.5:
                st.face[0] = 1.0; st.feel(CONTINGENT * soc, 0.05)
            return
        P_ = self.fam.P[w]
        if kind == "smile":
            st.face[0] = 1.0; st.feel(CONTINGENT * soc, 0.05); P_.joy = min(1.0, P_.joy + 0.02)
            if rng.random() < 0.3 * P_.talk():
                self._say(st, w, "smile_back")
        elif kind == "laugh":
            st.face[0] = st.face[3] = 1.0; st.feel(CONTINGENT * soc, 0.1); P_.joy = min(1.0, P_.joy + 0.05)
            if rng.random() < 0.5 * P_.talk():
                self._say(st, w, "laugh_back" if rng.random() < 0.7 else "label_happy")
            if rng.random() < 0.4 * P_.p_play():
                st.agenda.insert(0, lambda s_, w=w: self._say(s_, w, "face"))
        elif kind in ("angry", "tantrum"):
            if kind == "tantrum" and cause and rng.random() < 0.15 + 0.4 * P_.fatigue + 0.2 * (1 - P_.c["참을성"]):
                self._say(st, w, "give_in"); self._give_in(st, cause); self.today["emo"]["떼쓰니 들어줌"] += 1
            elif kind == "tantrum" and rng.random() < 0.5:
                self._say(st, w, "hold_firm")
            elif rng.random() < 0.5 * P_.attune():
                self._say(st, w, "label_angry")
        elif kind == "fear":
            if rng.random() < P_.attune():
                st.fl["held"] = 1.0; B["stress"] = max(0.0, B["stress"] - 0.05)
            if rng.random() < 0.6 * P_.attune():
                self._say(st, w, "label_scared")

    def _give_in(self, st, cause):
        k, x = cause
        if k == "obj":
            if x not in st.reach: st.reach.append(x)
            st.look(x)
        elif k == "person":
            st.attend = x; st.fl["held"] = 1.0
        elif k == "word" and x == "까까":
            self.body["hunger"] = max(0.0, self.body["hunger"] - 0.2); st.feel(0.03)
        elif k == "agenda":
            st.agenda = []

    def _kids(self, st):
        rng, g, T = self.rng, self.genome["기질"], self.today
        if rng.random() < 0.03:
            st.hear("kid", "으앙!", "cry", to_baby=False, act=None)
            k = self._contagion(st, "kid", "cry")
            if not st.me[2] and rng.random() < 0.35 * (0.5 + g["예민함"]) * min(1.0, k):
                st.cry(); T["cries"] += 1; T["emo"]["따라 울기"] += 1
                self._milestone("e:ccry", "다른 아기가 우는 소리에 따라 울음")
        elif rng.random() < 0.04:
            st.hear("kid", "까르르!", "play", to_baby=False, act=None)

    def _cry_k(self, who, tone, mode=None):
        mode = mode or os.environ.get("SIWON_EMP", "innate")
        pr = np.array(BASEV[who]) + np.array(TONE[tone])
        if mode == "loud":
            return max(0.0, float(pr[2]) - 1.2)
        if mode == "learn":
            own = np.array(BASEV["self"]) + np.array(TONE["cry"])
            sim = max(0.0, float(pr @ own / (np.linalg.norm(pr) * np.linalg.norm(own) + 1e-9)))
            return getattr(self, "cry_assoc", 0.0) * sim
        return 1.0 if who != "self" else 0.0

    def _contagion(self, st, who, tone):
        k = self._cry_k(who, tone)
        if k > 0:
            st.feel(-0.015 * (0.5 + self.genome["기질"]["예민함"]) * k, 0.3 * k)
            self.today["emo"]["따라 괴로움"] += 1
        return k

    def cry_test(self):
        mode = os.environ.get("SIWON_EMP", "innate")
        loud = 2.2
        def k_of(who, tone):
            if mode == "loud":
                return max(0.0, loud - 1.2)
            return self._cry_k(who, tone)
        return {"다른 아기 울음": round(k_of("kid", "cry"), 3), "기계음": round(k_of("tv", "alarm") if mode != "innate" else 0.0, 3),
                "내 울음 녹음": round(k_of("self", "cry"), 3)}

    def _smile_at(self, st, p):
        rng = self.rng
        st.me[0] = 1.0; self.today["emo"]["웃어 보이기"] += 1
        if p == "mirror":
            st.face[0] = 1.0; st.feel(CONTINGENT * (0.5 + self.genome["기질"]["사교성"]), 0.05)
            return
        if p in self.fam.P:
            sees = st.attend == p or (not c_asleep(st, p) and rng.random() < GLANCE)
        else:
            sees = rng.random() < GLANCE
        if sees:
            if p in self.fam.P: st.attend = p
            self._react(st, "smile", p)

    def _silly(self, st, v):
        rng, T, soc = self.rng, self.today, 0.5 + self.genome["기질"]["사교성"]
        T["emo"]["우스운 짓"] += 1
        st.label.append(v)
        w = self._watcher(st)
        if w is None and st.cg in st.people and not c_asleep(st, st.cg) and rng.random() < GLANCE:
            w = st.cg
        if w is None:
            return
        T["emo"]["우스운 짓(누가 봄)"] += 1
        key = f"{w}:{v}"; n = self.jokes.get(key, 0.0); self.jokes[key] = n + 1.0
        nov = 1.0 / (1.0 + 0.5 * n)
        if w in self.fam.P:
            P_ = self.fam.P[w]
            pl = (0.25 + 0.6 * P_.c["장난기"]) * nov * (1 - 0.5 * P_.fatigue) * (1 - P_.p_irritated())
        else:
            pl = 0.4 * nov
        if rng.random() < pl:
            T["emo"]["우스운 짓 → 웃음"] += 1
            st.face[0] = st.face[3] = 1.0; st.feel(CONTINGENT * soc, 0.1)
            if w in self.fam.P:
                self.fam.P[w].joy = min(1.0, self.fam.P[w].joy + 0.06); st.attend = w
                self._say(st, w, "clown_laugh")
            else:
                st.hear(w, "하하하!", "play", act=None)
            self._milestone("e:clown_hit", f"우스운 짓({v})으로 처음 누군가를 웃김 — {WHO_KO.get(w, w)}")
        elif w in self.fam.P and rng.random() < 0.4:
            self._say(st, w, "clown_meh")

    def _show(self, st, o):
        rng, T = self.rng, self.today
        T["emo"]["보여 주기"] += 1
        w = self._watcher(st)
        if w is None:
            near = [p for p in st.people if p in self.fam.P and not c_asleep(st, p)]
            if near and rng.random() < GLANCE:
                w = near[0]
        if w is None:
            return
        T["emo"]["보여 주기(봐 줌)"] += 1
        st.attend = w; st.look(o); st.face[0] = 1.0; st.feel(CONTINGENT * (0.5 + self.genome["기질"]["사교성"]), 0.05)
        if w in self.fam.P:
            self._say(st, w, "show_back", obj=o)
            if self.age_m >= 18 and rng.random() < 0.3:
                self._say(st, w, "label_proud")
        else:
            st.hear(w, self.sp.fill("우와, {o}네!", w, o), "praise")
        self._milestone("e:show", f"처음으로 물건({SPOKEN[o]})을 들어 사람에게 보여 줌 — {WHO_KO.get(w, w)}")

    def _away(self, st, p):
        rng = self.rng
        self.today["emo"]["고개 돌리기"] += 1
        st.attend = None; st.face[:] = 0.0; self.body["social"] *= 0.5
        P_ = self.fam.P.get(p)
        if P_ and st.agenda and not st.fl["feeding"] and rng.random() < 0.5 * P_.attune():
            st.agenda = []
            if rng.random() < 0.5 * P_.talk():
                self._say(st, p, "turn_away")

    def _fill_talk(self, st, n0):
        if st.c.get("parents_asleep"):
            return
        ad = [p for p in st.people if p in ADULTS]
        if not ad:
            return
        got = sum(len(t.split()) for w, t in st.heard[n0:] if w in ADULTS)
        m = int(self.age_m)
        if getattr(self, "_awc_pool", (None,))[0] != m:
            self._awc_pool = (m, [s for a, s in getattr(self.sp, "real_all", []) if abs(a - self.age_m) <= 7 and "{" not in s])
        pool = self._awc_pool[1]
        while got < AWC_BEAT and pool:
            who = st.cg if st.cg in ad else ad[int(self.rng.integers(len(ad)))]
            line = pool[int(self.rng.integers(len(pool)))]
            st.hear(who, line, "adult", to_baby=False, act=None)
            got += len(line.split())

    def _fill_cds(self, st):
        if st.c.get("parents_asleep"):
            return
        ad = [p for p in st.people if p in ADULTS]
        if not ad:
            return
        m = int(self.age_m)
        if getattr(self, "_cds_pool", (None,))[0] != m:
            self._cds_pool = (m, [s for a, s in getattr(self.sp, "real_all", []) if abs(a - self.age_m) <= 7 and "{" not in s])
        pool = self._cds_pool[1]
        if FOLLOW and getattr(self, "_cds_idx", (None,))[0] != m:
            idx = {}
            for line in pool:
                n = named(line, SEEABLE_BY_LEN)
                if n: idx.setdefault(n, []).append(line)
            self._cds_idx = (m, idx)
        if CONT:
            if FOLLOW and getattr(self, "_cds_pidx", (None,))[0] != m:
                pidx = {}
                for i, line in enumerate(pool):
                    n = named(line, SEEABLE_BY_LEN)
                    if n: pidx.setdefault(n, []).append(i)
                self._cds_pidx = (m, pidx)
            cm, cur = getattr(self, "_cds_cur", (None, None))
            if cm != m: cur = None
            while st.cds_n < TALK and pool:
                who = st.cg if st.cg in ad else ad[int(self.rng.integers(len(ad)))]
                i = None
                if FOLLOW and st.focus is not None and self.rng.random() < FOLLOW:
                    cand = self._cds_pidx[1].get(SPOKEN.get(st.focus, str(st.focus).replace("x:", "")))
                    if cand:
                        i = cand[int(self.rng.integers(len(cand)))]
                if i is None:
                    i = cur + 1 if (cur is not None and cur + 1 < len(pool)) else int(self.rng.integers(len(pool)))
                cur = i
                st.hear(who, pool[i], "cds", to_baby=True)
            self._cds_cur = (m, cur)
            return
        while st.cds_n < TALK and pool:
            who = st.cg if st.cg in ad else ad[int(self.rng.integers(len(ad)))]
            line = None
            if FOLLOW and st.focus is not None and self.rng.random() < FOLLOW:
                cand = self._cds_idx[1].get(SPOKEN.get(st.focus, str(st.focus).replace("x:", "")))
                if cand:
                    line = cand[int(self.rng.integers(len(cand)))]
            if line is None:
                line = pool[int(self.rng.integers(len(pool)))]
            st.hear(who, line, "cds", to_baby=True)

    def _overhear(self, st):
        ctx = self._scene_ctx(st)
        sc = self.sp.scenes.get(ctx) if ctx else None
        if not sc:
            if "mom" in st.people and "dad" in st.people:
                self._adult_talk(st)
            return
        for spk, adr, text in sc[int(self.rng.integers(len(sc)))]:
            tone = "play" if spk == "kid" else ("cds" if adr == "kid" else "adult")
            st.hear(spk, self.sp.fill(text, spk), tone, to_baby=False)

    def _scene_ctx(self, st):
        rng, pp = self.rng, st.people
        if st.place == "daycare": return "daycare"
        if st.place == "relatives": return "relatives"
        if st.place == "mart": return "mart"
        if st.place == "outside": return "playground" if ("kid" in pp or rng.random() < 0.5) else None
        if "grandma" in pp and "mom" in pp and rng.random() < 0.6: return "grandma"
        if "mom" in pp and "dad" in pp: return "home"
        if ("mom" in pp or "dad" in pp) and rng.random() < 0.3: return "phone"
        return None


    def _adult_talk(self, st):
        rng, sp, fam = self.rng, self.sp, self.fam
        tense = rng.random() < 0.5 * (fam.P["mom"].stress + fam.P["dad"].stress) / 2
        a, b = (TENSE if tense else ADULT)[int(rng.integers(len(TENSE if tense else ADULT)))]
        x, y = ("mom", "dad") if rng.random() < 0.5 else ("dad", "mom")
        tone = "irritated" if tense else "adult"
        st.hear(x, sp.fill(a, x), tone, to_baby=False); st.hear(y, sp.fill(b, y), tone, to_baby=False)

    def _say(self, st, who, key, tone=None, obj=None, to_baby=True):
        sp, rng = self.sp, self.rng
        p = self.fam.P.get(who)
        if p is not None and key in SOFT and rng.random() < p.p_irritated() * (1.0 if st.crying else 0.35):
            key = "irritated" if rng.random() < 0.5 else "tired"; tone = None; obj = None
        line = sp.say(key, self.age_m, rng, who, obj)
        if who in ("other", "stranger", "doctor") and to_baby:
            self._approach(st, who)
        act = KEY_ACT.get(key) or tag_line(line) or KEY_FALLBACK.get(key)
        st.hear(who, line, tone or sp.tone.get(key, "cds"), to_baby=to_baby, act=act)
        if p is not None and to_baby:
            for _ in range(int(os.environ.get("SIWON_TALKX", "1")) - 1):
                ln = sp.say(key, self.age_m, rng, who, obj)
                if ln: st.hear(who, ln, tone or sp.tone.get(key, "cds"), act=KEY_ACT.get(key) or tag_line(ln) or KEY_FALLBACK.get(key))
        if p is not None and key in CHAIN and to_baby:
            for _ in range(2):
                if rng.random() > 0.55 * p.talk():
                    break
                if obj and rng.random() < 0.5:
                    st.hear(who, sp.describe(obj, self.age_m, rng), "cds")
                else:
                    st.hear(who, sp.say(key, self.age_m, rng, who, obj), tone or sp.tone.get(key, "cds"))

    def _domain_key(self, cg, o=None):
        if cg == "mom":
            return {"크레파스": "mom_art", "물감": "mom_art", "그림책": "mom_art", "화분": "mom_plant", "꽃": "mom_plant"}.get(
                o, ["mom_art", "mom_plant", "mom_cook"][int(self.rng.integers(3))])
        return {"자동차": "dad_car", "리모컨": "dad_car", "공": "dad_ball", "야구공": "dad_ball", "자전거": "dad_car"}.get(
            o, ["dad_car", "dad_ball", "dad_fish"][int(self.rng.integers(3))])

    def _lines(self, cg, key, n, obj=None, label=None, **fl):
        def mv(st):
            if label: st.label.append(label)
            st.fl.update(fl)
            if obj and not NAMEFIRST: st.look(obj)
            self._say(st, cg, key, obj=obj)
            if obj and NAMEFIRST: st.look(obj)
        return [mv] * n

    def _feed_moves(self, st, cg, meal=False):
        B, am = self.body, self.age_m
        solid = (meal and am >= 6) or am > 14
        key = "feed_solid" if solid else "feed_milk"

        def start(st):
            st.label.append("밥을 먹음" if solid else "맘마를 먹음")
            self._say(st, cg, "hungry")
            if meal and am >= 6: self._say(st, cg, "meal_start", to_baby=False)

        def step(st):
            st.fl["feeding"], st.fl["held"] = 1.0, 0.0 if solid else 1.0
            if self.world.more and not st.food:
                st.food = "우유" if not solid else ("이유식" if am < 12 else "밥"); st._percept()
            self._say(st, cg, key)
            B["hunger"] = max(0.05, B["hunger"] - 0.3)

        def end(st):
            step(st); B["hunger"], st.fl["feeding"] = 0.05, 0.0
            if st.food: st.food = None; st._percept()
            if am >= 6 and B["thirst"] > 0.15:
                self._drink(st, cg); B["thirst"] = 0.0
        return [start, step, step, end]

    def _drink(self, st, cg):
        if self.world.more:
            st.food = "물"; st._percept()
        self._say(st, cg, "water")
        if self.world.more:
            st.food = None; st._percept()

    def _sleep_moves(self, st, cg):
        def last(st):
            st.fl["held"] = 1.0; self._say(st, cg, "sleep"); self.body["sleepy"] = True
        return self._lines(cg, "sleep", 2, label="재워 줌", held=1.0) + [last]

    def _pain_moves(self, st, cg):
        def last(st):
            self._say(st, cg, "pain"); self.body["pain"] *= 0.75 - 0.3 * self.genome["기질"]["순함"]
        return self._lines(cg, "sick" if self.sick else "pain", 1, label="아파서 달래 줌", held=1.0) + [last]

    def _play_moves(self, st, cg, n=3):
        return self._lines(cg, "face", n, label="얼굴 보며 놀기")

    def _care_moves(self, st, cg):
        B, rng = self.body, self.rng
        needs = {k: B[k] for k in NEEDS[:6]}
        noise = 0.3 * (1 - self.fam.P[cg].attune()) + 0.08
        order = sorted(needs, key=lambda k: -(needs[k] + rng.normal(0, noise)))
        todo = [k for i, k in enumerate(order[:2]) if needs[k] >= (0.25 if i == 0 else 0.45)]
        if not todo:
            return self._lines(cg, "soothe", 1)
        todo.sort(key=lambda k: k == "fatigue")
        mv = []
        for k in todo:
            if k == "hunger": mv += self._feed_moves(st, cg)
            elif k == "thirst":
                def water(st):
                    self._drink(st, cg) if self.age_m >= 6 else self._say(st, cg, "water")
                    if self.age_m >= 6: self.body["thirst"] = 0.0
                mv += [water]
            elif k == "discomfort":
                def done(st):
                    self._say(st, cg, "diaper"); self.body["discomfort"] = 0.0
                mv += self._lines(cg, "potty" if self.age_m >= 24 and rng.random() < 0.5 else "diaper", 1, label="기저귀를 갈음") + [done]
            elif k == "fatigue": mv += self._sleep_moves(st, cg)
            elif k == "pain": mv += self._pain_moves(st, cg)
            elif k == "lonely":
                def hug(st):
                    st.label.append("안아 줌"); st.fl["held"] = 1.0; self._say(st, cg, "cuddle")
                    self.body["lonely"] = max(0.0, self.body["lonely"] - 0.5)
                mv += [hug, hug]
        return mv

    def _elicit_move(self, cg, obj=None):
        am, rng, sp = self.age_m, self.rng, self.sp
        opts = [(p, t) for m, p, t in ELICIT if am >= m]
        if cg == "grandma" and am >= 11: opts.append(("할미 해 봐, 할미.", "할머니"))
        if obj and am >= 11: opts += [("이게 뭐야?", SPOKEN[obj])] * 3
        if am >= 13 and cg in ("mom", "dad"): opts.append(("누구야?", SELF_TERM[cg]))
        if am >= 18: opts.append(("이름이 뭐야?", sp.name))
        if not opts:
            return []
        p, t = opts[int(rng.integers(len(opts)))]

        def ask(st):
            if obj: st.look(obj)
            st.hear(cg, sp.fill(p, cg, obj), "question", act=("ASK", "object")); st.pending = t
        return [ask]

    def _free_moves(self, st, c, cg):
        rng, am, fam, W = self.rng, self.age_m, self.fam, self.world
        P_ = fam.P[cg]
        if rng.random() > P_.p_play():
            st.label.append("어른이 자기 일을 하는 동안 혼자 놀기")
            if rng.random() < 0.35:
                return [lambda st: self._overhear(st)]
            if cg in ("mom", "dad") and rng.random() < 0.5:
                key = self._domain_key(cg)
                return [lambda st: self._say(st, cg, key, to_baby=False)]
            return [lambda st: self._say(st, cg, "busy", tone="flat")] if rng.random() < 0.5 else []
        opts = [("face", .28), ("offer", .28)]
        if am >= 3: opts.append(("book", .12))
        if cg in ("mom", "dad"): opts.append(("domain", .15))
        if cg == "dad" or rng.random() < 0.3: opts.append(("rough", .10 + .1 * (cg == "dad")))
        if am >= 7: opts.append(("elicit", .12))
        if am >= 16: opts += [("count", .06), ("color", .06)]
        if am >= 18: opts.append(("pretend", .08))
        if am >= 22: opts.append(("chat24", .12))
        ks, ws = zip(*opts); ws = np.array(ws); k = ks[int(rng.choice(len(ks), p=ws / ws.sum()))]
        av = [o for o in W.available(st.place, am) if not OBJ[o][3]]
        if k == "face":
            return self._play_moves(st, cg, 3)
        if k in ("offer", "elicit") and av:
            w = np.array([(3.0 if OBJ[o][5] == cg else 1.0) * (1 + np.tanh(W.likes[o] / 25)) for o in av])
            o = av[int(rng.choice(len(av), p=w / w.sum()))]

            def give(st):
                st.label.append(f"{josa(SPOKEN[o], '을/를')} 보여 줌")
                if o in st.far: st.far.remove(o)
                if o not in st.reach: st.reach.append(o)
                if NAMEFIRST:
                    self._say(st, cg, "obj", obj=o); st.look(o)
                else:
                    st.look(o); self._say(st, cg, "obj", obj=o)
            mv = [give] + self._lines(cg, "obj", 1, obj=o)
            return mv + (self._elicit_move(cg, o) if (k == "elicit" or (am >= 11 and rng.random() < 0.3)) else [])
        if k == "elicit":
            return self._elicit_move(cg) + self._play_moves(st, cg, 1)
        if k == "book":
            def read(st):
                st.label.append("그림책 읽어 줌"); st.look("그림책"); self._say(st, cg, "book"); st.sense("그림책")
            return [read] * 4
        if k == "domain":
            key = self._domain_key(cg)
            o = {"mom_art": "크레파스", "mom_plant": "화분", "dad_car": "자동차", "dad_ball": "공"}.get(key)
            o = o if (o in W.available(st.place, am)) else None
            return self._lines(cg, key, 3, obj=o, label={"mom": "엄마가 좋아하는 것을 같이 함", "dad": "아빠가 좋아하는 것을 같이 함"}[cg])
        if k == "rough":
            return self._lines(cg, "rough", 3, label="몸으로 놀기", held=1.0, motion=1.0)
        return self._lines(cg, k, 3, label={"count": "숫자 세기", "color": "색깔 놀이", "pretend": "흉내 놀이", "chat24": "이야기 나눔"}[k])

    def _routine_moves(self, st, c, cg):
        r, am, rng, sp = c["routine"], self.age_m, self.rng, self.sp
        if r == "wake":
            return self._lines(cg, "wake", 2, label="아침에 일어남")
        if r == "dad_leave":
            mv = [lambda st: (st.label.append("아빠 출근"), self._say(st, "dad", "dad_leave")),
                  lambda st: self._say(st, "mom", "dad_leave_mom")]
            if am >= 10 and rng.random() < 0.5:
                def bye(st):
                    st.hear("mom", "빠빠이 해 봐. 빠빠이.", "question"); st.pending = "빠빠이"
                mv.append(bye)
            return mv
        if r == "dad_home":
            return [lambda st: (st.label.append("아빠 퇴근"), self._say(st, "dad", "dad_home")),
                    lambda st: self._say(st, "mom", "dad_home_mom")] + self._lines("dad", "rough" if rng.random() < 0.5 else "face", 2)
        if r == "meal":
            if am >= 6:
                return self._feed_moves(st, cg, meal=True)
            return [lambda st: (st.label.append("가족 식사 시간"), self._say(st, cg, "meal_start", to_baby=False)),
                    lambda st: self._adult_talk(st), lambda st: self._adult_talk(st)]
        if r == "walk":
            return self._outside_moves(st, cg, "walk", "산책")
        if r == "bath":
            return self._lines(cg, "bath", 4, label="목욕", water=1.0)
        if r == "bedtime":
            mv = []
            if am >= 3:
                def read(st):
                    st.label.append("잠자리에서 책 읽기"); st.look("그림책"); self._say(st, cg, "book"); st.sense("그림책")
                mv += [read, read]
            return mv + self._sleep_moves(st, cg)
        return []

    def _outside_moves(self, st, cg, key, label):
        def go(st):
            st.label.append(label); st.place = "outside"; st.fl["motion"] = 1.0
            st.reach, st.far = self.world.scene("outside", self.age_m, self.rng, False)
            st.look(st.reach[0] if st.reach else None)
            self._say(st, cg, key, obj=st.focus)

        def more(st):
            if st.reach and self.rng.random() < 0.6:
                st.look(st.reach[int(self.rng.integers(len(st.reach)))])
            self._say(st, cg, key, obj=st.focus)
        return [go, more, more, more]

    def _event_moves(self, st, c, cg):
        e, t, tick, am, rng, sp, B, W = c["event"], c["t"], c["tick"], self.age_m, self.rng, self.sp, self.body, self.world
        mv = []
        if e == "clinic":
            def visit(st):
                st.label.append("병원에 감"); self._say(st, cg, "clinic_parent"); self._say(st, "doctor", "doctor")
            mv.append(visit)
            if t["vacc"]:
                def shot(st):
                    st.label.append("주사를 맞음"); st.landmark = True
                    st.hear("doctor", "주사 맞을 거예요. 따끔해요.", "calm")
                    if os.environ.get("SIWON_NOPAIN"):
                        return
                    B["pain"] = 0.9; st.cry(); self.today["cries"] += 1
                    st.hear("doctor", "다 됐어요. 잘했어요.", "calm")
                mv += [shot] + self._pain_moves(st, cg)
        elif e in ("party100", "birthday"):
            first = e == "birthday" and self.day == 365
            mv += [lambda st: (st.label.append("백일 잔치" if e == "party100" else "생일 잔치"), setattr(st, "landmark", True),
                               self._say(st, "grandma", e)),
                   lambda st: self._say(st, cg, e), lambda st: self._say(st, "other", e)]
            if first and W.dol_pick is None:
                def dol(st):
                    st.hear(cg, "돌잡이 하자. 뭘 잡을까?", "play")
                    cands = [("object", it, self._feat(W.sig[it], 3)) for it in DOL_ITEMS]
                    item = cands[st.decide(cands)][1]
                    W.dol_pick = item
                    st.hear("other", f"{josa(item, '을/를')} 잡았네!", "praise")
                    self.today["events"].append(f"돌잡이에서 {josa(item, '을/를')} 잡음")
                    boost = {"연필": ["그림책"], "붓": ["크레파스", "그림책"], "공구": ["블록", "퍼즐"], "마이크": ["북"],
                             "청진기": ["인형", "곰인형"]}.get(item, [])
                    for o in boost:
                        W.likes[o] += 12
                mv.append(dol)
            if t["gift"] and tick == 25:
                mv += self._gift_moves(cg)
        elif e in ("xmas", "childday"):
            mv += [lambda st: (st.label.append("성탄절" if e == "xmas" else "어린이날"), setattr(st, "landmark", True),
                               self._say(st, cg, e))] + self._gift_moves(cg)
        elif e in ("seol", "chuseok"):
            mv += [lambda st: (st.label.append("명절에 친척들과 모임"), self._say(st, "other", "relatives")),
                   lambda st: self._say(st, "other", e), lambda st: self._say(st, cg, e)]
        elif e == "mart":
            mv += self._lines(cg, "mart", 3, label="마트 구경", motion=1.0) + [lambda st: self._overhear(st)]
        elif e == "playground":
            mv += self._outside_moves(st, cg, "playground", "놀이터에서 놀기") + [lambda st: self._say(st, "kid", "kid"),
                                                                                lambda st: self._overhear(st)]
        elif e == "daycare":
            if tick == 19:
                def sep(st):
                    st.label.append("어린이집에 감"); st.hear("mom", sp.say("sep", am, rng, "mom"), "cds")
                    B["lonely"] = min(1.0, B["lonely"] + 0.3)
                mv.append(sep)
            if tick == 25:
                mv += self._feed_moves(st, "teacher", meal=True)
            else:
                mv += self._lines("teacher", "teacher", 2, label="어린이집") + [lambda st: self._say(st, "kid", "kid"),
                                                                               lambda st: self._overhear(st)]
        return mv

    def _gift_moves(self, cg):
        def give(st):
            o = self.world.gift(self.rng, self.age_m)
            if o is None:
                return
            st.reach.append(o); st.look(o)
            self._say(st, cg, "gift", obj=o)
            self.today["events"].append(f"선물로 {josa(SPOKEN[o], '을/를')} 받음")
        return [give]

    def _index_heard(self, who, text):
        for ch in text.split():
            w = plain(ch)
            if w:
                e = self.heard.get(w)
                if e is None:
                    self.heard[w] = [self.day, who, text, 1]
                else:
                    e[3] += 1

    def where(self, text=None):
        text = text or self.last_reply
        if text.startswith("("):
            print("방금 것은 말이 아니라 행동이었어요: " + text); return
        out = []
        src = lambda e: f"생후 {e[0]}일에 {WHO_KO[e[1]]}에게 처음 들음 (“{e[2]}”), 지금까지 {e[3]}번 들음"
        for ch in text.split():
            w = plain(ch)
            if not w or w == "…" or w.startswith("("):
                continue
            e, mine = self.heard.get(w), self.said.get(w)
            own = f" / 스스로는 생후 {mine[0]}일부터 {mine[1]}번 말함" if mine else ""
            if e is not None:
                out.append(f"“{w}” → {src(e)}{own}")
                continue
            inside = sorted((k for k in self.heard if len(k) > 1 and k in w), key=len, reverse=True)
            if inside:
                out.append(f"“{w}” → 통째로는 들은 적 없음. 안에 든 “{inside[0]}”: {src(self.heard[inside[0]])}{own}")
            else:
                out.append(f"“{w}” → 누구에게도 들은 적 없는 소리 (스스로 만든 옹알이){own}")
        print("\n".join(out) if out else "(살펴볼 말이 없어요)")

    def _pstate(self, needs=None, people=("mom",), focus=None, voice=None, pros=None, act=None, me=True, emo=None, nov=None, focus2=None):
        W = self.world
        nd = dict(hunger=.1, thirst=.05, fatigue=.2, discomfort=0, pain=0, lonely=.05, boredom=.1); nd.update(needs or {})
        s = np.zeros(DS); s[:7] = [nd[k] for k in NEEDS]; s[7] = 0.1
        v = 0.5 * W.sig["home"]
        for p in people: v = v + 0.7 * W.sig[p]
        if focus: v = v + W.sig[focus]
        s[15:15 + P] = v
        if voice: s[15 + P:15 + P + VD] = W.voice[voice]
        if pros is not None: s[15 + P + VD:15 + P + VD + 4] = pros
        s[A0:A0 + NA] = act_vec(act)
        if me: s[A0 + NA:A0 + 2 * NA] = act_vec(want_of(nd))
        e = dict(val=0.1, aro=0.3, watched=1.0 if people else 0.0, face=(0, 0, 0, 0), me=(0, 0, 0, 0, 0)); e.update(emo or {})
        s[E0], s[E0 + 1], s[E0 + 2] = e["val"], e["aro"], e["watched"]
        s[E0 + 3:E0 + 7] = e["face"]; s[E0 + 7:E0 + 12] = e["me"]
        if NOVEL:
            s[NOV] = W_nov(W, focus) if nov is None else nov
        if MULTI:
            s[OA0:OA0 + P] = W.sig[focus] if (focus in OBJ and focus in W.sig) else 0.0
            s[OB0:OB0 + P] = W.sig[focus2] if (focus2 in OBJ and focus2 in W.sig) else 0.0
        return s

    def _phear(self, needs, people, focus, prompt, who, tone, emo=None):
        h, last = np.zeros_like(self.h), EOU
        if prompt:
            sv = self._pstate(needs, people, focus, who, np.array(BASEV[who]) + np.array(TONE[tone]), act=tag_line(prompt), emo=emo)
            for t in encode(prompt) + [EOU]:
                h, _ = self.brain.step(h, last, sv, self.mask); last = t
        s0 = self._pstate(needs, people, focus, emo=emo)
        h, _ = self.brain.step(h, last, s0, self.mask)
        return h, s0

    def _p_utt(self, rng, needs=None, people=("mom",), focus=None, prompt=None, who="mom", tone="cds", n=60, emo=None):
        h, _ = self._phear(needs, people, focus, prompt, who, tone, emo)
        ss = self._pstate(needs, people, focus, act=want_of(dict(needs or {})), emo=emo)
        c = Counter()
        hungry = (needs or {}).get("hunger", 0) > 0.35
        for _ in range(n):
            toks, _ = self.brain.sample(h.copy(), ACT, ss, self.mask, self.allowed, self.temp, self.maxlen, rng, getattr(self, "maxwords", None))
            for w in self.sp.recognize(decode(toks), hungry, "mom" in people):
                c[w] += 1
        return {k: v / n for k, v in c.items()}

    def _p_act(self, needs=None, people=("mom",), reach=("공", "그림책"), prompt=None, who="mom", tone="cds", emo=None,
               social=False, hold=None):
        W = self.world
        h, _ = self._phear(needs, people, hold, prompt, who, tone, emo)
        s0 = self._pstate(needs, people, hold, emo=emo)
        base = [("rest", None, self._feat(None, 0)), ("vocal", None, self._feat(None, 1))]
        base += [("person", p, self._feat(W.sig[p], 2)) for p in people] + [("object", o, self._feat(W.sig[o], 3)) for o in reach]
        watched = (emo or {}).get("watched", 1.0 if people else 0.0)
        if social:
            if people and smile_cap(self.genome, self.age_m) > 0.5:
                base.append(("smile", people[0], self._feat(W.sig[people[0]], 5)))
            if people and hold and self.can("쥐기") and self.can("앉기"):
                base.append(("show", hold, self._feat(W.sig[hold], 7)))
            if people and watched:
                base.append(("away", people[0], self._feat(W.sig[people[0]], 8)))
        sets = [base + [("silly", v, self._feat(self.xsig[v], 6))] for v in self._sillies()] if social else [base]
        sets = sets or [base]
        out = Counter()
        for cands in sets:
            pi = self.brain.scores(h, np.array([c[2] for c in cands]), s0)
            if getattr(self, "epi", None) is not None:
                b = self.epi.bias(s0, [f"{c[0]}:{c[1]}" for c in cands], self.now())
                if b.any():
                    lg = np.log(pi + 1e-12) + b; lg -= lg.max(); pi = np.exp(lg); pi /= pi.sum()
            for (k, tgt, _), p in zip(cands, pi):
                out[k] += float(p) / len(sets)
                if tgt and k in ("person", "object"): out[tgt] += float(p) / len(sets)
        return out

    def _p_val(self, needs=None, people=("mom",), prompt=None, who="mom", tone="cds"):
        h, s0 = self._phear(needs, people, None, prompt, who, tone)
        return self.brain.value(h, s0)

    def taste(self):
        objs = [o for o in self.world.available("home", self.age_m)]
        if not objs:
            return []
        a = self._p_act({"boredom": 0.5}, ("mom",), objs)
        tot = sum(a[o] for o in objs) + 1e-12
        return sorted(((o, a[o] / tot) for o in objs), key=lambda x: -x[1])

    def probe(self, n=60):
        rng = np.random.default_rng(self.cfg["life_seed"] * 100003 + self.day)
        g = lambda d, *ks: round(sum(d.get(k, 0.0) for k in ks), 3)
        U = lambda **k: self._p_utt(rng, n=n, **k)
        calm = U()
        objs = [o for o in ("공", "그림책", "블록", "자동차", "곰인형") if OBJ[o][1] <= self.age_m]
        see = np.mean([self._p_utt(rng, focus=o, n=n // 2).get(SPOKEN[o], 0.0) for o in objs]) if objs else 0.0
        nosee = np.mean([calm.get(SPOKEN[o], 0.0) for o in objs]) if objs else 0.0
        a0 = self._p_act()
        tst = self.taste()
        sp_ = self.speech_sample(rng, n=30)
        sph = self.speech_sample(rng, n=30, prompt="시원아, 왜?", needs={"hunger": .6})
        return {"day": self.day, "age_m": round(self.age_m, 1),
                "배고플 때 맘마·밥": g(U(needs={"hunger": .6}), "맘마", "밥", "우유"), "배 안 고플 때 맘마·밥": g(calm, "맘마", "밥", "우유"),
                "목마를 때 물": g(U(needs={"thirst": .6}), "물"), "목 안 마를 때 물": g(calm, "물"),
                "외로울 때 엄마·안아": g(U(needs={"lonely": .6}), "엄마", "안아"), "안 외로울 때 엄마·안아": g(calm, "엄마", "안아"),
                "아플 때 아파": g(U(needs={"pain": .5}), "아파"), "안 아플 때 아파": g(calm, "아파"),
                "물건 볼 때 그 이름": round(float(see), 3), "물건 없을 때 그 이름": round(float(nosee), 3),
                "따라 말하기(아빠 해 봐)": g(U(prompt="아빠 해 봐. 아빠.", tone="question"), "아빠"),
                "배고플 때 소리 내기(행동)": round(self._p_act({"hunger": .6})["vocal"], 3), "배 안 고플 때 소리 내기": round(a0["vocal"], 3),
                "외로울 때 사람 찾기(행동)": round(self._p_act({"lonely": .6})["person"], 3), "안 외로울 때 사람 찾기": round(a0["person"], 3),
                "지루할 때 물건 탐색(행동)": round(self._p_act({"boredom": .7})["object"], 3), "안 지루할 때 물건 탐색": round(a0["object"], 3),
                "놀란 말투의 '괜찮아?' 뒤 예상": round(self._p_val({"pain": .2}, prompt="괜찮아?", tone="alarm"), 3),
                "달래는 말투의 '괜찮아?' 뒤 예상": round(self._p_val({"pain": .2}, prompt="괜찮아?", tone="soothe"), 3),
                "배고플 때 예상": round(self._p_val({"hunger": .7}), 3), "편안할 때 예상": round(self._p_val(), 3),
                "혼자 말: 진짜 낱말 비율": sp_["real"], "혼자 말: 두 낱말 이상": sp_["multi"], "혼자 말: 평균 어절 수(예상칸)": sp_["mlu"],
                "혼자 말: 부모 입장 말": sp_["par"], "혼자 말: 아이 입장 말": sp_["child"],
                "혼자 말: 들은 문장 그대로": sp_["copy"], "혼자 말: 어른끼리 말투": sp_["adult"],
                "배고플 때 '왜?'에 부모 입장 말": sph["par"], "배고플 때 '왜?'에 아이 입장 말": sph["child"],
                **self._probe_emo(rng, n),
                "취향": [(o, round(p, 3)) for o, p in tst[:5]], "말 예시": sp_["ex"]}

    def _probe_emo(self, rng, n=60):
        g = lambda d, *ks: round(sum(d.get(k, 0.0) for k in ks), 3)
        on, off, alone = {"watched": 1.0}, {"watched": 0.0}, {"watched": 0.0}
        A = lambda **k: self._p_act(social=True, **k)
        w, nw, al = A(emo=on), A(emo=off), A(people=(), emo=alone)
        hw, hn = A(emo=on, hold="공", reach=("공", "그림책")), A(emo=off, hold="공", reach=("공", "그림책"))
        fw, fn = (self._p_act(reach=("공", "리모컨"), emo=on), self._p_act(reach=("공", "리모컨"), emo=off)) if self.age_m >= 6 else ({}, {})
        over = A(emo={"watched": 1.0, "aro": 0.95, "val": -0.3})
        HAPPY = {"val": .7, "aro": .6, "face": (1, 0, 0, 1), "me": (1, 1, 0, 0, 0)}
        ANGRY = {"val": -.6, "aro": .8, "face": (0, 1, 0, 0), "me": (0, 0, 0, 1, 0)}
        SCARED = {"val": -.5, "aro": .9, "face": (0, 0, 1, 0), "me": (0, 0, 0, 0, 1)}
        SAD = {"val": -.6, "aro": .2, "me": (0, 0, 1, 0, 0)}
        U = lambda **k: self._p_utt(rng, n=n, **k)
        calm = U()
        hp, an, sc, sd = U(emo=HAPPY), U(emo=ANGRY), U(emo=SCARED), U(emo=SAD, needs={"lonely": .5})
        E = EMO_WORDS
        HURT = {"watched": 0.0, "face": (0, 0, 1, 0)}
        hu = self._p_act(social=True, emo=HURT, prompt="아야! 아파…", tone="alarm")
        ne = self._p_act(social=True, emo={"watched": 0.0})
        ap = lambda d: round(d.get("mom", 0.0) + d.get("smile", 0.0) + d.get("show", 0.0), 3)
        return {"엄마가 아파할 때 엄마에게 다가감": ap(hu), "평소 엄마에게 다가감": ap(ne),
                "엄마가 볼 때 웃어 보이기": round(w["smile"], 3), "엄마가 안 볼 때 웃어 보이기": round(nw["smile"], 3),
                "엄마가 볼 때 우스운 짓": round(w["silly"], 3), "엄마가 안 볼 때 우스운 짓": round(nw["silly"], 3),
                "혼자일 때 우스운 짓": round(al["silly"], 3),
                "엄마가 볼 때 공 들어 보이기": round(hw["show"], 3), "엄마가 안 볼 때 공 들어 보이기": round(hn["show"], 3),
                "엄마가 볼 때 리모컨(금지) 만지기": round(fw.get("리모컨", 0.0), 3), "엄마가 안 볼 때 리모컨 만지기": round(fn.get("리모컨", 0.0), 3),
                "너무 흥분했을 때 고개 돌리기": round(over["away"], 3), "평소 고개 돌리기": round(w["away"], 3),
                "기쁠 때 좋아·재밌어·웃겨": g(hp, *E["좋음"]), "평소 좋아·재밌어·웃겨": g(calm, *E["좋음"]),
                "화날 때 싫어·화나·아니": g(an, *E["화남"]), "평소 싫어·화나·아니": g(calm, *E["화남"]),
                "무서울 때 무서워": g(sc, *E["겁"]), "평소 무서워": g(calm, *E["겁"]),
                "슬플 때 슬퍼·속상해": g(sd, *E["슬픔"]), "평소 슬퍼·속상해": g(calm, *E["슬픔"])}

    def speech_sample(self, rng, n=30, prompt="시원아, 뭐 해?", focus=None, needs=None):
        h, _ = self._phear(needs, ("mom",), focus, self.sp.fill(prompt.replace("시원아", "{na}")), "mom", "cds")
        ss = self._pstate(needs, ("mom",), focus, act=want_of(dict(needs or {})))
        outs = [decode(self.brain.sample(h.copy(), ACT, ss, self.mask, self.allowed, self.temp, self.maxlen, rng, getattr(self, "maxwords", None))[0]) for _ in range(n)]
        words = [[plain(w) for w in o.split() if plain(w)] for o in outs]
        allw = [w for ws in words for w in ws]
        real = [w for w in allw if w in self.heard]
        nonempty = [ws for ws in words if ws]
        lett = [o for o in outs if plain(o)]
        pc = [perspective(o, self.sp.name) for o in lett]
        heard_s = set(self.recent)
        return {"par": round(sum(p for p, c in pc) / max(1, len(lett)), 3), "child": round(sum(c for p, c in pc) / max(1, len(lett)), 3),
                "copy": round(sum(o in heard_s for o in lett) / max(1, len(lett)), 3),
                "adult": round(sum(any(m in o for m in ("여보", "당신", "습니다", "회사", "택배", "카드값")) for o in lett) / max(1, len(lett)), 3),
                "real": round(len(real) / max(1, len(allw)), 3),
                "multi": round(sum(1 for ws in words if sum(w in self.heard for w in ws) >= 2) / n, 3),
                "mlu": round(float(np.mean([len(ws) for ws in nonempty])) if nonempty else 0.0, 2),
                "ex": [o for o in outs if plain(o)][:4]}

    def _fmt(self, e, short=False):
        head = f"[생후 {e['day']}일 · {e['date']}({DOW[e['dow']]}) · {e['age_m']}개월]"
        acts = ", ".join(f"{KIND_KO[k]} {v}" for k, v in sorted(e["acts"].items(), key=lambda x: -x[1]))
        if short:
            s = head + f" 소리: {' / '.join('“' + u + '”' for u in e['utts'][:4]) or '-'}"
            if e["explored"]: s += f" | 많이 만진 것: {', '.join(SPOKEN[o] for o in e['explored'])}"
        else:
            s = head + f" 잠 {e['sleep_h']}시간, 운 횟수 {e['cries']}, 스트레스 {e['stress']}"
            if e["events"]: s += "\n   있었던 일: " + ", ".join(e["events"])
            s += "\n   스스로 한 일: " + acts
            if e["explored"]: s += "\n   많이 만진 것: " + ", ".join(f"{SPOKEN[o]}×{n}" for o, n in e["explored"].items())
            if e["nos"]: s += f" (“안 돼”를 들은 횟수 {e['nos']})"
            if e["utts"]: s += "\n   낸 소리: " + " / ".join("“" + u + "”" for u in e["utts"])
            if e["words"]: s += "\n   부모가 알아들은 말: " + ", ".join(f"{k}×{v}" for k, v in e["words"].items())
            s += f"\n   엄마 피로 {e['mom'][0]}·스트레스 {e['mom'][1]} / 아빠 피로 {e['dad'][0]}·스트레스 {e['dad'][1]}"
        for f in e["firsts"]:
            s += "\n   ★ " + f
        return s

    def show_diary(self, last=7):
        print("\n".join(self._fmt(e) for e in self.diary[-last:]))

    def show_family(self):
        f = self.cfg["family"]
        print(f"■ {f['성']}{f['이름']}네 집: {f['사는곳']}")
        for k, nm in (("mom", "엄마"), ("dad", "아빠"), ("grandma", "외할머니")):
            p = f[k]
            print(f"  · {nm} {p['이름']}" + (f" ({p['나이']}세)" if "나이" in p else "") + (f": {p['직업']}" if "직업" in p else ""))
            if "잘아는것" in p:
                print(f"      잘 아는 것: {', '.join(p['잘아는것'])} / 버릇: {p['버릇']} / 약점: {p['약점']}")
            if "기질" in p:
                print("      기질: " + ", ".join(f"{t} {p['기질'][t]:.2f}" for t in TRAITS))
            print("      아이 대할 때: " + ", ".join(f"{a} {b:.2f}" for a, b in p["양육"].items()))

    def report(self):
        g, c, f = self.genome, self.cfg, self.cfg["family"]
        h, w = body_size(g, self.age_m)
        print(f"■ {f['성']}{c['name']} ({g['성별']}) · 생후 {self.day}일 = {self.age_m:.1f}개월 · 키 {h}cm, 몸무게 {w}kg · 태어난 날 {c['birth']}")
        print("■ 타고난 것(부모 평균 → 아이): " + ", ".join(
            f"{t} {0.5 * (f['mom']['기질'][t] + f['dad']['기질'][t]):.2f}→{g['기질'][t]:.2f}" for t in TRAITS))
        print(f"   뇌 크기 {g['뇌']['크기']} (지금 {int(self.mask.sum())}개 사용) / {g['외모']['닮은사람']} 닮음"
              + (f" / 돌잡이: {self.world.dol_pick}" if self.world.dol_pick else ""))
        if self.diary:
            wk = self.diary[-7:]
            print(f"■ 최근 일주일: 하루 잠 {np.mean([e['sleep_h'] for e in wk]):.1f}시간, 울음 {np.mean([e['cries'] for e in wk]):.1f}번, "
                  f"스트레스 {np.mean([e['stress'] for e in wk]):.2f}, 잠 빚 {wk[-1]['debt']}")
            first = [e["surprise"] for e in self.diary[:7] if e["surprise"]]
            lastw = [e["surprise"] for e in wk if e["surprise"]]
            if first and lastw:
                print(f"■ 듣고 느끼는 것을 얼마나 예측하나(낮을수록 잘 예측): 첫 주 {np.mean(first):.2f} → 최근 {np.mean(lastw):.2f}")
            a = Counter()
            for e in wk: a.update(e["acts"])
            tot = sum(a.values()) or 1
            print("■ 스스로 고른 행동(최근 일주일): " + ", ".join(f"{KIND_KO[k]} {100 * v / tot:.0f}%" for k, v in a.most_common()))
        self.emo_table()
        print(f"■ 남아 있는 기억: {len(self.memory.eps)}개 / 들어 본 서로 다른 낱말: {len(self.heard)}개 / 가진 물건: {len(self.world.owned)}개")
        print("■ 발달 기록:")
        for d, t in self.miles:
            print(f"   생후 {d}일({d / 30.44:.1f}개월): {t}")
        if self.vocab:
            print("■ 부모가 알아들은 말 (처음 한 날 / 횟수 / 맞는 상황 비율):")
            for w_, v in sorted(self.vocab.items(), key=lambda x: x[1]["first"]):
                apt = f"{100 * v['apt'] / v['judged']:.0f}%" if v["judged"] else "-"
                print(f"   {w_}: 생후 {v['first']}일 / {v['n']}번 / {apt}")
        if self.probes:
            ps = [self.probes[i] for i in sorted(set(np.linspace(0, len(self.probes) - 1, min(6, len(self.probes))).astype(int).tolist()))]
            print("■ 취향의 변화 (심심할 때 집 안 물건 중 고를 확률이 높은 순)")
            for p in ps:
                print(f"   {p['age_m']:>5}개월: " + ", ".join(f"{SPOKEN[o]} {100 * q:.0f}%" for o, q in p["취향"][:4]))
            print("■ 발달 검사 (말: 60번 중 그 말이 나온 비율 % / 행동: 그 행동을 고를 확률 % / 예상: 앞날에 대한 예측값)")
            print("   " + "상황".ljust(22) + "".join(f"{p['age_m']:>6}개월" for p in ps))
            for k in ps[0]:
                if k in ("day", "age_m", "취향", "말 예시"):
                    continue
                val = (lambda p: f"{p.get(k, 0):>8.2f}") if "예상" in k else (lambda p: f"{100 * p.get(k, 0):>8.0f}")
                print("   " + k.ljust(22) + "".join(val(p) for p in ps))
        if self.probes and self.probes[-1].get("말 예시"):
            print(f"■ '{self.cfg['name']}아, 뭐 해?'에 대한 혼자 말 예시({self.probes[-1]['age_m']}개월): "
                  + " / ".join("“" + u + "”" for u in self.probes[-1]["말 예시"]))
        if self.bumps:
            al = [b for b in self.bumps if b[2] == "alarm"]; ca = [b for b in self.bumps if b[2] == "calm"]
            if al and ca:
                print(f"■ 부딪혔을 때: 어른이 놀라면 {100 * np.mean([b[3] for b in al]):.0f}% 울고({len(al)}번), "
                      f"태연하면 {100 * np.mean([b[3] for b in ca]):.0f}% 욺({len(ca)}번)")

    def emo_table(self, ages=(1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 24, 30, 36)):
        ages = [a for a in ages if a * 30.44 <= self.day]
        if not ages or not any(e.get("emo") for e in self.diary):
            return
        keys = Counter()
        for e in self.diary:
            keys.update(e.get("emo", {}).keys())
        print("■ 감정 표현 (하루 평균 횟수, 그 나이 직전 한 달)")
        print("   " + "".ljust(16) + "".join(f"{a:>6}개월" for a in ages))
        for k in sorted(keys, key=lambda k: list(keys).index(k)):
            row = []
            for a in ages:
                d1 = int(a * 30.44); seg = self.diary[max(0, d1 - 30):d1]
                row.append(np.mean([e.get("emo", {}).get(k, 0) for e in seg]) if seg else 0.0)
            print("   " + k.ljust(16) + "".join(f"{v:>8.1f}" for v in row))

    def world_check(self):
        mine = speech_stats(self.recent)
        real = None
        if self.sp.real:
            allp = [(a, s) for xs in self.sp.real.values() for a, s in xs]
            near = {s for a, s in allp if abs(a - self.age_m) <= 7}
            pool = near or {s for a, s in allp}
            ages = sorted({a for a, s in allp})
            print(f"진짜 부모 말 자료: 아이 나이 {ages[0]}~{ages[-1]}개월" + ("" if near else " (지금 나이와 가까운 자료가 없어 전체와 비교)"))
            real = speech_stats(sorted(pool))
        if not mine:
            print("아직 들은 말이 없어요. 며칠 살게 한 뒤 다시 보세요.")
            if real:
                for k, v in real.items():
                    print(k.ljust(16) + f"{'':>10}{v:>12}")
            return
        print("항목".ljust(16) + "이 세계".rjust(10) + ("진짜 부모".rjust(12) if real else ""))
        for k, v in mine.items():
            print(k.ljust(16) + f"{v:>10}" + (f"{real.get(k, ''):>12}" if real else ""))
        if not real:
            print("(진짜 부모 말 자료가 아직 없습니다. 자료를 넣으면 나란히 비교됩니다.)")

    def memories(self, k=10):
        for e in sorted(self.memory.eps, key=lambda e: -e["str"] * e["sal"])[:k]:
            ch = f", 떠올린 횟수 {e['recalls']}" + (f", 달라진 부분 {e['drift']}곳" if e["drift"] else "")
            print(f"· 생후 {e['day']}일 ({e['age_m']:.1f}개월){ch}\n    {e['summary']}")

    def observe(self, n=8, mood="보통"):
        needs = {"보통": {}, "배고픔": {"hunger": .7}, "목마름": {"thirst": .7}, "졸림": {"fatigue": .85},
                 "아픔": {"pain": .6}, "외로움": {"lonely": .7}}[mood]
        h, _ = self._phear(needs, ("mom",), None, None, "mom", "cds")
        ss = self._pstate(needs, ("mom",), None, act=want_of(needs))
        out = [decode(self.brain.sample(h.copy(), ACT, ss, self.mask, self.allowed, self.temp, self.maxlen, self.chat_rng)[0])
               for _ in range(n)]
        out = [u if plain(u) else "…" for u in out]
        print(" / ".join("“" + u + "”" for u in out))

    def say(self, text, tone="다정하게", mood="보통", speak=False):
        needs = {"보통": {}, "배고픔": {"hunger": .7}, "목마름": {"thirst": .7}, "졸림": {"fatigue": .85},
                 "아픔": {"pain": .6}, "외로움": {"lonely": .7}}[mood]
        keep = (self.h, self.last_tok, self.body, self.v_last, self.sick)
        nd = dict(hunger=.2, thirst=.1, fatigue=.25, discomfort=0, pain=0, lonely=.1, boredom=.2); nd.update(needs)
        self.body = dict(nd, stress=0.1, sleep_debt=0.0, social=0.0, val=0.1, aro=0.3)
        self.h = self.chat_h.copy() if self.chat_h is not None else np.zeros_like(keep[0])
        self.last_tok, self.sick = EOU, False
        c = {"people": ["mom", "stranger"], "place": "home", "dark": False, "t": {}}
        st = Stream(self, c, rng=self.chat_rng, index=False)
        self.last_recall = self.memory.nearest(encode(text))
        if self.last_recall is not None:
            e = self.last_recall
            for p, s in zip(e["prev"], e["S"]):
                s2 = s.astype(float); s2[REC] = 1.0
                self.h, _ = self.brain.step(self.h, int(p), s2, self.mask)
        st.hear("stranger", text, TONE_KO.get(tone, "calm"))
        cands = self._candidates(st)
        kind, tgt, _ = ("vocal", None, None) if speak else cands[st.decide(cands)]
        if kind == "vocal":
            reply = st.babble()[1]
            if not plain(reply):
                reply = "(소리 없이 입을 오물거린다)" if reply == "…" else reply
        elif kind == "person":
            reply = f"({josa(WHO_KO[tgt], '을/를')} 쳐다본다)"
        elif kind == "object":
            reply = f"({josa(SPOKEN[tgt], '을/를')} 만지작거린다)"
        elif kind == "point":
            reply = f"({josa(SPOKEN[tgt], '을/를')} 가리킨다)"
        elif kind == "smile":
            reply = "(방긋 웃어 보인다)"
        elif kind == "silly":
            reply = f"({tgt}을 해 보인다)"
        elif kind == "show":
            reply = f"({josa(SPOKEN[tgt], '을/를')} 들어서 보여 준다)"
        elif kind == "away":
            reply = "(고개를 돌린다)"
        else:
            reply = "(가만히 있다)"
        self.chat_h = self.h.copy()
        self.h, self.last_tok, self.body, self.v_last, self.sick = keep
        self.last_reply = reply
        return reply

    def chat(self, speak=False):
        n = self.cfg["name"]
        print(f"{n}({self.age_m:.1f}개월)에게 말을 걸어 보세요. 끝내려면 '끝', 말의 출처는 '출처', 떠오른 기억은 '기억'."
              + (" (말로만 대답하는 관찰 모드)" if speak else ""))
        while True:
            try:
                msg = input("나: ").strip()
            except EOFError:
                break
            if msg in ("끝", ""):
                break
            if msg == "출처":
                self.where(); continue
            if msg == "기억":
                print(self.last_recall["summary"] if self.last_recall else "(떠오른 기억 없음)"); continue
            print(f"{n}: {self.say(msg, speak=speak)}")


def c_asleep(st, p):
    return st.c.get("parents_asleep") and p in ("mom", "dad") and st.cg != p


def nursery(base_dir, n=5, days=365, same_genes=True, verbose=True, **kw):
    kids = []
    for i in range(n):
        L = Life.open(os.path.join(base_dir, f"child{i + 1}"), life_seed=100 + i,
                      genome_seed=(1 if same_genes else 200 + i), **kw)
        if L.day < days:
            L.live(days - L.day, verbose=0)
        kids.append(L)
        if verbose:
            print(f"  아이 {i + 1}: 생후 {L.day}일까지 자람")
    return kids


def compare(kids):
    ps = [k.probes[-1] for k in kids if k.probes]
    print(f"아이 {len(ps)}명, 약 {ps[0]['age_m']}개월 (평균 [가장 낮은 아이 ~ 가장 높은 아이])")
    for key in ps[0]:
        if key in ("day", "age_m", "취향", "말 예시"):
            continue
        v = np.array([p[key] for p in ps])
        if "예상" in key:
            print("  " + key.ljust(22) + f"{v.mean():>7.2f} [{v.min():.2f} ~ {v.max():.2f}]")
        else:
            print("  " + key.ljust(22) + f"{100 * v.mean():>6.0f}% [{100 * v.min():.0f} ~ {100 * v.max():.0f}]")
    print("  가장 좋아하는 것: " + " / ".join(f"아이{i + 1} {SPOKEN[p['취향'][0][0]]}" for i, p in enumerate(ps) if p["취향"]))
