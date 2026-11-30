import datetime as dt, os, json
import numpy as np
from .hangul import T_SENS, N_SENS, EOU

P, VD = int(os.environ.get("SIWON_P", "16")), 6
SHW = 0.5 if os.environ.get("SIWON_SHARP") == "1" else 1.0
PEOPLE = ["mom", "dad", "grandma", "teacher", "doctor", "other", "kid", "stranger", "tv"]
PLACES = ["home", "outside", "clinic", "daycare", "relatives", "mart"]
PLACE_KO = {"home": "집", "outside": "밖", "clinic": "병원", "daycare": "어린이집", "relatives": "할아버지 댁", "mart": "마트"}
WHO_KO = {"mom": "엄마", "dad": "아빠", "grandma": "외할머니", "teacher": "선생님", "doctor": "의사", "other": "어른",
          "kid": "친구", "stranger": "낯선 사람", "self": "나", "tv": "텔레비전"}
OBJ = {
    "모빌": ("home", 0, 6, 0, 1, None, "모빌", "소리"), "딸랑이": ("home", 0, 14, 0, 1, None, "딸랑이", "소리"),
    "곰인형": ("home", 0, 99, 0, 2, None, "곰", "역할"), "거울": ("home", 3, 99, 0, 2, None, "거울", "역할"),
    "공": ("home", 3, 99, 0, 3, "dad", "공", "움직임"), "그림책": ("home", 3, 99, 0, 5, "mom", "책", "그리기"),
    "블록": ("home", 6, 99, 0, 5, None, "블록", "만들기"), "북": ("home", 6, 99, 0, 3, None, "북", "소리"),
    "자동차": ("home", 6, 99, 0, 3, "dad", "빵빵", "움직임"), "컵": ("home", 6, 99, 0, 1, None, "컵", "역할"),
    "숟가락": ("home", 6, 99, 0, 1, None, "숟가락", "역할"), "인형": ("home", 9, 99, 0, 2, None, "인형", "역할"),
    "크레파스": ("home", 12, 99, 0, 5, "mom", "크레파스", "그리기"), "퍼즐": ("home", 18, 99, 0, 4, None, "퍼즐", "만들기"),
    "화분": ("home", 6, 99, 1, 2, "mom", "화분", "그리기"), "리모컨": ("home", 6, 99, 1, 3, "dad", "리모컨", "만들기"),
    "휴대폰": ("home", 8, 99, 1, 5, None, "전화", "소리"),
    "꽃": ("outside", 2, 99, 0, 1, "mom", "꽃", "그리기"), "나무": ("outside", 2, 99, 0, 1, None, "나무", "그리기"),
    "새": ("outside", 3, 99, 0, 2, None, "새", "움직임"), "멍멍이": ("outside", 3, 99, 0, 3, None, "멍멍이", "역할"),
    "야옹이": ("outside", 3, 99, 0, 2, None, "야옹이", "역할"), "미끄럼틀": ("outside", 12, 99, 0, 2, None, "미끄럼틀", "움직임"),
    "그네": ("outside", 12, 99, 0, 2, None, "그네", "움직임"), "모래": ("outside", 12, 99, 0, 4, None, "모래", "만들기"),
    "기차": ("gift", 10, 99, 0, 4, None, "기차", "만들기"), "물감": ("gift", 18, 99, 0, 5, "mom", "물감", "그리기"),
    "실로폰": ("gift", 10, 99, 0, 4, None, "실로폰", "소리"), "야구공": ("gift", 12, 99, 0, 3, "dad", "야구공", "움직임"),
    "소꿉놀이": ("gift", 14, 99, 0, 4, None, "소꿉놀이", "역할"), "공룡": ("gift", 16, 99, 0, 3, None, "공룡", "역할"),
    "자전거": ("gift", 22, 99, 0, 3, "dad", "자전거", "움직임"),
}
SPOKEN = {k: v[6] for k, v in OBJ.items()}

_BASE = list(OBJ)
SEEABLE = {}
for _cat, _ws in (("역할", "토끼 곰돌이 고양이 강아지 코끼리 원숭이 개구리 사자 여우 돼지 물고기 병아리 달팽이 호랑이 개미 생쥐 애벌레 매미 뱀 "
                          "다람쥐 거북 거북이 팬더 나비 올챙이 늑대 오리 고래 박쥐 두더지 악어 하마 펭귄 앵무새 지렁이 부엉이 참새 올빼미 타조 "
                          "낙타 독수리 솔개 가재 사슴 북극곰 여치 물개 닭 쥐 금붕어 기린 고슴도치 벌레 무당벌레"),
                  ("움직임", "자동차 비행기 버스 기차 소방차 자전거 택시 카트 구급차 트럭 불도저 로켓트 포크레인 덤프트럭 레미콘 지하철"),
                  ("만들기", "책 모자 인형 장난감 공 신발 기저귀 시계 우산 거울 양말 사다리 카드 부채 피아노 요요 컵 뚜껑 가방 이불 바지 "
                           "가위 구두 스티커 조끼 의자 풍선 북 상자 왕관 전화 옷 숟가락 블록 퍼즐 크레파스 그네 미끄럼틀 문 휴지 칫솔 비누 수건"),
                  ("그리기", "나무 꽃 풀 하늘 돌 바위 별 산 나뭇잎 모래 구름")):
    for _w in _ws.split():
        SEEABLE[_w] = _cat
if os.environ.get("SIWON_LONGTAIL") == "1":
    for _cat, _ws in (("역할", "까치 고릴라 염소 코알라 딱따구리 얼룩말 표범 송아지 오징어 문어 치와와 갈매기 꿀벌 거미 연어 황새 비둘기 침팬지 "
                              "사마귀 당나귀 코뿔소 노루 거위 기러기 하마 치타 캥거루 박쥐 매미"),
                      ("움직임", "오토바이 헬리콥터 경찰차 크레인 마차 썰매 스키 수레 축구공 시소"),
                      ("만들기", "사진 선물 바퀴 그림 녹음기 줄넘기 전화기 냉장고 편지 안경 손잡이 팬티 망원경 창문 테이프 종이 컴퓨터 바구니 구슬 방울 "
                               "엽서 주머니 식탁 티비 티셔츠 바이올린 단추 청소기 우산 침대 털모자 쓰레기통 팔찌 그릇 탁자 세탁기 포크 에어콘 연필 "
                               "동화책 첼로 종이컵 카메라 마이크 치마 나팔 촛불 드라이버 피리 버튼 걸레 리본 동전 망치 계단 지붕 터널"),
                      ("그리기", "토마토 수박 케이크 포도 사탕 치즈 과일 생선 배추 옥수수 파인애플 브로콜리 피망 샌드위치 얼음 버섯 김밥 피자 "
                               "양파 초콜릿 나뭇가지 참외 오렌지 달걀 레몬 나팔꽃 소나무 호박 열매 햄버거 고드름 눈사람 연못 바다 대나무")):
        for _w in _ws.split():
            if _w not in SEEABLE:
                SEEABLE[_w] = _cat
if os.environ.get("SIWON_BIGW") == "1":
    _ANI = set("너구리 반딧불이 청개구리 돌고래 물소 오랑우탄 꽃게 까마귀 메뚜기 상어 번데기 카멜레온 두꺼비 햄스터 젖소 새우 종달새 조랑말 스컹크 플라밍고 기니피그 들쥐 백조 흰개미 비버 장수하늘소 메추리 뻐꾸기".split())
    _VEH = set("전투기 전철 유모차 지게차 기중기 견인차 사다리차 군함 트랙터 청소차 경운기 헬기 스포츠카 택배차 붕붕카 탑차".split())
    _NAT = set("도토리 고기 쥬스 커피 껍질 고추 우동 핫케잌 간장 돼지고기 소고기 야채 양배추 라면 강물 먼지 요구르트 꽃밭 완두콩 새우깡 메론 딸기잼 두유 꽃씨 알밤 땅콩 메추리알 상추 김치 소세지 식빵 멸치 닭고기 폭포 만두 미역 돌멩이 스파게티 복숭아 진흙 미역국 오이 분유 밀가루 소금 빙산 거품 그림자".split())
    for _l in open(os.path.join(os.path.dirname(__file__), "big_world_nouns.txt"), encoding="utf-8"):
        if _l.startswith("#"): continue
        for _w in _l.split():
            if _w not in SEEABLE:
                SEEABLE[_w] = "역할" if _w in _ANI else "움직임" if _w in _VEH else "그리기" if _w in _NAT else "만들기"
DESC = {"모빌": ("알록달록한", "큰", "흔들흔들하네", "빙글빙글 돌아가네"), "딸랑이": ("노란", "작은", "딱딱하네", "딸랑딸랑 소리가 나네"),
        "곰인형": ("갈색", "큰", "폭신폭신하네", "방긋 웃고 있네"), "거울": ("반짝반짝한", "동그란", "차갑네", "반짝반짝 빛나네"),
        "공": ("빨간", "동그란", "말랑말랑하네", "데굴데굴 굴러가네"), "그림책": ("두꺼운", "네모난", "매끈매끈하네", "활짝 펼쳐졌네"),
        "블록": ("파란", "네모난", "딱딱하네", "높이 쌓였네"), "북": ("빨간", "동그란", "통통 튀네", "둥둥 소리가 나네"),
        "자동차": ("파란", "작은", "딱딱하네", "부릉부릉 달려가네"), "컵": ("하얀", "작은", "매끈매끈하네", "찰랑찰랑하네"),
        "숟가락": ("노란", "작은", "차갑네", "냠냠 떠먹네"), "인형": ("분홍", "작은", "보들보들하네", "얌전히 앉아 있네"),
        "크레파스": ("알록달록한", "작은", "미끌미끌하네", "쓱쓱 그려지네"), "퍼즐": ("초록", "네모난", "딱딱하네", "딱 맞았네"),
        "화분": ("초록", "작은", "축축하네", "쑥쑥 자라네"), "리모컨": ("까만", "길쭉한", "딱딱하네", "누르면 소리가 나네"),
        "휴대폰": ("까만", "작은", "차갑네", "띠링띠링 울리네"), "꽃": ("노란", "작은", "보들보들하네", "바람에 흔들리네"),
        "나무": ("초록", "큰", "거칠거칠하네", "흔들흔들하네"), "새": ("까만", "작은", "보들보들하네", "포르르 날아가네"),
        "멍멍이": ("하얀", "작은", "복슬복슬하네", "꼬리를 흔드네"), "야옹이": ("노란", "작은", "보들보들하네", "살금살금 걸어가네"),
        "미끄럼틀": ("빨간", "큰", "미끌미끌하네", "슈웅 내려가네"), "그네": ("파란", "큰", "흔들흔들하네", "앞으로 뒤로 흔들리네"),
        "모래": ("노란", "작은", "까끌까끌하네", "손가락 사이로 흘러내리네"), "기차": ("초록", "긴", "딱딱하네", "칙칙폭폭 달려가네"),
        "물감": ("알록달록한", "작은", "끈적끈적하네", "알록달록 섞이네"), "실로폰": ("알록달록한", "긴", "딱딱하네", "딩동댕 소리가 나네"),
        "야구공": ("하얀", "동그란", "딱딱하네", "휙 날아가네"), "소꿉놀이": ("분홍", "작은", "딱딱하네", "보글보글 요리하네"),
        "공룡": ("초록", "큰", "울퉁불퉁하네", "쿵쿵 걸어가네"), "자전거": ("빨간", "작은", "딱딱하네", "씽씽 달려가네")}
CAT = {k: v[7] for k, v in OBJ.items()}

CATS = os.environ.get("SIWON_CATS") == "1"
WDIV = os.environ.get("SIWON_WDIV") == "1"
CAT_OF = {}
if CATS:
    _COLS = sorted({d[0] for d in DESC.values()})
    for _b in ["딸랑이", "곰인형", "공", "그림책", "블록", "북", "자동차", "인형", "크레파스", "퍼즐", "컵", "숟가락",
               "꽃", "나무", "새", "멍멍이", "야옹이"]:
        _oc = [c for c in _COLS if c != DESC[_b][0]]
        for _i in range(2, 10):
            _k = f"{_b}#{_i}"
            OBJ[_k] = OBJ[_b]; SPOKEN[_k] = SPOKEN[_b]; CAT[_k] = CAT[_b]
            DESC[_k] = (_oc[(_i - 2) % len(_oc)],) + tuple(DESC[_b][1:])
            CAT_OF[_k] = _b
    _BASE[:] = [k for k in OBJ if not str(k).startswith("x:")]
FOOD = {"우유": ("하얀", "물 같은", "미지근한", "고소하고 단"), "물": ("투명한", "물 같은", "시원한", "맹맹한"),
        "주스": ("주황", "물 같은", "시원한", "새콤달콤한"), "이유식": ("하얀", "죽 같은", "미지근한", "맹맹한"),
        "밥": ("하얀", "알갱이", "말랑말랑하네", "고소한"), "빵": ("갈색", "네모난", "폭신폭신하네", "고소하고 단"),
        "과자": ("노란", "작은", "바삭한", "고소하고 단"), "아이스크림": ("하얀", "동그란", "차갑네", "단"),
        "키위": ("초록", "동그란", "말랑말랑하네", "새콤달콤한"), "바나나": ("노란", "길쭉한", "말랑말랑하네", "단"),
        "딸기": ("빨간", "작은", "말랑말랑하네", "새콤달콤한"), "사과": ("빨간", "동그란", "아삭한", "새콤달콤한"),
        "떡": ("하얀", "길쭉한", "쫄깃한", "고소한"), "계란": ("노란", "동그란", "말랑말랑하네", "짭짤한"),
        "김": ("까만", "네모난", "바삭한", "짭짤한"), "국": ("투명한", "물 같은", "따뜻한", "짭짤한"),
        "당근": ("주황", "길쭉한", "아삭한", "단")}
BODY = ["손", "눈", "배", "입", "머리", "코", "발", "얼굴", "다리", "귀", "볼", "팔", "배꼽"]
STAGE_AT = [0, 5, 11, 18, 26]
DOL_ITEMS = ["실", "돈", "연필", "청진기", "마이크", "붓", "공구"]
SEOL = {"2026-02-17", "2027-02-07", "2028-01-27", "2029-02-13", "2030-02-03", "2031-01-23"}
CHUSEOK = {"2026-09-25", "2027-09-15", "2028-10-03", "2029-09-22", "2030-09-12", "2031-10-01"}
WALK_P = {12: .25, 1: .2, 2: .3, 3: .6, 4: .8, 5: .8, 6: .55, 7: .4, 8: .45, 9: .8, 10: .8, 11: .55}
VACC_DAYS = {60, 120, 180, 372, 456, 740}


def _unit(v):
    return v / np.linalg.norm(v)


class World:
    def __init__(self, cfg):
        self.cfg = cfg
        r = np.random.default_rng(20261112)
        self.sig = {n: _unit(r.normal(size=P)) for n in PEOPLE + PLACES + _BASE + DOL_ITEMS}
        self.voice = {n: _unit(r.normal(size=VD)) for n in PEOPLE + ["self"]}
        self.gram = {}
        for o, v in [(o, OBJ[o]) for o in _BASE]:
            st = []
            for k in range(v[4]):
                toks = r.choice(N_SENS, size=int(r.integers(3, 6)), replace=False)
                tr = {int(a): r.choice(toks, size=int(r.integers(1, 3)), replace=False).tolist() for a in toks}
                st.append((toks.tolist(), tr, (3, 5 + k)))
            self.gram[o] = st
        if cfg.get("objseed"):
            rr = np.random.default_rng(int(cfg["objseed"]))
            for o in _BASE:
                self.sig[o] = _unit(rr.normal(size=P))
        mode = cfg.get("sense")
        mode = "1" if mode is True else (mode or "0")
        self.sense = mode in ("1", "more", "noshare")
        self.more = mode == "more"
        self.noshare = mode == "noshare"
        self.ident = {o: self.sig[o] for o in _BASE}
        for _k, _b in CAT_OF.items():
            self.ident[_k] = self.ident[_b]; self.gram[_k] = self.gram[_b]
        fr = np.random.default_rng(20261115)
        vals = sorted({x for o in _BASE if o in DESC for x in DESC[o]})
        self.feat = {x: _unit(fr.normal(size=P)) for x in vals}
        self.touch_sig = {}
        if self.sense:
            pr = np.random.default_rng(20261118)
            for o, d in [(o, DESC[o]) for o in _BASE if o in DESC]:
                f = ([_unit(pr.normal(size=P)) for _ in range(4)] if self.noshare else [self.feat[x] for x in d])
                if SHW == 1.0:
                    self.sig[o] = _unit(self.ident[o] + f[0] + f[1])
                    self.touch_sig[o] = _unit(self.ident[o] + f[0] + f[1] + f[2] + f[3])
                else:
                    self.sig[o] = _unit(self.ident[o] + SHW * (f[0] + f[1]))
                    self.touch_sig[o] = _unit(self.ident[o] + SHW * (f[0] + f[1] + f[2] + f[3]))
        er = np.random.default_rng(20261116)
        new = sorted({x for d in FOOD.values() for x in d} - set(self.feat))
        ff = dict(self.feat, **{x: _unit(er.normal(size=P)) for x in new})
        fid = {k: _unit(er.normal(size=P)) for k in FOOD}
        self.food_sig = {k: _unit(fid[k] + ff[d[0]] + ff[d[1]]) for k, d in FOOD.items()}
        self.food_eat = {k: _unit(fid[k] + ff[d[0]] + ff[d[1]] + ff[d[2]] + ff[d[3]]) for k, d in FOOD.items()}
        br = np.random.default_rng(20261117)
        self.body_sig = {k: _unit(br.normal(size=P)) for k in BODY}
        self.birth = dt.date.fromisoformat(cfg["birth"])
        self.owned = [o for o in _BASE if OBJ[o][0] != "gift"]
        self.likes = {o: 0.0 for o in _BASE}
        self.seen = {o: 0 for o in _BASE}
        self.sick_left, self.dol_pick, self.ever_dc, self.today, self.fresh = 0, None, False, {}, {}
        self.looked = {}

    def novel(self, color, form, feel, act, seed):
        idv = _unit(np.random.default_rng(seed).normal(size=P))
        if not self.sense or self.noshare:
            return idv, idv
        f = self.feat
        if SHW == 1.0:
            return _unit(idv + f[color] + f[form]), _unit(idv + f[color] + f[form] + f[feel] + f[act])
        return _unit(idv + SHW * (f[color] + f[form])), _unit(idv + SHW * (f[color] + f[form] + f[feel] + f[act]))

    def date(self, day):
        return self.birth + dt.timedelta(days=int(day))

    def sensation(self, o, age_m, rng):
        lo = OBJ[o][1]
        ks = [k for k in range(len(self.gram[o])) if age_m >= lo + STAGE_AT[k]] or [0]
        k = ks[-1] if rng.random() < 0.6 else ks[int(rng.integers(len(ks)))]
        toks, tr, (a, b) = self.gram[o][k]
        t = toks[int(rng.integers(len(toks)))] if rng.random() < 0.15 else toks[0]
        out = [t]
        for _ in range(int(rng.integers(a, b + 1)) - 1):
            nx = tr[t]; t = nx[int(rng.integers(len(nx)))]
            out.append(t)
        return [T_SENS + x for x in out] + [EOU]

    def thing_of(self, word, age_m):
        if word in OBJ and not str(word).startswith("x:"):
            return word if OBJ[word][1] <= age_m else None
        ks = [k for k, v in OBJ.items() if v[6] == word and not str(k).startswith("x:")]
        if ks:
            return ks[0] if OBJ[ks[0]][1] <= age_m else None
        return self.ensure_extra("x:" + word)

    def ensure_extra(self, key):
        if key in OBJ and key in self.sig:
            return key
        import zlib
        word = key[2:]
        rr = np.random.default_rng(zlib.crc32(word.encode("utf-8")) + 7 * int(self.cfg.get("objseed") or 0))
        cols = sorted({d[0] for d in DESC.values() if not d is None}); forms = sorted({d[1] for d in DESC.values()})
        feels = sorted({d[2] for d in DESC.values()}); acts = sorted({d[3] for d in DESC.values()})
        d = (cols[rr.integers(len(cols))], forms[rr.integers(len(forms))], feels[rr.integers(len(feels))], acts[rr.integers(len(acts))])
        OBJ[key] = ("shown", 0, 99, 0, 1, None, word, SEEABLE.get(word, "역할")); SPOKEN[key] = word; DESC[key] = d
        idv = _unit(rr.normal(size=P))
        if self.sense and not self.noshare:
            f = self.feat
            if SHW == 1.0:
                self.sig[key] = _unit(idv + f[d[0]] + f[d[1]]); self.touch_sig[key] = _unit(idv + f[d[0]] + f[d[1]] + f[d[2]] + f[d[3]])
            else:
                self.sig[key] = _unit(idv + SHW * (f[d[0]] + f[d[1]])); self.touch_sig[key] = _unit(idv + SHW * (f[d[0]] + f[d[1]] + f[d[2]] + f[d[3]]))
        else:
            self.sig[key] = idv; self.touch_sig[key] = idv
        self.likes.setdefault(key, 0.0); self.seen.setdefault(key, 0)
        if os.environ.get("SIWON_LT_STAY") == "1" and key not in self.gram:
            self.gram[key] = self.gram["블록"]; self.ident[key] = self.ident["블록"]
        return key

    def available(self, place, age_m):
        where = "outside" if place in ("outside",) else "home"
        return [o for o in self.owned if (OBJ[o][0] == where or (OBJ[o][0] == "gift" and where == "home"))
                and OBJ[o][1] <= age_m <= OBJ[o][2]]

    def _wd_pool(self, place, age_m):
        if not hasattr(self, "_wd_w"):
            self._wd_w = json.load(open(os.path.join(os.path.dirname(__file__), "presence.json"), encoding="utf-8"))["w"]
        where = "outside" if place in ("outside",) else "home"
        base = [o for o in self.available(place, age_m) if not OBJ[o][3]]
        if not hasattr(self, "_wd_xs"):
            names = {SPOKEN.get(o, o).replace(" ", "") for o in OBJ if not str(o).startswith("x:")}
            self._wd_xs = [self.ensure_extra("x:" + w) for w in sorted(self._wd_w) if w not in names and w not in OBJ]
        xs = self._wd_xs
        pool = base + [x for x in xs if x not in base]
        wt = [self._wd_w.get(SPOKEN.get(o, str(o).replace("x:", "")).replace(" ", ""), 0.5) for o in pool]
        return pool, wt

    def scene(self, place, age_m, rng, crawl):
        av = self.available(place, age_m)
        ok = [o for o in av if not OBJ[o][3]]; forb = [o for o in av if OBJ[o][3]]
        if WDIV:
            ok, pw = self._wd_pool(place, age_m)
        if not ok:
            return [], []
        w = np.array([1.0 + 2.0 * np.tanh(self.likes.get(o, 0.0) / 25.0) for o in ok])
        if WDIV: w = w * np.array(pw)
        w /= w.sum()
        k = min(len(ok), 2 if age_m < 6 else 3)
        reach = [ok[i] for i in rng.choice(len(ok), size=k, replace=False, p=w)]
        rest = [o for o in ok if o not in reach]
        far = [rest[i] for i in rng.choice(len(rest), size=min(2, len(rest)), replace=False)] if rest else []
        if crawl and far:
            reach.append(far.pop(0))
        if forb and rng.random() < 0.5:
            f = forb[int(rng.integers(len(forb)))]
            (reach if (crawl and rng.random() < 0.4) else far).append(f)
        return reach, far

    def gift(self, rng, age_m):
        pool = [o for o, v in OBJ.items() if v[0] == "gift" and o not in self.owned and v[1] <= age_m + 2]
        if not pool:
            return None
        cat = {}
        for o in self.owned:
            cat[CAT[o]] = cat.get(CAT[o], 0.0) + self.likes[o]
        tot = sum(cat.values()) + 1e-9
        w = np.array([1.0 + 4.0 * cat.get(CAT[o], 0.0) / tot for o in pool]); w /= w.sum()
        o = pool[int(rng.choice(len(pool), p=w))]
        self.owned.append(o)
        return o

    def plan_day(self, day, age_m, rng):
        d = self.date(day); iso = d.isoformat(); dow = d.weekday(); c = self.cfg
        t = {"dow": dow, "date": iso, "notes": [], "ev": {}, "holiday": None, "gift": False}
        if iso in SEOL: t["holiday"] = "seol"; t["notes"].append("설날")
        if iso in CHUSEOK: t["holiday"] = "chuseok"; t["notes"].append("추석")
        if (d.month, d.day) == (12, 25): t["notes"].append("성탄절"); t["ev"][34] = "xmas"; t["gift"] = True
        if (d.month, d.day) == (5, 5) and age_m >= 9: t["notes"].append("어린이날"); t["ev"][20] = "childday"; t["gift"] = True
        if self.sick_left > 0:
            self.sick_left -= 1
        elif age_m >= 3 and rng.random() < (1 / 40 if self.ever_dc else 1 / 70):
            self.sick_left = int(rng.integers(3, 6)); t["sick_day1"] = True
        t["sick"] = self.sick_left > 0
        if t["sick"]: t["notes"].append("감기로 아픔")
        t["teething"] = 5 <= age_m <= 16 and rng.random() < 0.12
        if t["teething"]: t["notes"].append("이가 나느라 아픔")
        t["vacc"] = day in VACC_DAYS
        if t["vacc"] or t.get("sick_day1"):
            t["ev"][21] = "clinic"; t["notes"].append("예방접종" if t["vacc"] else "병원 진료")
        free = (d.month, d.day) in ((12, 25), (5, 5), (1, 1)) or t["holiday"] is not None
        t["work"] = dow < 5 and not free
        t["overtime"] = t["work"] and rng.random() < 0.15
        if t["overtime"]: t["notes"].append("아빠 야근")
        dc = c["daycare_from"]
        t["daycare"] = bool(dc) and age_m >= dc and t["work"] and not t["sick"]
        if t["daycare"] and not self.ever_dc:
            t["notes"].append("어린이집 첫날 (엄마가 다시 일을 시작함)")
        self.ever_dc = self.ever_dc or t["daycare"]
        gday = 5 if self.ever_dc else c["grandma_weekday"]
        t["grandma"] = dow == gday or (t["sick"] and self.ever_dc and t["work"])
        if t["grandma"]: t["notes"].append("외할머니가 오심")
        if day == 100: t["ev"].update({24: "party100", 25: "party100"}); t["grandma"] = True; t["notes"].append("백일")
        if day in (365, 730, 1095):
            t["ev"].update({24: "birthday", 25: "birthday", 26: "birthday"}); t["grandma"] = True; t["gift"] = True
            t["notes"].append({365: "돌잔치", 730: "두 돌 생일", 1095: "세 돌 생일"}[day])
        t["walk"] = (not t["sick"]) and rng.random() < WALK_P[d.month] and day >= 30
        t["bath"] = rng.random() < 0.7
        wk = dow >= 5 and t["holiday"] is None and not t["sick"] and day >= 60
        t["fishing"] = wk and dow == 5 and rng.random() < 0.15
        if t["fishing"]: t["notes"].append("아빠 낚시")
        if wk and rng.random() < 0.35: t["ev"].update({22: "mart", 23: "mart"}); t["notes"].append("마트에 감")
        if wk and age_m >= 12 and rng.random() < WALK_P[d.month] * 0.6:
            t["ev"].update({31: "playground", 32: "playground"}); t["notes"].append("놀이터에 감")
        t["tv"] = 3 <= d.month <= 10 and rng.random() < 0.45
        self.today = t

    def context(self, tick):
        t = self.today
        c = {"tick": tick, "dark": tick >= 43 or tick < 13, "parents_asleep": tick >= 46 or tick < 13,
             "place": "home", "people": ["mom"], "routine": None, "event": t["ev"].get(tick), "t": t, "tv": False}
        home_at = 43 if t["overtime"] else 38
        if not (t["work"] and 15 <= tick < home_at) and not (t["fishing"] and 12 <= tick < 26):
            c["people"].append("dad")
        if t["grandma"] and 18 <= tick <= 33:
            c["people"].append("grandma")
        if t["holiday"] and 20 <= tick <= 31:
            c["place"] = "relatives"; c["people"].append("other"); c["event"] = c["event"] or t["holiday"]
        if t["daycare"] and 19 <= tick <= 30 and c["event"] is None:
            c["place"] = "daycare"; c["people"] = ["teacher", "kid"]; c["event"] = "daycare"
        elif t["work"] and self.ever_dc and 19 <= tick <= 30 and "grandma" in c["people"]:
            c["people"].remove("mom")
        if c["event"] == "clinic":
            c["place"] = "clinic"; c["people"] = [p for p in c["people"] if p in ("mom", "grandma")][:1] + ["doctor"]
        if c["event"] == "mart":
            c["place"] = "mart"; c["people"] = [p for p in c["people"] if p in ("mom", "dad")] + ["other"]
        if c["event"] == "playground":
            c["place"] = "outside"; c["people"] = [p for p in c["people"] if p in ("mom", "dad")] + ["kid"]
        if c["event"] in ("party100", "birthday"):
            c["people"] = ["mom", "dad", "grandma", "other"]
        if c["event"] is None:
            wt = 32 if t["daycare"] else 30
            c["routine"] = {13: "wake", 16: "meal", 25: "meal", 37: "meal", 41: "bedtime"}.get(tick)
            if tick == 15 and t["work"]: c["routine"] = "dad_leave"
            if tick == 38 and t["work"] and not t["overtime"]: c["routine"] = "dad_home"
            if tick == wt and t["walk"]: c["routine"] = "walk"
            if tick == 39 and t["bath"]: c["routine"] = "bath"
            c["tv"] = t["tv"] and 38 <= tick <= 42 and "dad" in c["people"]
        return c

    def to_dict(self):
        return {"likes": self.likes, "seen": self.seen, "sick_left": self.sick_left, "dol_pick": self.dol_pick,
                "ever_dc": self.ever_dc, "owned": self.owned, "fresh": self.fresh, "looked": getattr(self, "looked", {})}

    def load_dict(self, d):
        self.likes, self.seen, self.sick_left = d["likes"], d["seen"], d["sick_left"]
        self.dol_pick, self.ever_dc, self.owned, self.fresh = d["dol_pick"], d["ever_dc"], d["owned"], d["fresh"]
        self.looked = d.get("looked", {})
        for k in list(self.looked) + list(self.likes) + list(self.seen):
            if str(k).startswith("x:"):
                self.ensure_extra(k)
