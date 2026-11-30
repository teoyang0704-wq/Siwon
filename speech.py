import os
"""주변 사람들의 말. 두 가지 재료를 쓴다.
 1) 내장 문장 틀: '시작개월-끝개월|문장'. [이름:말투]로 묶음마다 기본 말투가 정해진다.
 2) 진짜 부모의 말(CHILDES 녹음 전사 자료)이 있으면 그것을 우선해서 쓴다. → load_real()"""
import re, os, zipfile, glob
from .hangul import josa, has_final, plain
from .world import SPOKEN, OBJ, DESC

SELF_TERM = {"mom": "엄마", "dad": "아빠", "grandma": "할머니", "teacher": "선생님", "doctor": "선생님",
             "other": "이모", "kid": "친구", "stranger": "나"}

SRC = """
[wake:cds]
0-99|{na}, 잘 잤어?
0-99|우리 {ni} 일어났네.
0-14|아이고, 눈 떴어?
3-99|좋은 아침!
0-99|{sp} 여기 있어.
10-99|해님이 떴네.
12-99|일어나자, {na}.
20-99|잘 잤어? 무슨 꿈 꿨어?
24-99|오늘은 뭐 하고 놀까?
[night:flat]
0-99|응, {sp} 왔어.
0-99|왜, 왜 깼어?
0-99|괜찮아, 괜찮아.
0-99|쉬, 아직 밤이야.
0-99|{sp} 여기 있어. 더 자자.
0-99|하암, 또 깼어?
[hungry:cds]
0-99|배고파?
0-99|배고팠어?
0-99|우리 {ni} 배고프구나.
0-99|맘마 줄까?
0-99|맘마 먹을까?
0-99|맘마 먹자.
0-99|맘마 줄게, 조금만 기다려.
0-99|맘마 먹을 시간이네.
12-99|배고프지? 밥 먹자.
18-99|밥 먹을 사람?
[feed_milk:cds]
0-18|꿀꺽꿀꺽 잘 먹네.
0-18|천천히 먹어.
0-18|맛있어?
0-18|아이 잘 먹는다.
0-18|다 먹었어?
0-12|트림 하자.
0-12|꺼억, 잘했어.
2-18|맘마 맛있지?
0-18|배불러?
0-18|우유 더 줄까?
[feed_solid:cds]
6-99|아, 해 봐.
6-99|아~
6-99|냠냠.
6-99|맛있어?
6-99|한 입만 더.
6-99|잘 먹네, 우리 {ni}.
8-99|숟가락으로 먹자.
12-99|밥 먹자.
12-99|꼭꼭 씹어.
14-99|더 줄까?
14-99|다 먹었어? 잘했어.
12-99|맛있다, 해 봐.
15-99|국물도 먹어 봐.
16-99|김 싸서 먹을까?
18-99|이건 두부야. 말랑말랑하지?
20-99|혼자 먹어 볼래?
24-99|당근도 먹어야 키가 쑥쑥 크지.
26-99|흘리지 말고 먹어.
[water:cds]
6-99|물 마실까?
6-99|물 줄게. 물.
6-99|꿀꺽꿀꺽. 물 시원하지?
8-99|목말랐어?
12-99|컵으로 마셔 봐.
[snack:cds]
9-99|까까 줄까?
9-99|까까 먹자.
12-99|빵 먹을래?
14-99|바나나 줄까?
16-99|딸기야. 새콤달콤하지?
20-99|하나만 먹는 거야.
[meal_start:calm]
0-99|잘 먹겠습니다.
0-99|자, 먹자.
0-99|맛있게 먹자.
[diaper:cds]
0-30|기저귀 갈자.
0-30|쉬 했어?
0-30|응가 했네.
0-30|아이 시원해.
0-99|다 됐다.
0-30|뽀송뽀송.
0-30|엉덩이 닦자.
0-12|다리 쭉쭉.
0-30|찝찝했지?
[potty:cds]
20-99|쉬 마려워?
20-99|변기에 앉아 볼까?
20-99|쉬 나왔네! 잘했어.
22-99|쉬 하고 싶으면 말해.
24-99|팬티 입을까?
[bath:play]
0-99|목욕하자.
0-99|물이 따뜻하지?
3-99|첨벙첨벙.
0-99|머리 감자.
0-99|아이 깨끗해.
0-99|수건으로 닦자.
0-99|로션 바르자.
8-99|발가락도 씻자.
14-99|거품이다, 거품.
20-99|눈 감아. 물 뿌린다.
[sleep:soothe]
0-99|코 자자.
0-99|졸려?
0-99|자장자장 우리 아가.
0-99|잘 자, {na}.
0-99|눈 감자.
0-99|불 끌게.
0-99|{sp_ga} 옆에 있을게.
0-99|사랑해, {na}.
6-99|꿈나라 가자.
0-99|토닥토닥.
18-99|내일 또 놀자.
24-99|오늘 재미있었어? 이제 자자.
[soothe:soothe]
0-99|괜찮아, 괜찮아.
0-99|{sp} 여기 있어.
0-99|울지 마.
0-99|왜 울어?
0-99|어디 아파?
0-99|안아 줄게.
0-99|쉬, 쉬.
6-99|뚝!
0-99|토닥토닥.
8-99|무서웠어?
0-99|{sp_ga} 안아 줄게.
0-99|배고파? 아니야?
0-99|우리 {ni} 왜 그럴까.
20-99|속상했어?
[cuddle:cds]
0-99|이리 와, 안아 줄게.
0-99|{sp} 보고 싶었어?
0-99|아이 예뻐.
0-99|사랑해.
0-99|우리 {ni}, {sp_ga} 안아 줄게.
4-99|심심했어?
0-99|우리 {sx}.
[pain:soothe]
0-99|아파?
0-99|어디가 아파?
0-99|호 해 줄게. 호~
3-99|아야 했어?
0-99|아이고, 아팠겠다.
0-99|괜찮아, 금방 나아.
5-16|이가 나려고 그래.
14-99|어디 봐. 여기 아파?
[bump_alarm:alarm]
6-99|어머! 괜찮아?
6-99|아이고! 다쳤어?
6-99|어떡해! 어디 부딪혔어?
6-99|안 돼! 조심해야지!
6-99|{na}! 괜찮아?
[bump_calm:soothe]
6-99|괜찮아, 괜찮아.
6-99|아이쿠. 괜찮아, 일어나자.
6-99|쿵 했네. 안 아파, 괜찮아.
6-99|으쌰. 다시 해 보자.
[face:play]
0-99|까꿍!
0-99|우리 {sx}.
0-99|아이고 우리 {sx} 예쁘다.
3-99|{sp} 없다, 까꿍!
4-99|짝짜꿍 짝짜꿍.
5-99|도리도리.
6-99|곤지곤지.
6-99|잼잼.
1-99|우리 {ni} 웃었네.
0-99|아이 예뻐.
3-99|간질간질.
0-99|{sp} 봐 봐.
0-99|누구야? {sp}야.
6-99|만세!
0-99|사랑해.
0-99|뽀뽀.
8-99|코코코, 코!
9-99|눈은 어디 있나? 여기!
4-99|아이 잘한다.
0-99|{na}.
0-99|우리 {ni}.
2-99|기분 좋아?
10-99|안녕? 안녕!
14-99|하나, 둘, 셋!
16-99|{sp} 따라 해 봐.
18-99|귀는 어디 있지?
20-99|누가 제일 좋아?
[obj:cds]
3-99|이건 {o_ya}.
3-99|{o} 봐 봐.
4-99|{o} 줄까?
3-99|{o} 여기 있네.
4-99|{o} 좋아?
5-99|{o} 잡아 봐.
7-99|{o_i} 어디 갔지?
7-99|여기 있다, {o}!
10-99|{o} 주세요.
10-99|{o} 어디 있어?
3-99|{o}. {o}.
12-99|{o} 가져와 봐.
14-99|{o} 좋아하지?
20-99|{o_ul} 어떻게 하는 거야?
24-99|{o_un} 누구 거야?
[obj_join:play]
4-99|우와, {o} 하는 거야?
4-99|{o} 재미있어?
6-99|{sp}도 같이 할까?
8-99|{o_ul} 잘하네!
14-99|{sp}랑 같이 {o} 하자.
20-99|이번엔 {sp} 차례.
[book:cds]
3-99|책 읽자.
3-99|책 볼까?
6-99|넘겨 볼까?
4-99|멍멍이가 있네. 멍멍.
4-99|야옹이는 야옹.
6-99|토끼가 깡충깡충.
6-99|곰이 자고 있네.
8-99|이건 뭘까?
10-99|멍멍이 어디 있어?
12-99|야옹이가 맘마 먹네.
14-99|곰이 엄마를 찾아요.
14-99|토끼가 집에 가요.
16-99|다 읽었다. 또 읽을까?
18-99|아기 곰이 배가 고팠어요. 그래서 꿀을 찾으러 갔어요.
20-99|해님이 방긋 웃었어요.
22-99|토끼는 왜 울고 있을까?
24-99|옛날 옛날에 작은 씨앗이 있었어요.
26-99|씨앗은 물을 먹고 쑥쑥 자랐어요.
28-99|다음엔 어떻게 될까?
[walk:cds]
0-99|산책 가자.
0-99|밖에 나왔네.
0-99|바람이 시원하다.
2-99|하늘 봐 봐.
3-99|나무가 있네.
3-99|꽃이 예쁘다.
4-99|새가 날아가네. 짹짹.
4-99|멍멍이다! 멍멍.
6-99|빵빵 지나간다.
0-99|이제 집에 가자.
8-99|{o_ya}. {o} 봐 봐.
16-99|손 잡고 걷자.
20-99|차 조심해야 해.
24-99|구름이 솜사탕 같네.
[playground:play]
12-99|놀이터 왔다!
12-99|미끄럼틀 탈까?
12-99|그네 타자. 슝~
12-99|모래 만져 볼까?
14-99|올라가 봐. 조심조심.
16-99|우와, 혼자 탔어?
20-99|친구랑 같이 타자.
24-99|차례차례 타는 거야.
[mart:cds]
2-99|마트 왔네.
2-99|사람이 많다.
8-99|사과 살까?
10-99|우유도 사야지.
14-99|카트 타자.
18-99|이건 사과, 이건 바나나.
22-99|과자는 하나만 고르는 거야.
[busy:flat]
0-99|잠깐만, {na}.
0-99|{sp} 금방 갈게.
0-99|{sp} 설거지 좀 하고.
0-99|조금만 기다려.
0-99|{sp} 빨래 좀 널고 올게.
0-99|네, 여보세요.
0-99|응, 잘 지내지.
0-99|이따가 다시 전화할게.
[tired:flat]
0-99|하아.
0-99|{sp} 오늘 좀 힘들다.
0-99|조금만 쉬자.
0-99|{sp} 졸려.
0-99|허리야.
[irritated:irritated]
0-99|왜 또 울어.
0-99|아, 진짜.
0-99|제발 좀 자자.
0-99|{sp}도 힘들어.
8-99|그만해.
12-99|하지 말라고 했지.
18-99|{sp} 말 좀 들어.
[dad_home:play]
0-99|아빠 왔다!
0-99|{na}, 아빠 왔어.
0-99|아빠 보고 싶었어?
0-99|아빠 다녀왔습니다.
[dad_home_mom:cds]
0-99|아빠 오셨네.
0-99|아빠다, 아빠.
0-99|{na}, 아빠 왔네.
[dad_leave:cds]
0-99|아빠 회사 갔다 올게.
0-99|{na}, 아빠 다녀올게.
0-99|빠빠이.
[dad_leave_mom:cds]
0-99|아빠한테 빠빠이 해.
0-99|아빠 다녀오세요.
0-99|아빠 빠빠이.
[praise:praise]
0-99|잘했어!
0-99|우리 {sx} 최고!
0-99|옳지!
0-99|아이고 잘한다.
0-99|우와, 우리 {ni} 최고.
4-99|박수!
0-99|아이 예뻐라.
[no:firm]
6-99|안 돼.
6-99|지지야.
8-99|만지면 안 돼.
8-99|아야 해.
8-99|뜨거워.
10-99|입에 넣으면 안 돼.
16-99|던지면 안 돼.
[no_take:firm]
6-99|{o_un} 안 돼.
6-99|그건 안 돼. 이리 줘.
8-99|{o} 만지면 안 돼.
12-99|{o_un} {sp} 거야.
18-99|{o_un} 장난감이 아니야.
[babble:cds]
0-99|응, 그랬어?
0-99|그래그래.
2-99|아이고 말도 잘하네.
1-99|옹알이하는 거야?
0-99|응응.
4-99|무슨 말이야?
0-99|{sp}한테 얘기하는 거야?
0-99|그랬구나.
[grandma:cds]
0-99|아이고 우리 강아지.
0-99|할미 왔다.
0-99|{ni} 할미 보고 싶었어?
0-99|많이 컸네 그려.
0-99|이쁘기도 하지.
0-99|밥은 잘 먹었어?
3-99|까꿍!
0-99|{look} 닮았네.
0-99|할미가 안아 줄게.
0-99|누구 닮아서 이렇게 이쁠까.
9-99|할미가 까까 가져왔지.
0-99|건강하게만 자라라.
12-99|뭐여, 벌써 걷는 겨?
14-99|할미 해 봐, 할미.
18-99|할미 집에 놀러 올 텨?
[relatives:cds]
0-99|아이고, {ni} 왔구나.
0-99|많이 컸네.
0-99|{look} 닮았네.
0-99|이리 와 봐라.
10-99|할아버지 해 봐.
[doctor:calm]
0-99|어디 보자.
0-99|열이 좀 있네요.
0-99|약 먹으면 괜찮아요.
0-99|잘 크고 있네요.
0-99|목이 좀 부었어요.
[clinic_parent:soothe]
0-99|괜찮아, 금방 끝나.
0-99|아야 했어? 다 했어.
0-99|우리 {ni} 씩씩하네.
0-99|의사 선생님이야.
[sick:soothe]
0-99|열이 나네.
0-99|많이 아파?
0-99|약 먹고 푹 자자.
0-99|콧물이 나네. 닦자.
0-99|{sp_ga} 옆에 있을게.
[teacher:cds]
0-99|안녕, {na}.
0-99|선생님이랑 놀자.
0-99|친구들이랑 같이 놀아요.
0-99|간식 먹자.
0-99|손 씻자.
0-99|정리하자.
0-99|낮잠 자자.
0-99|엄마 금방 오셔.
0-99|{ni} 잘하네.
0-99|같이 노래해요.
0-99|친구한테 줄까?
0-99|차례차례.
0-99|엄마 오셨네. 내일 또 만나.
20-99|줄 서 볼까?
24-99|친구랑 사이좋게 놀아요.
[kid:play]
0-99|내 거야.
0-99|줘.
0-99|싫어.
0-99|아니야.
0-99|엄마.
0-99|이거.
0-99|같이 해.
20-99|나도 할래.
24-99|이거 봐.
[sep:cds]
0-99|{sp} 금방 올게. 빠빠이.
0-99|선생님이랑 잘 놀고 있어.
0-99|이따 만나. 사랑해.
[party100:play]
0-99|백일 축하해!
0-99|우리 {ni} 백일이네.
0-99|건강하게 자라라.
0-99|여기 봐. 찰칵!
0-99|벌써 백일이야.
[birthday:play]
0-99|생일 축하해!
0-99|우리 {ni} 생일이네.
0-99|여기 봐. 찰칵!
0-99|촛불 후 불자. 후~
0-99|케이크다, 케이크.
[xmas:play]
0-99|메리 크리스마스!
0-99|선물이다!
0-99|반짝반짝 예쁘다.
0-99|산타 할아버지가 주고 가셨네.
[childday:play]
0-99|오늘은 어린이날이야.
0-99|선물이다!
0-99|뭐가 들었을까?
[gift:play]
0-99|짜잔, {o_ya}!
0-99|{o} 선물이야. 좋아?
0-99|우와, {o}다!
[seol:cds]
0-99|새해 복 많이 받으세요.
0-99|세배하자.
0-99|떡국 먹자.
0-99|한 살 더 먹었네.
[chuseok:cds]
0-99|송편 먹자.
0-99|달이 크다.
0-99|다 같이 모였네.
0-99|많이 먹어라.
[mom_art:cds]
0-99|엄마 그림 그린다.
0-99|이건 빨간색.
0-99|쓱쓱. 선을 그어 볼까.
6-99|엄마가 {n} 얼굴 그려 줄게.
10-99|동그라미. 동글동글.
12-99|빨강이랑 노랑을 섞으면 주황이 돼.
14-99|{ni}도 그려 볼래? 쓱쓱.
18-99|파란색으로 하늘을 칠하자.
22-99|이건 세모, 이건 네모야.
26-99|무슨 색이 제일 좋아?
[mom_plant:cds]
0-99|화분에 물 줘야지.
0-99|잎이 새로 났네.
6-99|초록 잎이야. 예쁘지?
10-99|꽃이 피었네.
14-99|물을 줘야 쑥쑥 자라.
20-99|잎은 살살 만지는 거야.
26-99|씨앗에서 싹이 나오는 거야.
[mom_cook:cds]
0-99|엄마 밥 한다.
0-99|보글보글 끓는다.
6-99|된장찌개 냄새 좋지?
10-99|당근을 썰자. 탁탁탁.
14-99|뜨거우니까 저리 가 있어.
18-99|계란을 톡 깨서 휘휘 저어.
24-99|오늘은 뭐 먹을까?
[dad_car:cds]
4-99|빵빵, 지나갑니다.
4-99|부릉부릉.
8-99|바퀴가 굴러간다.
12-99|이건 트럭이야. 짐을 싣는 차.
16-99|바퀴가 네 개네.
20-99|아빠 회사에서는 차 부품을 만들어.
26-99|엔진이 있어야 차가 가는 거야.
[dad_ball:play]
3-99|공 간다!
3-99|데굴데굴.
6-99|아빠한테 굴려 봐.
10-99|던져 봐. 슛!
14-99|잡았다! 나이스.
18-99|공을 뻥 차 볼까?
22-99|아빠가 던질게. 받아 봐.
26-99|야구는 방망이로 공을 치는 거야.
[dad_fish:cds]
6-99|아빠가 물고기 잡았지.
10-99|물고기가 뻐끔뻐끔.
16-99|다음에 같이 낚시 가자.
22-99|물고기는 물속에서 살아.
[rough:play]
2-99|비행기 슈웅~
3-99|높이 높이!
6-99|잡으러 간다!
8-99|아빠 말 타자. 이랴!
12-99|빙글빙글.
16-99|도망가라, 아빠가 잡는다!
[tv:adult]
0-99|안타!
0-99|아, 저걸 놓치네.
0-99|넘어갔다, 홈런!
0-99|삼진 아웃.
0-99|투수 교체합니다.
[count:cds]
16-99|하나, 둘, 셋.
18-99|하나, 둘, 셋, 넷, 다섯.
20-99|블록이 몇 개지? 하나, 둘.
24-99|사과가 두 개 있네.
28-99|손가락이 몇 개야? 다섯 개.
[color:cds]
14-99|빨간색이야.
16-99|이건 노란색.
18-99|파란색 어디 있지?
22-99|초록색은 나뭇잎 색이야.
26-99|빨간색 블록 줄래?
[pretend:play]
18-99|여보세요? {ni} 있어요?
20-99|인형이 배고프대. 맘마 주자.
22-99|곰돌이가 졸리대. 재워 주자.
24-99|{sp}는 손님이야. 주스 주세요.
26-99|우리 가게 놀이 할까?
28-99|부릉부릉, 어디 가세요?
[answer:cds]
16-99|이건 {o_ya}.
18-99|{o_ya}. {o}.
22-99|이건 {o_ya}. {o_un} 이렇게 하는 거야.
[chat24:cds]
22-99|오늘 어린이집에서 뭐 했어?
22-99|친구랑 재미있게 놀았어?
24-99|밥 먹고 놀이터 갈까?
24-99|비가 와서 오늘은 못 나가.
26-99|아빠 오면 같이 먹자.
26-99|장난감 정리하고 자는 거야.
28-99|내일은 할머니 집에 갈 거야.
30-99|왜 그렇게 생각했어?
30-99|그건 이따가 하자. 지금은 밥 먹을 시간이야.
"""

ADULT = [("여보, 오늘 회사 어땠어?", "오늘 좀 바빴어."), ("저녁 뭐 먹을까?", "된장찌개 끓일게."),
         ("{ni} 오늘 잘 놀았어?", "응, 낮잠도 잘 잤어."), ("기저귀 다 떨어졌어.", "내가 사 올게."),
         ("엄마가 내일 오신대.", "그래? 반찬 좀 해 놔야겠다."), ("{ni} 많이 컸지?", "요즘 잘 웃어."),
         ("주말에 뭐 할까?", "공원에 갈까?"), ("오늘 좀 피곤하다.", "일찍 자."),
         ("{ni} 밤에 몇 번 깼어?", "두 번 깼어."), ("장 보러 가야 하는데.", "같이 가자."),
         ("{ni} 이유식 잘 먹어?", "응, 잘 먹어."), ("이번 달 관리비 나왔어.", "얼마 나왔어?"),
         ("토요일에 낚시 가도 돼?", "일찍 와."), ("수업 준비해야 하는데.", "내가 {n} 볼게."),
         ("전세 만기가 내년이지?", "응, 슬슬 알아봐야지."), ("어제 야구 봤어?", "졌어. 말도 마."),
         ("화분에 꽃 폈더라.", "응, 예쁘지?"), ("{ni} 예방접종 언제지?", "다음 주 화요일.")]
ADULT_ROLE = [("내가 설거지할게.", "그래, 당신이 해."), ("나 오늘 좀 늦어.", "알았어, 조심히 와."), ("당신 커피 마실래?", "응, 나도 줘."),
              ("내 휴대폰 어디 있지?", "당신 주머니에 있잖아."), ("나 먼저 씻을게.", "그래, 나는 이따가."), ("이거 당신 거야?", "아니, 내 거 아니야."),
              ("{n} 내가 재울게.", "그래, 고마워."), ("나 배고파.", "나도. 밥 먹자.")]
MOM_GRANDMA = [("엄마, 반찬 고마워.", "그래, {sx} 많이 먹여라."), ("엄마, 커피 드실래요?", "아니, 나는 됐다."),
               ("엄마, 나 요즘 너무 피곤해.", "애 키우는 게 다 그렇지."), ("서영아, 밥은 먹고 다니냐?", "응, 엄마. 잘 먹어."),
               ("서영아, 이거 {n} 줘라.", "엄마, 뭘 또 사 왔어."), ("엄마, 나 어릴 때도 이랬어?", "너는 더 했다.")]
KID_TALK = [("kid", "teacher", "선생님, 물 주세요.", "그래, 여기 있어."), ("kid", "teacher", "선생님, 나 이거 할래.", "그래, 해 봐."),
            ("kid", "other", "엄마! 엄마 안아 줘.", "그래, 이리 와."), ("kid", "other", "엄마, 나 까까 줘.", "밥 먹고 먹자."),
            ("kid", "kid", "이거 내 거야.", "아니야, 같이 하자."), ("kid", "kid", "나도 할래.", "그래, 같이 해."),
            ("kid", "other", "아빠, 같이 놀자.", "그래, 뭐 하고 놀까?"), ("kid", "teacher", "선생님, 나 쉬 마려워.", "그래, 화장실 가자."),
            ("kid", "other", "엄마, 나 저거 줘.", "이거? 여기 있어."), ("kid", "kid", "싫어, 내 거야.", "나도 하고 싶어."),
            ("teacher", "kid", "민준아, 뭐 줄까?", "공 주세요."), ("other", "kid", "하윤아, 배고파?", "응, 배고파. 밥 줘.")]
ELICIT_PHRASE = [(14, "'엄마, 안아 줘' 해 봐.", [("안아",), ("줘", "주세요")]),
                 (14, "'맘마 주세요' 해 봐.", [("맘마", "밥"), ("주세요", "줘")]),
                 (16, "'물 주세요' 해 봐.", [("물",), ("주세요", "줘")]),
                 (18, "'아빠, 같이 놀자' 해 봐.", [("같이", "놀자")]),
                 (20, "'나도 할래' 해 봐.", [("나도",), ("할래",)]),
                 (18, "'이거 주세요' 해야지.", [("이거",), ("주세요", "줘")])]
REQ = ("줘", "주세요", "할래", "놀자", "가자")
PAR_MARK = ["줄게", "줄까", "기다려", "해 봐", "잘했어", "옳지", "우리 아들", "우리 딸"]
CHILD_MARK = ["줘", "주세요", "할래", "놀자", "싫어", "나도", "내 거"]


def perspective(utt, name):
    nm = name + ("이" if has_final(name) else "")
    par = any(m in utt for m in PAR_MARK + ["우리 " + name, "우리 " + nm, josa(name, "아/야") + " ", josa(name, "아/야") + ","])
    par = par or utt.rstrip(".?!~ ").endswith(josa(name, "아/야"))
    child = any(m in utt for m in CHILD_MARK)
    return par, child


TENSE = [("당신이 좀 봐.", "나도 피곤해."), ("맨날 나만 해.", "알았어, 내가 할게."),
         ("휴대폰 좀 그만 봐.", "잠깐 본 거야."), ("왜 이렇게 늦었어?", "일이 많았어.")]

OBJ_LINES = {"공": ["데굴데굴 굴러간다.", "공 던져 볼까?", "통통통."], "곰": ["곰돌이 안아 줘.", "곰돌이 코 자네."],
             "책": ["책 읽을까?", "책장을 넘겨 봐."], "딸랑이": ["딸랑딸랑.", "흔들어 봐."],
             "블록": ["쌓아 볼까?", "무너졌네!", "높이 높이 쌓자."], "빵빵": ["빵빵, 지나갑니다.", "부릉부릉."],
             "인형": ["인형 안아 줘.", "인형 예쁘다."], "컵": ["컵으로 마셔 볼까?"], "북": ["둥둥둥.", "두드려 봐. 둥둥."],
             "거울": ["거울 속에 누구지?", "{ni}네. {ni} 여기 있네."], "모빌": ["빙글빙글 돌아가네."],
             "숟가락": ["숟가락으로 떠 봐."], "크레파스": ["쓱쓱 그려 봐.", "무슨 색으로 그릴까?"],
             "퍼즐": ["여기에 맞춰 볼까?", "딱 맞았네!"], "꽃": ["꽃 냄새 맡아 볼까?"], "나무": ["나무가 크다."],
             "새": ["짹짹."], "멍멍이": ["멍멍!", "멍멍이가 꼬리를 흔드네."], "야옹이": ["야옹."],
             "미끄럼틀": ["슈웅 내려온다!"], "그네": ["흔들흔들."], "모래": ["모래가 까끌까끌하지?", "두꺼비 집 지을까?"],
             "기차": ["칙칙폭폭.", "기차가 떠납니다."], "물감": ["물감을 콕 찍어서 쓱."], "실로폰": ["딩동댕."],
             "야구공": ["아빠랑 캐치볼 하자."], "소꿉놀이": ["맛있게 요리해 주세요."], "공룡": ["어흥! 공룡이다."],
             "자전거": ["따릉따릉.", "페달을 밟아 봐."]}

LEX = {"엄마": ["엄마", "음마", "엄머", "엄먀"], "아빠": ["아빠", "압빠", "아바", "아뻐"],
       "맘마": ["맘마", "맘맘", "맘먀", "맘머"], "할머니": ["할머니", "함머니", "하머니", "할미"],
       "선생님": ["선생님", "선샌님"], "우유": ["우유"], "까까": ["까까"], "아파": ["아파", "아야"],
       "안아": ["안아", "아나"], "싫어": ["싫어", "시러"], "아니": ["아니", "아냐"], "안녕": ["안녕", "안냥", "아녕"],
       "빠빠이": ["빠빠이"], "주세요": ["주세요", "주세여", "두세요"], "이거": ["이거", "이고"], "뭐야": ["뭐야", "머야"],
       "좋아": ["좋아", "조아"], "무서워": ["무서워", "무서"], "고마워": ["고마워", "고맙습니다"], "응가": ["응가"],
       "같이": ["같이", "가치"], "뜨거": ["뜨거"], "놀자": ["놀자"], "할래": ["할래"], "가자": ["가자"], "나도": ["나도"],
       "웃겨": ["웃겨", "우껴"], "재밌어": ["재밌어", "재미써", "재밌"], "화나": ["화나", "화났"], "슬퍼": ["슬퍼"],
       "속상해": ["속상"], "봐": ["봐"],
       "밥": ["밥"], "물": ["물"], "네": ["네"], "응": ["응"], "줘": ["줘"], "더": ["더"], "또": ["또"], "코": ["코"], "쉬": ["쉬"]}
OBJ_VAR = {"빵빵": ["빵빵", "빠방"], "멍멍이": ["멍멍"], "야옹이": ["야옹"], "딸랑이": ["딸랑"], "숟가락": ["숟가락", "수까락"],
           "크레파스": ["크레파스", "크레파"], "미끄럼틀": ["미끄럼"], "전화": ["전화", "여보세요"]}
AMBIG = {"마마": ("맘마", "엄마"), "음맘": ("맘마", "엄마"), "빠빠": ("아빠",), "바바": ("아빠",)}
PERSON_WORD = {"엄마": "mom", "아빠": "dad", "할머니": "grandma", "선생님": "teacher"}
FOOD_WORDS = ("맘마", "밥", "우유")
ELICIT = [(7, "엄마 해 봐. 엄마.", "엄마"), (7, "아빠 해 봐. 아빠.", "아빠"), (9, "맘마 해 봐. 맘마.", "맘마"),
          (10, "안녕 해 봐. 안녕.", "안녕"), (10, "빠빠이 해 봐. 빠빠이.", "빠빠이"), (11, "물 해 봐. 물.", "물"),
          (12, "주세요 해 봐. 주세요.", "주세요"), (20, "고맙습니다 해야지.", "고마워")]
KEYS = [("hungry", ["배고", "맘마 먹", "밥 먹"]), ("feed_solid", ["먹어", "먹네", "먹자", "냠냠", "씹어", "한 입"]), ("water", ["물 마", "물 줄"]),
        ("sleep", ["자자", "졸려", "코 자", "잘 자"]), ("diaper", ["기저귀", "응가", "쉬 했"]), ("bath", ["목욕", "씻"]),
        ("soothe", ["울지", "괜찮아", "뚝"]), ("pain", ["아파", "아야", "호 해"]), ("no", ["안 돼", "안돼", "지지", "하지 마"]),
        ("praise", ["잘했", "옳지", "박수", "잘한다", "최고"]), ("book", ["책", "읽"]), ("face", ["까꿍", "짝짜꿍", "도리도리", "뽀뽀"])]
CORPUS_NAMES = ["종현", "세윤", "예주", "지원", "찐이"]
GENERIC_KEYS = ["face", "babble", "chat24"]
ADULT_CODES = {"MOT": "mom", "FAT": "dad", "GRA": "grandma", "GMO": "grandma", "GRM": "grandma"}


def clean_chat(s):
    s = re.sub(r"\x15.*?\x15", " ", s)
    s = re.sub(r"<[^>]*>\s*\[/+\]|\S+\s*\[/+\]", " ", s)
    s = re.sub(r"\[[^\]]*\]|&[=\-~+]?\S+|\(\.+\)|\+\S*|<|>|[“”\"]", " ", s)
    s = re.sub(r"\b(xxx|yyy|www)\b|@\w+|_", " ", s)
    s = re.sub(r"[^가-힣 .?!,~]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ,")
    s = re.sub(r"\s+([.?!,])", r"\1", s)
    return s if (s and s[-1] in ".?!~") else (s + "." if s else "")


def read_cha(path):
    texts = []
    if os.path.isfile(path) and path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.lower().endswith(".cha"):
                    texts.append(z.read(n).decode("utf-8", "ignore"))
    else:
        for root, _, files in os.walk(path):
            for f in files:
                if f.lower().endswith(".cha"):
                    texts.append(open(os.path.join(root, f), encoding="utf-8", errors="ignore").read())
            for f in files:
                if f.lower().endswith(".zip"):
                    with zipfile.ZipFile(os.path.join(root, f)) as z:
                        for n in z.namelist():
                            if n.lower().endswith(".cha"):
                                texts.append(z.read(n).decode("utf-8", "ignore"))
    out = []
    for txt in texts:
        lines = []
        for ln in txt.splitlines():
            if ln.startswith("\t") and lines:
                lines[-1] += " " + ln.strip()
            else:
                lines.append(ln)
        age, names, ads = None, set(), False
        for ln in lines:
            low = ln.lower()
            if ln.startswith("@ID:") and "|CHI|" in ln:
                m = re.search(r"\|(\d+);(\d+)", ln)
                if m:
                    age = int(m.group(1)) * 12 + int(m.group(2))
            elif ln.startswith("@Participants:"):
                m = re.search(r"CHI\s+(\S+)\s+Target_Child", ln)
                if m and re.fullmatch(r"[가-힣]+", m.group(1)):
                    names.add(m.group(1))
            if "ads starts" in low:
                ads = True
            elif "ads ends" in low or "cds starts" in low:
                ads = False
            if ln.startswith("*") and ln[1:4] in ADULT_CODES and age is not None:
                if ads or "ads" in low:
                    continue
                s = clean_chat(ln.split(":", 1)[1])
                if len(plain(s)) >= 1:
                    out.append((age, ADULT_CODES[ln[1:4]], frozenset(names), s))
    return out


def speech_stats(sents):
    sents = [s for s in sents if s]
    if not sents:
        return {}
    words = [w for s in sents for w in plain(s.replace(" ", "\t")).split("\t") if w]
    n = len(sents)
    rep = sum(1 for i, s in enumerate(sents) if s in sents[max(0, i - 5):i]) / n
    w1k = words[:2000]
    return {"문장 수": n, "문장당 어절": round(len(words) / n, 2), "물음 비율": round(sum(s.endswith("?") for s in sents) / n, 3),
            "되풀이 비율": round(rep, 3), "서로 다른 낱말 비율": round(len(set(w1k)) / max(1, len(w1k)), 3),
            "한 어절 문장 비율": round(sum(1 for s in sents if len(s.split()) == 1) / n, 3)}


class Speech:
    def __init__(self, name, look="엄마", sex="아들"):
        self.name, self.look = name, look
        self.bank, self.tone, self.scenes = {}, {}, {}
        self._load_talk(SRC)
        here = os.path.dirname(os.path.abspath(__file__))
        for path in sorted(glob.glob(os.path.join(here, "talk*.txt"))):
            self._load_talk(open(path, encoding="utf-8").read())
        n = name
        ni = n + ("이" if has_final(n) else "")
        self.names = {"n": n, "ni": ni, "na": josa(n, "아/야"), "n_ul": ni + "를", "n_i": ni + "가", "n_un": ni + "는",
                      "n_ui": ni + "의", "n_do": ni + "도", "look": look, "sx": sex}
        self.lex = dict(LEX); self.lex[n] = [n + "아", n + "이", n + "야", n]
        self.w2o = {}
        for o, sp in SPOKEN.items():
            self.w2o.setdefault(sp, o)
            self.lex.setdefault(sp, OBJ_VAR.get(sp, [sp]))
        vs = [(v, w) for w, xs in self.lex.items() for v in xs] + list(AMBIG.items())
        self.variants = sorted(vs, key=lambda x: -len(x[0]))
        self.real, self.real_n, self.p_real = {}, 0, 0.6

    def _load_talk(self, text):
        key, scene = None, None
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                k, tone = line[1:-1].split(":")
                if k == "scene":
                    scene = []; self.scenes.setdefault(tone, []).append(scene); key = None
                else:
                    key, scene = k, None
                    self.bank.setdefault(key, []); self.tone.setdefault(key, tone)
                continue
            head, rest = line.split("|", 1)
            if scene is not None and ">" in head:
                spk, adr = head.split(">")
                scene.append((spk.strip(), adr.strip(), rest.strip()))
            elif key is not None:
                lo, hi = map(int, head.split("-"))
                who, txt = (rest.split("|", 1) if rest.count("|") == 1 else (None, rest))
                self.bank[key].append((lo, hi, txt.strip(), who.strip() if who else None))

    def load_real(self, path):
        rows = read_cha(path)
        mine_final = has_final(self.name)
        self.real, self.real_n, self.real_all = {}, 0, []
        for age, who, names, s in rows:
            skip = False
            s = re.sub(r"이름(아|야)(?![가-힣])", self.name + ("아" if mine_final else "야"), s)
            s = re.sub(r"찐(아|이)(?![가-힣])", lambda m: self.name + m.group(1), s) if mine_final else s
            for nm in set(names) | set(CORPUS_NAMES):
                if nm in s:
                    if has_final(nm) != mine_final:
                        skip = True
                    s = s.replace(nm, self.name)
            if skip or len(s) > 40:
                continue
            keys = [k for k, ws in KEYS if any(w in s for w in ws)] or list(GENERIC_KEYS)
            for sp, o in self.w2o.items():
                if len(sp) > 1 and sp in s:
                    keys.append("obj:" + o)
            for k in keys:
                self.real.setdefault(k, []).append((age, s))
            self.real_all.append((age, s))
            self.real_n += 1
        return self.real_n

    def fill(self, text, who="mom", obj=None):
        sp = SELF_TERM.get(who, "엄마")
        d = dict(self.names, sp=sp, sp_ga=josa(sp, "이/가"))
        if obj:
            o = SPOKEN.get(obj, obj)
            d.update(o=o, o_ya=josa(o, "이야/야"), o_i=josa(o, "이/가"), o_ul=josa(o, "을/를"), o_un=josa(o, "은/는"))
        try:
            return text.format(**d)
        except (KeyError, IndexError):
            return None

    def say(self, key, age_m, rng, who="mom", obj=None):
        self.n_say = getattr(self, "n_say", 0) + 1
        if self.real and rng.random() < self.p_real:
            pool = self.real.get("obj:" + obj if (obj and key in ("obj", "obj_join", "answer")) else key, [])
            pool = [s for a, s in pool if abs(a - age_m) <= 7]
            if pool:
                self.n_real = getattr(self, "n_real", 0) + 1
                return pool[int(rng.integers(len(pool)))]
        pool = [(t, 2.0 if w == who else 1.0) for lo, hi, t, w in self.bank.get(key, [])
                if lo <= age_m <= hi and (w is None or w == who) and ("{o" not in t or obj)]
        if not pool:
            return None
        ws = [x[1] for x in pool]; tot = sum(ws)
        r, acc = rng.random() * tot, 0.0
        for t, wgt in pool:
            acc += wgt
            if r <= acc:
                return self.fill(t, who, obj)
        return self.fill(pool[-1][0], who, obj)

    def describe(self, obj, age_m, rng):
        if obj not in DESC:
            return None
        col, size, feel, move = DESC[obj]
        o = SPOKEN[obj]
        oi, oya, oun = josa(o, "이/가"), josa(o, "이야/야"), josa(o, "은/는")
        pats = [f"{col} {oya}.", f"{col} {o}.", f"{oi} {move}.", f"{o}. {col} {o}."]
        if age_m >= 9:
            pats += [f"{size} {oya}.", f"만져 봐. {feel}.", f"{oi} {feel}.", f"{col} {oi} 여기 있네."]
        if age_m >= 15:
            pats += [f"이 {oun} {col} {oya}.", f"{size} {col} {oya}.", f"우와, {oi} {move}!", f"{o} 만져 보니까 {feel}."]
        if age_m >= 22:
            pats += [f"{oun} 무슨 색이야? {col} {oya}.", f"{o} 어때? {feel}.", f"{oi} 어떻게 해? {move}."]
        return pats[int(rng.integers(len(pats)))]

    def obj_line(self, obj, rng, who):
        lines = OBJ_LINES.get(SPOKEN.get(obj, obj), [])
        return self.fill(lines[int(rng.integers(len(lines)))], who, obj) if lines else None

    def _subst_norm(self, x):
        M = {9: 3, 10: 4, 12: 3, 13: 4, 14: 16, 5: 11}; out = []
        for ch in x:
            o = ord(ch) - 0xAC00
            if 0 <= o < 11172:
                c, v = o // 588, (o % 588) // 28
                out.append(chr(0xAC00 + M.get(c, c) * 588 + v * 28))
            else:
                out.append(ch)
        return "".join(out)

    def recognize(self, utt, hungry=False, mom_here=True):
        out = []
        for chunk in re.split(r"[ .?!,~]+", utt):
            if not chunk:
                continue
            used, hits = [False] * len(chunk), []
            for v, word in self.variants:
                if len(v) == 1:
                    if not used[0] and (chunk == v or (len(chunk) == 2 and chunk[0] == v and chunk[1] in "이가을를은는도야")):
                        used[0] = True; hits.append((0, word))
                    continue
                pos = chunk.find(v)
                while pos >= 0:
                    if not any(used[pos:pos + len(v)]):
                        used[pos:pos + len(v)] = [True] * len(v); hits.append((pos, word)); break
                    pos = chunk.find(v, pos + 1)
            if os.environ.get("SIWON_SUBST") == "1":
                if not hasattr(self, "_nvars"):
                    self._nvars = [(self._subst_norm(v), w) for v, w in self.variants if len(v) >= 2]
                nc = self._subst_norm(chunk)
                for nv, word in self._nvars:
                    pos = nc.find(nv)
                    while pos >= 0:
                        if not any(used[pos:pos + len(nv)]):
                            used[pos:pos + len(nv)] = [True] * len(nv); hits.append((pos, word)); break
                        pos = nc.find(nv, pos + 1)
            for _, w in sorted(hits, key=lambda x: x[0]):
                if isinstance(w, tuple):
                    w = w[0] if (len(w) == 1 or hungry or not mom_here) else w[1]
                if w not in out:
                    out.append(w)
        return out
