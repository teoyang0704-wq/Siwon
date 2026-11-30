import sys, os, json, gzip, time, shutil
import siwon.life as SL
from siwon.life import Life
src, dst, start_m, end_m = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = f"/home/claude/m3/{dst}_work"; shutil.rmtree(d, ignore_errors=True); shutil.copytree(f"/home/claude/m3/{src}_m{start_m}", d)
L = Life.load(d); L.dir = d
mode = "at" if os.environ.get("RL_APPEND") == "1" else "wt"
out = gzip.open(f"rec_{dst}.jsonl.gz", mode, encoding="utf-8")
ulog = gzip.open(f"utt_{dst}.jsonl.gz", mode, encoding="utf-8")
orig = SL.Stream.hear
def hear(self, who, text, tone="cds", echo=False, to_baby=True, act="auto"):
    if text:
        self._lh_text = text
        out.write(json.dumps([round(self.L.day, 4), who, int(bool(to_baby)), text, self.focus, self.touching,
                              self.place, list(self.people), list(self.reach), list(self.far), round(self.L.age_m, 2)], ensure_ascii=False) + "\n")
    return orig(self, who, text, tone, echo, to_baby, act)
SL.Stream.hear = hear
ob = SL.Stream.babble
def babble(self):
    lh = getattr(self, "_lh_text", "")
    toks, utt = ob(self)
    if utt and (os.environ.get("RL_ALLUTT") == "1" or (self.focus is not None and utt != "…")):
        nm = SL.SPOKEN.get(self.focus, str(self.focus).replace("x:", "")) if self.focus is not None else ""
        ulog.write(json.dumps([round(self.L.day, 4), round(self.L.age_m, 2), nm, utt, lh, self.recalled, self.focus is not None], ensure_ascii=False) + "\n")
    return toks, utt
SL.Stream.babble = babble
t0 = time.time()
if os.environ.get("RL_TESTDAYS"):
    L.live(int(os.environ["RL_TESTDAYS"]), verbose=0, save_every=99999); ulog.close(); out.close(); print("test ok", round(time.time() - t0, 1)); sys.exit()
for m in range(start_m + 1, end_m + 1):
    L.live(max(1, int(m * 30.44) - L.day), verbose=0, save_every=99999); out.flush(); ulog.flush()
    print(json.dumps(dict(tag=dst, 월=m, 초=int(time.time() - t0), 이름=len([k for k, v in getattr(L, "said_ctx", {}).items() if v[1] >= 2])), ensure_ascii=False), flush=True)
    if m in tuple(int(x) for x in os.environ.get("RL_SAVE", "24").split(",")):
        L.dir = f"/home/claude/m3/{dst}_m{m}"; Life.save(L); L.dir = d
out.close(); ulog.close()
shutil.rmtree(d, ignore_errors=True)
