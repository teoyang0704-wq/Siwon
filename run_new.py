import sys, os, json, gzip, time, numpy as np
import siwon.life as SL
from siwon.life import Life
tag, objseed = sys.argv[1], sys.argv[2]
gs = int(sys.argv[3]) if len(sys.argv) > 3 else 1; ls = int(sys.argv[4]) if len(sys.argv) > 4 else 2; END = int(sys.argv[5]) if len(sys.argv) > 5 else 24
d = f"/home/claude/m3/{tag}"
L = Life.new(d, birth="2026-11-12", genome_seed=gs, life_seed=ls)
out = gzip.open(f"rec_{tag}.jsonl.gz", "wt", encoding="utf-8")
orig = SL.Stream.hear
def hear(self, who, text, tone="cds", echo=False, to_baby=True, act="auto"):
    if text: self._lh_text = text
    if text and self.L.age_m >= 9:
        out.write(json.dumps([round(self.L.day, 4), who, int(bool(to_baby)), text, self.focus, self.touching,
                              self.place, list(self.people), list(self.reach), list(self.far), round(self.L.age_m, 2)], ensure_ascii=False) + "\n")
    return orig(self, who, text, tone, echo, to_baby, act)
SL.Stream.hear = hear
ulog = gzip.open(f"utt_{tag}.jsonl.gz", "wt", encoding="utf-8") if os.environ.get("RL_ALLUTT") == "1" else None
if ulog is not None:
    _ob = SL.Stream.babble
    def babble(self):
        toks, utt = _ob(self)
        if utt:
            nm = SL.SPOKEN.get(self.focus, str(self.focus).replace("x:", "")) if self.focus is not None else ""
            ulog.write(json.dumps([round(self.L.day, 4), round(self.L.age_m, 2), nm, utt, getattr(self, "_lh_text", ""), self.recalled, self.focus is not None, round(float(self.L.__dict__.get("cb_k", 0.0)), 4)], ensure_ascii=False) + "\n")
        return toks, utt
    SL.Stream.babble = babble
t0 = time.time()
SAVE = tuple(int(x) for x in os.environ.get("RN_SAVE", "3,5,9,12,15,18,21,24").split(","))
for m in range(1, END + 1):
    L.live(max(1, int(m * 30.44) - L.day), verbose=0, save_every=99999); out.flush()
    dd = L.diary[-28:]
    cds = np.mean([sum(len(t.split()) for t in e.get("utts", [])) for e in dd])
    print(json.dumps(dict(tag=tag, 월=m, 초=int(time.time() - t0), 하루발화=round(float(np.mean([e["n_utts"] for e in dd])), 1),
                          말한낱말=dict(sum((__import__("collections").Counter(e["words"]) for e in dd), __import__("collections").Counter()).most_common(8))), ensure_ascii=False), flush=True)
    if m in SAVE:
        L.dir = f"/home/claude/m3/{tag}_m{m}"; Life.save(L); L.dir = d
out.close()
if ulog is not None: ulog.close()
import shutil; shutil.rmtree(d, ignore_errors=True)
