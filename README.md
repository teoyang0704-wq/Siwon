# Siwon (백시원): a simulated Korean baby

Siwon is a simulated Korean infant. It starts with no language and learns from the speech its simulated family directs to it, and from hearing its own voice. Its growth schedules (body, babble stages, consonant inventory size) come from published infant data. No numbers were fit to the tests below.

Each test was written down before it was run, in `predictions_log_ko.txt` (Korean). **An English summary of every reported test, including the failures, is in `PREDICTIONS_SUMMARY_EN.md`.** Pass/fail criteria were never changed after seeing results.

**How this was made:** I (Teo Yang) designed the experiments, chose the human data, and checked every result. The code was written with an AI assistant (Claude).

## Results

1. **Cochlear implant (Figure 1).**
   - Raised deaf, Siwon did not start consonant + vowel babbling.
   - With hearing switched on at 12 or 18 months, it reached the onset threshold 3–4 months and 1–2 months later. Real children with implants start within about 1–6 months (Schauwers et al. 2004; Ertmer & Jung 2012), faster than hearing babies (7–9 months from birth).
   - Like real children, Siwon needed fewer months of hearing when the implant came later. Ertmer & Jung (2012) children: Spearman ρ = −.68 (I looked at these data before comparing, so this part is exploratory). Schauwers et al. (2004): negative correlation for the 0.2 canonical babbling ratio criterion.
   - Control: freezing the babble-stage schedule at its 6.5-month level delayed onset by about 2 months at both ages, but the later implant was still faster. My predicted delay (about 10 months) was wrong, because canonical syllables also come from early words, which I did not freeze.
2. **Autism-like version (Figure 2).** Two attention differences measured in infants later diagnosed with autism were lowered one at a time: joint engagement (Adamson et al. 2009) and looking at the named object (Bianco & Yu 2025). Looking at the named object explained more of the word-comprehension gap than joint engagement did, in 4 of 4 simulated children. Together they explain about 45% of the human gap (Iverson et al. 2018) in log units.
3. **Word comprehension.** Looking-while-listening accuracy on matched nouns was compared with Peekbank infants at 12–24 months, using the human measurement procedure. It is close (gaps −.021 to +.051 across 4 children, about .02–.03 too high on average), but my strict pre-registered criteria narrowly failed (1 of 4 children passed). Which words are hard does not match.
4. **Babble consonants.** Korean mothers' speech has ㄱ /k/ as its most frequent onset, but Korean 9-month-olds babble ㅁ/ㅂ/ㅎ first (Ha et al. 2015). A non-auditory default taken from deaf infants' babble (Stoel-Gammon 1991), shifted toward heard speech by the same auditory-motor skill, reproduces the 9- and 12-month inventories in 6/6 runs. Removing the default fails in 2/2 control runs.

## Known failures

- First words are not yet like real babies. 아빠 never appears in the hearing runs.
- At 18 months, there is too much canonical babble, and ㄹ enters the consonant inventory too early.
- For very early implants (6–9 months), real children start babbling faster than the model (first babbles: about 1.6 months after activation on average in Schauwers et al. 2004).
- Babbling is learned only by hearing itself, so non-vocal social feedback (smiles, touch) cannot change it, unlike real infants (Goldstein, King & West 2003).
- The simulated world is not real home recordings.

## Language

The baby learns Korean, so the speech data and many strings in the code are Korean on purpose. I removed the (Korean) code comments from this public copy to keep it clean. Where each number comes from is written in the prediction log, and a fully commented version is available on request. The README and `PREDICTIONS_SUMMARY_EN.md` are in English. I am happy to translate any part on request.

## Files

All files are in the top folder of this page (they were uploaded from a tablet, so the folders were flattened).

- Model code: `brain.py`, `life.py`, `hippo.py`, `fastword.py`, `motor.py`, `speech.py`, `world.py`, and the other `.py` / `.c` / `.so` / `.txt` / `.json` files that make up the `siwon` package.
- Run and analysis scripts: `run_new.py`, `resume_log.py`, `birth_run.sh`, `canon_track.py`, `hippo_replay.py`, `asd*`, `fig*`, and others.
- Settings: `FIX3_FLAGS` (current best setup), `AP7_FLAGS`, `BH2_FLAGS`, `BD_FLAGS`, `NEWENV`, `BASE_ENV`.
- Prediction log: `predictions_log_ko.txt` (Korean, the record), `PREDICTIONS_SUMMARY_EN.md` (English summary), `how_to_reproduce_ko.txt`, `speech_battery_ko.txt`.
- Figures: `Figure1_cochlear_implant.png`, `Figure2_autism_like.png`, `fig1_comprehension.png`, `fig2_ablations.png`, `fig3_babble_consonants.png`.

**To run the code, download `siwon-github.zip`.** It has the same files in the original folder layout (`siwon/`, `scripts/`, `config/`, `prereg/`, `figures/`). Many scripts contain fixed local paths, which need to be changed. The `.so` files are compiled for Linux x86-64 from the `.c` files.

## Data not included

Please get these under their own terms: TalkBank CHILDES Korean corpora (Ko, Ryu, Jiwon), Peekbank (`1_d_trial.csv`), Korean CDI norms (Wordbank).

