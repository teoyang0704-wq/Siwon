# Pre-registered tests: English summary

The full record is `predictions_log_ko.txt` (Korean), in the order it was written. Each prediction there was written before the run. This file is an English summary of the tests reported in the README. If the two disagree, the Korean log is the record.

Rules I followed: write the prediction, the pass/fail rule and my expected chance of passing before running; never change a rule after seeing results (new rules apply only to new runs); report failures too.

---

## 1. Cochlear implant

**CI**. A child raised deaf from birth (BD34) gets hearing at 12 or 18 months.
- Rule: at both ages, the first month in which consonant + vowel vocalizations reach 15% must fall 1–6.5 months after hearing starts (real children: Schauwers et al. 2004; Ertmer & Jung 2012). Expected 60%.
- Hand calculation before running: about 4.0 months (12 mo) and 2.8 months (18 mo).
- Result: **pass.** 3–4 months (12 mo), 1–2 months (18 mo).

**Age at implant, exploratory**. I had already seen these data, so this is not a test. In Ertmer & Jung (2012, Table 3, 12 children), later implants needed fewer months: Spearman ρ = −.68, p = .015. The model shows the same direction, with a mean error of 2.0 months; the human data were sampled every 3 months.

**CIS** (written before reading the paper's details). Test on Schauwers et al. (2004).
- Rule: (1) per-child error ≤ 2 months for at least 8 of 10 children; (2) negative correlation between implant age and months to onset. Expected 45%.
- Result: (1) **could not be tested.** Per-child values are only in a figure. (2) **Direction matches** for the 0.2 canonical babbling ratio criterion (R² = .60).
- Weakness found: for the "first babbles" criterion, real children start about 1.6 months after activation on average, with no clear age effect. The model is slower for early implants.

**CIF / CIF18**. Control: freeze the babble-stage schedule at the 6.5-month level.
- Prediction: onset after implant would take about 10 months, outside 6.5. Expected 85%.
- Result: **prediction wrong.** Onset came about 2 months later than without the freeze (5–6 months and 3–4 months), and the later implant was still faster. My hand calculation counted only babbling. It ignored early words, which also contain consonant + vowel syllables.

**CIR**. Replication with 2 new deaf children grown with the current code.
- Rule: same as CI, 4 of 4 runs pass. Expected 70%.
- Result: **pass, 4/4.** Implant at 12 months: 4–5 months to onset (both children). At 18 months: 3–4 and 2–3 months. The later implant was faster in both. Together with the first child: 6/6 inside the human range.

## 2. Autism-like attention

**ASD-A**. I lowered two attention measures to the values measured in autistic children:
- joint engagement (Adamson et al. 2009);
- looking at the named object, .35 vs .46 (Bianco & Yu 2025).

The rule was that the word-comprehension ratio (autism-like / typical) at 12 and 14 months should be .25–.50 in both children, versus a human value of about .33–.36 (Iverson et al. 2018). Expected outcome: "not enough", 85%.
- Result: ratios .50–.67, so these two differences alone are **not enough** (as expected). They explain about half of the human gap in log units.
- Note: the autism values come from 30- and 38-month-olds and were applied to younger ages.

**ASD-B, sensitivity**. I also cut naming input by one third. The rule failed (one value below .25): together, the three differences reach or slightly exceed the human gap.

**ASD-decomposition, 4 children**. Each difference was applied alone.
- Rule: in all 4 children, looking-at-named-object alone lowers comprehension more than joint engagement alone at 14 months, and its share ln(REF) / (ln REF + ln JE) is > .5. Expected 55%.
- Result: **replicated, 4/4.** Both differences together explain about 45% of the human gap.
- Honest note: the analysis script first dropped child 41 (joint engagement had no effect there), which made it look "not replicated". I recomputed with the pre-written formula.

## 3. Babble consonants

**AMPRIOR**. Babble consonants mix a default taken from deaf infants' babble (Stoel-Gammon 1991) with heard speech. The weight on heard speech is the same auditory-motor skill that times canonical babbling. No new fitted numbers.
- Rules: 9- and 12-month consonant lists inside Korean infant data (Ha et al. 2015), and onset month ≤ 10.
- Result: **6/6 runs pass** (9 mo, 12 mo, onset). A control without the default **fails 2/2**: it babbles ㄱ/ㅈ/ㄹ first, with no lip consonants.
- Failures in the same runs: vocal-type proportions at 12 months (A12) failed in 1 of 2 children at the boundary; first words failed; at 18 months there was too much syllabic babble, and ㄹ/ㅅ came in too early.

## 4. Word comprehension (looking-while-listening, Peekbank)

Several pre-registered versions. The model was compared with Peekbank infants on matched nouns at 12–24 months. I applied the human measurement (two pictures, reaction time, looking away), with its constants taken from older children's data, not from the comparison ages.
- Strict rules (±.03 in every age bin, or within 2 word-level SEs) **narrowly failed**. One of 4 children passed.
- Across 4 children, gaps were −.021 to +.051. The model is on average .02–.03 too high, and it rises a little less steeply than infants do.
- Word-level order (which words are hard) did not match. A predicted ablation (removing joint-engagement binding should make the model learn too fast) **failed**.

## 5. Blind tests (judged by me, so not independent)

At 12 months, I could not tell Siwon's answers from real Korean children's (11/24 correct; pass). At 18 months, I could (17/24; fail). The reasons were too much babbling and no imitation of new words.
