# Why do children need about 1,000 times less language than AI models? A rough estimate and a test

Teo Yang (high school student, Toronto). An AI assistant (Claude) wrote the code; I designed and checked the tests. Every test below was written down before it was run, and failures are reported. Code: `big_mechanism_tests.zip`. Full test log: `TEST LOG 2026-11-30 EN.pdf`.

## The question

Children learn language from fewer than 100 million words. Language models use 1,000 to 10,000 times more (Warstadt et al., BabyLM findings). Is there one learning mechanism that explains this, or is the gap made of several parts?

## What I ruled out (small simulations)

| Candidate | Result | Why it stops there |
|---|---|---|
| Choosing what to learn (asking, pointing) | 1.5x realistic, 8.7x at most | Capped near the log of vocabulary size |
| Narrowing down meanings (mutual exclusivity, sentence frames, shape bias, whole-object bias) | up to about 20x in plausible settings | Capped by how ambiguous a scene is |
| Learned biases that switch on during learning | Make learning speed up (like children), but add little total efficiency | Built-in structure gives efficiency, learned structure gives speed-up; they trade off |
| Fast memory for surprising or social moments, plus sleep | about 2x in my toy | |
| Being taught (adult picks examples), with 7% of naming moments being highly informative (Medina et al. 2011) | adds about 3 to 18x | |

A combined model first looked like it gave 188x. A sensitivity check showed this came from one setting I chose, so I report it as a failure. A prediction from real child data (Wordbank) also failed: object categories named by shape did not speed up more than other categories.

## Where the gap actually is

At child-sized data, grammar is nearly solved: the best BabyLM model is within 2.5 points of humans on BLiMP (Hu et al. 2024). World knowledge is not: child-sized models often stay near chance on EWoK (some papers question this test), and even 70B models are below humans (Ivanova et al.).

## The estimate (published numbers only, nothing fitted)

1. **How often a useful example appears.** In text, a single-color object is mentioned with any color only 1.5% (Wikipedia) to 5.6% (Google Ngrams) of the time, and the most common color in text is the true color for only 25 to 44% of objects (Paik et al. 2021). A child sees the color every time. Ratio: roughly **41 to 262 times**.
2. **How many examples are needed.** Language models store a fact well after about 100 to 1,000 exposures (Allen-Zhu & Li 2024). Children of 3 to 4 remember a new fact after one or two (Markson & Bloom 1997); I allow 1 to 10. Ratio: **10 to 1,000 times**.

Product: **about 400 to 260,000 times, middle about 10,000**, which overlaps the observed 1,000 to 10,000. So two things together, **learning by seeing the world directly** and **remembering after one or two exposures**, could be enough, at least for simple world knowledge.

## Why images did not help earlier models

Most vision-language models still learn through text. Captions carry the same reporting bias as text (Kamath et al. 2026). Multimodal LLMs reasoning through text are near chance on intuitive physics, while a model that predicts video in a learned representation space is not (Garrido et al. 2025). But the same kind of model trained on infant headcam video did not learn intuitive physics (arXiv 2512.06232), so seeing alone may not be enough.

## Weak points

The range is very wide. I assume the two factors are independent. The estimate covers simple properties and facts, not social or causal knowledge. My own toy memory model gave only 2x, which does not fit well.

## Related work, and what may be new

Each part has been proposed before: prior concepts, grounding and social input (Frank 2023); perceptual reporting bias in text (Ivanova et al.; Paik et al. 2021); episodic memory as one reason machine learning is less data-efficient (arXiv 2509.16189); intuitive physics or world models learned from video, including a single child's view (Garrido et al. 2025; Aw et al. 2026); vision added to small language models without a clear gain (Amariucai & Warstadt 2023); and an agent trained on children's home recordings (Raviv, Hasson et al. 2026). What I did not find: a calculation that multiplies measured factors to reproduce the size of the gap, or upper bounds for the learner-side mechanisms above. Not finding it does not mean it does not exist.

## A test that could prove this wrong

Same language budget (for example 10M words), five learners: (1) text only, (2) plus captioned images, (3) plus self-supervised video, (4) plus fast episodic memory, (5) video plus memory. Measure how much data each needs on a world-knowledge test and on a grammar test.

- **Prediction:** only (5) saves 100x or more on world knowledge. Grammar barely changes. Removing either part removes most of the gain.
- **This idea is wrong if** (5) saves less than 10x.

## References

Allen-Zhu & Li (2024/2025) Physics of Language Models 3.3, ICLR. Amariucai & Warstadt (2023) arXiv 2402.17936. Aw et al. (2026) arXiv 2604.10333. Frank (2023) Trends Cogn Sci 27. arXiv 2509.16189 (episodic memory and latent learning). Frank (2026) arXiv 2608.17120. Garrido et al. (2025) arXiv 2502.11831. Hu et al. (2024) BabyLM 2nd findings. Ivanova et al. (2025) EWoK, TACL. Kamath et al. (2026) arXiv 2602.23351. Markson & Bloom (1997) Nature 385. Medina et al. (2011) PNAS 108. Paik et al. (2021) arXiv 2110.08182. Raviv, Hasson et al. (2026) Science / bioRxiv 1kD. Warstadt et al. (2023) BabyLM findings.
