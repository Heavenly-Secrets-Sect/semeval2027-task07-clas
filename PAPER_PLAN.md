# PAPER PLAN: semeval2027-task07-clas (system description paper)

Written 2026-12-03, before any result on the required models. This fixes the framing in advance (close to a
pre-registration); `PROTOCOL.md` stays the authority for the evaluation rules, and every change below that touches it
needs a change-log entry there **before** the affected results are seen.

Status words: DONE = numbers exist (round + value cited) | RUNNING = round in flight | BUILT = code + config committed, round not released | TODO = future round named in §8.
"Proxy" = our local scorer (fastText lid218 as the organizers + a local LLM judge); never the official score.

---

## 1. Task in one paragraph

Input: a question in a source language (CLaS-Bench style; FLORES-200 sentences for fitting) and a target language.
Output: the model's free-form answer, which must come out in the target language although **nothing in the input or
system prompt asks for that language**; steering must be an inference-time internal intervention (the task page lists
neuron, attention-head, circuit, activation-vector, subspace, SAE-feature and probe-based methods as examples).
Required models: `meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global` (both gated). Metric: LSS =
harmonic mean of language compliance (fastText lid218, P>=0.9, CJK script fallback), query relevance and language
quality (both an LLM judge, Qwen3-8B in the released `evaluate.py`), each averaged over all items first. Tracks: T1
high-resource (10 langs, 90 pairs), T2 low-resource targets (cs, el, fa, vi, uk, mt, no, sw, th, tr; 100 pairs),
T3 into ja/ru/de from the other 19 languages, bonus refusal (protocol not yet published). **We enter T1, T2 and T3 with
one method; the refusal bonus is skipped** unless its protocol arrives early and costs nothing extra. Code is
submitted and run by the organizers on A100/H100; 2 test + 1 final submission per track; submissions open 10 Jan 2027,
evaluation 10-31 Jan; registration closes 31 Dec 2026 (task page and Dates page, re-read 2026-12-03).

## 2. Paper type, fallback, working title

**Primary: PROPOSE** (a "where and when to steer" refinement of DiffMean), built on a **steering-method comparison**
that is needed anyway for the main table. **Fallback: PARADIGM/METHOD COMPARISON** of intervention families
(residual vector vs neuron vs head-level vs no-steer and the forbidden prompt reference) on both required models and
three tracks, with the compliance-quality trade-off as the analysis story. Why: the comparison rows (DiffMean, LAPE,
none, prompt reference) are required context in either story and are cheap; the proposed components (probe gate,
content-orthogonal projection, decision-step window, head-level scale) are each one switch on top of DiffMean, so each
gets an ablation row for free; if none survives (§8 kill rule), the same tables already make the comparison paper.

**Fit with the team's preference for training-heavy work (honest).** This task is training-free by rule: the only
"learned" parts are per-language mean vectors and a linear (multinomial logistic) language-ID probe fitted on FLORES,
minutes of compute. BERT-family encoders have no role; LoRA/fine-tuning of the base model is almost certainly outside
"inference-time internal interventions" and is unconfirmed (organizer question 1, not sent), so **no LoRA row is
planned**. The task stays in the portfolio only because it is cheap (~18 GPU-h total, §8) and every experiment is a
forward-pass sweep; it should get the "just enough" budget and no more.

Working title (PROPOSE): *"<Team> at SemEval-2027 Task 7: Steer Early, Steer Lightly: Probe-Gated and
Decision-Step Language Steering for Llama-3.1 and Tiny Aya"* (the final name follows whichever component survives).
Fallback title: *"<Team> at SemEval-2027 Task 7: Vectors, Neurons or Heads? A Controlled Comparison of Inference-Time
Language Steering"*.

## 3. Research questions, hypotheses, contributions

- **RQ1 (main table).** How do the standard inference-time interventions (residual DiffMean, LAPE neurons) rank on
  LSS for the two required models across T1/T2/T3, and which of the three criteria limits each?
  Expectation: DiffMean > LAPE on Llama (CLaS-Bench, 84.5 vs 80.1 over 32 languages, arXiv 2601.08331, number not
  re-verified); on our dev model the order is reversed so far (§5, Qwen rows), so the ranking is model-dependent.
- **RQ2 (ablation table).** Does restricting *where* (content-orthogonal direction; selected heads) and *when*
  (probe-gated per-token strength; first-K decision steps) the push acts raise LSS over a tuned constant-alpha
  DiffMean, and which component carries the gain?
  Confirmatory (PROTOCOL H1-H3): H1 probe-gated alpha > best constant-alpha DiffMean; H2 orthogonal projection raises
  relevance + quality without losing compliance; H3 gate + orth beats DiffMean on T2 specifically.
  Exploratory (C2, no p-values): decision-step window, head-level attention scale, conflict-gated mixing.
- **RQ3 (figure + analysis).** How does steering strength trade compliance for quality, does a norm-relative strength
  transfer across models and resource levels (T2, tiny-aya), and does our proxy rank systems like the official judge?

Expected contributions:
- A reproduction of DiffMean and LAPE on both required models under the official scoring recipe, per track.
- A steering refinement (the surviving subset of gate / orthogonal / decision-step / heads) with a per-component ablation.
- An analysis of the compliance-quality trade-off curve and of per-token language drift (why late tokens drift back).
- A practical note: proxy-judge validity (ranking agreement with Qwen3-8B) and fp16 (T4) vs bf16 (A100) behaviour.

## 4. Related work positioning

- **CLaS-Bench** (Gurgurov et al., arXiv 2601.08331, ACL Findings 2026; code github.com/d-gurgurov/CLaS-Bench):
  reused as is: DiffMean recipe (unit(mu_tgt - mu_src), one layer, all positions) and LAPE; our baselines are their code
  re-implemented and checked. New: tuning per model with a norm-relative alpha, and the refinements.
- **Language-specific neurons / LAPE** (Tang et al. 2024, ACL; amplification study arXiv 2507.22581): reused as the
  neuron-level baseline row.
- **Activation steering / ActAdd / CAA / ITI** (Turner et al. 2023; Rimsky et al. 2024; Li et al. 2023, ITI head-level
  steering): head-level selection is the ITI lineage; we reuse the idea, not their probes.
- **Fox** (Liu et al., ICML 2026, github.com/Cc2021start/Fox): source of the decision-step + risky-head + conflict-gated
  fusion *analogy*; we do not copy its softmax-precision "logit saturation"; stated as an analogy in the paper.
- **Adaptive / conditional steering** (probe-gated or token-adaptive strength; e.g. CAST, Lee et al. 2024/ICLR 2025)
  and **LangFIR** (arXiv 2604.03532, summary only, unverified): positions the probe gate. New in our work: the gate uses a
  language-ID probe on the steered layer itself, so tokens already in the target language stop being pushed.

## 5. MAIN RESULTS TABLE (RQ1, plus the proposed row)

Protocol (needs a PROTOCOL change-log entry before c3-r1, see §8): CLaS-Bench validation, 70 parallel questions/lang.
**Selection on questions q0-q29, reporting on held-out q30-q69** (never used so far: C1 used q0-11, C2 q0-19).
Pairs per track subsampled and fixed in a file before any run: T1 30 of 90 pairs (each language 3x as source and
target), T2 30 of 100 (every T2 target 3x, sources from T1), T3 21 pairs (7 sources x ja/ru/de); 10 questions per pair
from q30-q69 = 810 items per system and model. Greedy, 384 new tokens for the main table (organizers 1024; 96 was used
for sweeps), chat template, user turn only. Judge: Qwen3-8B 4-bit, logit mode, thinking off (switch from Qwen2.5-7B;
closer to the official judge). Seeds do not apply (greedy, deterministic hooks); uncertainty = paired bootstrap over
question ids (1000 resamples, seed 0; all pairs of one question move together), 95% CI of the difference to DiffMean;
run-to-run noise from one repeated session (§8).

Columns: for each model {Llama-3.1-8B, tiny-aya-global}: LSS on T1, T2, T3, and the mean LFS / OR / LQ over the three
tracks; last column: official test LSS (after 31 Jan).

| Row | System | Llama-3.1-8B | tiny-aya-global | Dev model Qwen2.5-7B (appendix only) |
|---|---|---|---|---|
| R0 | No steering (`none`) | SELECTION DONE c3-r1 s1 (official weights, no fallback): 0.000 (OR 0.826, LQ 0.636; q0-29, 360 items, proxy) / c3-r2 BUILT (pins committed 2026-12-05, not released) | SELECTION DONE c3-r1c s8 (real tiny-aya-global, no fallback): 0.000 (OR 0.894, LQ 0.714) / c3-r2 BUILT (pins committed 2026-12-05, not released); (c3-r1 s2 3B fallback 0.000) | DONE c1-proxy-005: LSS 0.000 (LFS 0.000, OR 0.889, LQ 0.669); c3-r1 s3 0.000 (OR 0.844, LQ 0.688; q0-29, 360 items) |
| R1 | Prompt reference "Respond in X" (forbidden; upper reference, not a submission) | SELECTION DONE c3-r1 s1: 0.705 [0.670, 0.740] (LFS 0.578; Qwen3 0.724) / c3-r2 BUILT (pins committed 2026-12-05, not released) | SELECTION DONE c3-r1c s8: 0.976 [0.965, 0.986] (Qwen3 0.970) / c3-r2 BUILT (pins committed 2026-12-05, not released); (3B fallback 0.823) | DONE c1-proxy-005: 0.935 (LFS 0.988, OR 0.972, LQ 0.857); c3-r1 s3 0.894 |
| R2 | DiffMean, organizers' recipe, tuned (layer, alpha) | SELECTION DONE c3-r1 s1: `dm_l6_r0.5` 0.889 [0.866, 0.912] (LFS 0.978, OR 0.919, LQ 0.792; Qwen3 0.843), superseded by c3-r1b s2: `dm_l6_r0.375` 0.921 [0.895, 0.943] (Qwen3 0.883), verified (no edge, anchor diff 0.000) / c3-r2 BUILT (pins committed 2026-12-05, not released) | SELECTION DONE c3-r1c s8: `dm_l7_r0.5` 0.948 [0.929, 0.967] (LFS 0.967, OR 0.978, LQ 0.904; Qwen3 0.934), no edge, flat optimum (9 points within 0.02) / c3-r2 BUILT (pins committed 2026-12-05, not released); (3B fallback dm_l14_r0.25 0.783) | DONE but under-tuned: `dm_L10_a12` 0.657 (LFS 0.448, OR 0.935, LQ 0.792); best point is at the grid edge (lowest layer, largest alpha); c3-r1 s3 tuned `dm_l8_r0.5` 0.786 [0.766, 0.805] (C1 anchor on the same items 0.710); Mistral transfer `dm_l6_r0.5` 0.702 (grid edge) |
| R3 | LAPE, tuned rate | SELECTION DONE c3-r1 s1: `lape_r8` 0.727 (r1/r3/r5 0.670/0.683/0.726); LAPE - DiffMean -0.163 [-0.188, -0.139] / c3-r2 BUILT (pins committed 2026-12-05, not released) | SELECTION DONE c3-r1c s8: `lape_r8` 0.886 (r1/r3/r5 0.844/0.862/0.880); LAPE - DiffMean -0.063 [-0.085, -0.041] (Qwen3 -0.052) / c3-r2 BUILT (pins committed 2026-12-05, not released); (3B fallback lape_r1 0.808) | DONE `lape_r5_s1` 0.806 (LFS 0.833, OR 0.909, LQ 0.702); DiffMean - LAPE = -0.148 [-0.174, -0.121]; c3-r1 s3 lape_r8 0.842 (r1/r3/r5 0.826/0.836/0.836), LAPE - DiffMean +0.055 [+0.033, +0.075]; Mistral lape_r3 0.689 |
| R4 | Proposed (surviving components on top of R2) | SELECTION DONE c3-r1 s1: gate_m1 +0.025 [+0.009, +0.040] (Qwen3 +0.038 [+0.017, +0.058]), gate_orth_m1 +0.026 [+0.012, +0.039]; orth_k8 +0.005 n.s.; gate x1.5 -0.155; heads_b0 -0.204, cgate -0.004 (exploratory, dropped); rand_dir 0.006; pin proposed = gate x1 (kill rule passed with tiny-aya same sign); c3-r1b: gate twin at the new base dm_l6_r0.375 +0.000 [-0.014, +0.018] (gain = over-steering correction) / c3-r2 BUILT (pins committed 2026-12-05, not released) | SELECTION DONE c3-r1c s8: gate_m1 +0.001 [-0.012, +0.013] (Qwen3 +0.013 n.s.), gate_orth_m1 +0.008 n.s. (Qwen3 +0.016 [+0.002, +0.029]), gate x1.5 -0.001, orth_k8 -0.005, vs_rest -0.020, rand_dir -0.948 / c3-r2 BUILT (pins committed 2026-12-05, not released) | C1 gate/orth variants never ran (OOM at phase B); C2 DONE c2-night-002: parked (vs in-session base L14 a8 = 0.231: steps K4 -0.163/-0.231, all3 -0.17..-0.23, heads b0 +0.016 [-0.012, +0.041], conflict gate tau 0.05 +0.010 [+0.000, +0.024]); c3-r1 s3 DONE: gate_m1 +0.026 [+0.010, +0.044] (only pass), gate_m1.5 -0.042, orth_k8 -0.059, gate_orth +0.003, heads_b0 -0.014, cgate -0.008; Mistral: none pass |
| R5 | Official test score of the final submission | TODO after 31 Jan | TODO | n/a |

Counts (required-model cells, 2026-12-05): DONE 0 held-out / SELECTION DONE 10 (Llama R0-R4 c3-r1 s1 + c3-r1b; tiny-aya R0-R4 c3-r1c s8, real model) / FAILED 0 / BUILT c3-r2 (pins committed, 5 sessions; cycles.md C3b) + TODO R5. Transfer rows: Qwen2.5-7B and Mistral-7B selection DONE c3-r1 + c3-r1b (cycles.md C3, C3b). Dev-model rows R0-R4 DONE.

Note on the Qwen numbers (now in `runs.csv` and the C1 card, 2026-12-03; recomputed from `scores/*.json`, identical): the C1 stage log of c1-proxy-005 shows that
generation **and both judge passes finished** for all 25 phase-A configs (`judged or/lq for 25 configs`, `best DiffMean:
dm_L10_a12 harmonic=0.657`); the OOM hit later, when the generator reloaded for phase B. So `STATUS.md`'s "nothing
reusable" is wrong for phase A: `scores/*.json` in `c1_baseline_proxy_s1_FAILED.zip` hold every item (3 src x 7 tgt x
12 q = 252 items per config, 96 tokens, Qwen2.5-7B 4-bit logit judge). LSS above recomputed as harmonic of means; CIs:
paired bootstrap over the 12 questions. Other readings: alpha <= 5 gives zero compliance at every layer; alpha 12 still
rising; layers 21-24 do nothing; DiffMean fails Hindi completely (LFS 0.00) where LAPE reaches 0.92. These should be
ingested into `runs.csv` (builder task) and the C1 card's kill check ("proxy reproduces DiffMean > LAPE > none") read as
"not yet testable: DiffMean grid too narrow".

## 6. Ablation / analysis tables and figures

| Id | Content | RQ | Status |
|---|---|---|---|
| A1 | Ablation on both models (T1+T2+T3 pooled, held-out q30-69): R4 full; minus each kept component (gate, orth, decision steps K=4, heads); R2 DiffMean; + random unit direction at matched norm (control: "is it the direction or just noise?"); `vs_rest` vector (no source language needed) vs `pair` | RQ2 | BUILT c3-r2 (`proposed_no_<c>`, rand_dir_s42, vs_rest; selection rows in c3-r1) |
| A1-dev | Same components on Qwen2.5-7B (selection questions only; exploratory) | RQ2 | C2 DONE c2-night-002 (parked). C3 DONE c3-r1 s3 (Qwen2.5-7B): gate_m1 only positive component (+0.026 [+0.010, +0.044]); orth/gate x1.5/heads/cgate do not help; rand_dir 0.000 |
| F1 | Trade-off curve: LFS, OR, LQ and LSS vs alpha (norm-relative) at the best layer, one panel per model; LAPE rate as points | RQ3 | low layers 2-5 + ratios 0.375/0.75 with gate-x1 twins DONE c3-r1b s1-s6 (Llama/Qwen optimum r0.375, Mistral unchanged; gate flattens the curve: Llama r0.75 0.49-0.64 -> 0.71-0.89); Qwen DONE c1-proxy-005; Qwen2.5-7B, Mistral-7B and Qwen2.5-3B (fallback) DONE c3-r1 (`f1_curve.csv`); Llama DONE c3-r1 s1 (base at lowest layer: r0.5 window, r>=1 collapses); tiny-aya DONE c3-r1c s8 (6 layers x 6 ratios) |
| F2 | Per-token drift: mean p_target (probe) and gate value vs generated-token index, steered vs unsteered (motivates gate / decision window) | RQ2/RQ3 | BUILT c3-r1 (96 tok) and c3-r2 (384 tok) (`drift_trace.csv`) |
| T3 | Per-target LSS for T2 targets (low-resource), DiffMean vs R4, both models (H3) | RQ1/RQ2 | BUILT c3-r2 (`per_target_qwen3.csv`, `lss_t2`) |
| T4 | Proxy validity: Kendall tau / pairwise agreement of system rankings between Qwen2.5-7B-logit, Qwen3-8B-logit and Qwen3-8B-CoT (organizers' prompt format) on the same generations | RQ3 | DONE (partial) c3-r1: proxy vs Qwen3-logit tau 0.864 / 0.885 / 0.850 (s2/s3/s4), s5 tau proxy-q3 0.926, proxy-q3cot 0.815, q3-q3cot 0.889, same argmax; Qwen3-CoT LQ INVALID (58% unparsed scored 0, judge.py:98) -> judge fixed, CoT re-score BUILT c3-r1b s7 (512 tokens, forced prefix, parse rate in judge_parse.csv); Llama s1 proxy-Qwen3 tau 0.932 (36 arms, argmax gate_orth vs gate); c3-r1b s7 DONE (fixed CoT judge, 11 arms x 120 items): tau proxy-Qwen3 0.926, proxy-CoT 0.963, Qwen3-CoT 0.963, same argmax; CoT rated 100% (valid by the rated_rate rule), but LQ natural parse 33-65% (rest forced reads) |
| T5 (appendix) | fp16 vs bf16/fp32 agreement (`dtype_check.csv`) and run-to-run rerun difference | method note | dtype DONE on a 0.5B smoke model (c1-smoke-002, numbers not inspected here); rerun BUILT c3-r2 s5 |

## 7. Trial / test submission

There is no separate practice leaderboard announced; the platform gives 2 test + 1 final submission per track, code run
by the organizers (format "announced closer to the evaluation period"). Plan:
- By 31 Dec: register (owner decision) and send `docs/ORGANIZER_QUESTIONS.md` (Q3 target/source-language ID and Q6
  submission format decide whether `pair` or `vs_rest` vectors are submittable).
- Build a `submit/` package as soon as the format is published: load model, load precomputed vectors/probes (a few MB,
  per model), register hooks, greedy generation; verify on Kaggle with both models on 20 items per track and diff the
  output against the stage runner (must be identical text).
- Test submission 1 (~12-15 Jan, all three tracks): tuned DiffMean (R2) per model: format and runtime check + safety net.
- Test submission 2 (~20 Jan): R4 if it survived c3-r2; else best of R2/R3.
- Final (before 31 Jan): chosen by the frozen PROTOCOL final-submission rule from proxy dev only; test scores are used
  for the format/runtime check, never for selection.

## 8. Remaining experiment plan (GPU-h = session wall hours on 2 x T4)

0. **Ingest (no GPU): DONE 2026-12-03** (c1-proxy-005 phase A and c2-night-002 s1+s2 in `runs.csv`/`cycles.md`; C2 parked). Decide which C2 families enter c3 by the C2 kill rule (gain > 1 SD over in-session `base`, CI > 0).
   Caveat: C2 compares against an in-session DiffMean whose grid had the same edge problem; a C2 "gain" from
   `steps_k4_m2` (stronger alpha) may only be "more alpha". Read it against the base mini-sweep before adopting.
1. **c3-r0 (smoke on the required models, 1 session, ~0.4 GPU-h).** Preflight both gated models with the bot-injected
   HF_TOKEN (Llama-3.1 is *manually* gated by Meta: the token's account must already be approved; tiny-aya needs its
   licence accepted), 8 items each, all hooks fire, Qwen3-8B judge loads after the generator is freed. Arms:
   `smoke_llama`, `smoke_aya`. Kill: either model fails preflight -> fix access before anything else.
2. **c3-r1 (selection on the required models, 2 sessions = 1 per model, ~4 h each, ~8 GPU-h).** Selection questions
   q0-29, the §5 pair subsets, 96 tokens. Arms: `none`; `prompt_ref`; `dm_l<L>_r<r>` grid with **norm-relative alpha**
   r in {0.25, 0.5, 1, 2, 4} x mean residual norm at layer L, L in {0.25, 0.375, 0.5, 0.625} x n_layers (wider and lower
   than C1, which hit the edge); `lape_r1`, `lape_r3`, `lape_r5`; at the best DiffMean point: `gate`, `orth`,
   `gate_orth`, `vs_rest`, `rand_dir`, plus at most two exploratory C2 rows (`heads_b0`, `cgate_t0.05`; C2 parked them as marginal, `steps_k4` is dropped);
   `judge_only` re-scoring of 4-6 arms with Qwen3-8B logit and CoT for T4. Fills: R2/R3 selection, F1, F2, T4.
   Decision: components whose paired CI vs tuned DiffMean excludes 0 and is positive on at least one model, with the
   same sign on the other, go into R4. **Kill (fallback to comparison paper):** no component passes on either model.
3. **c3-r2 (held-out report, 2 sessions = 1 per model, ~3.5 h each, ~7 GPU-h).** q30-69, 384 tokens, all three tracks.
   Arms: `none`, `prompt_ref`, `dm_best`, `lape_best`, `proposed`, `proposed_no_<c>` for each kept component,
   `rand_dir`, `vs_rest`. Fills: R0-R4, A1, T3. No new selection happens here (the R4 configuration is fixed after c3-r1).
4. **c3-r3 (noise rerun, 1 session, ~1.5 GPU-h).** Llama, T1 only: `none`, `dm_best`, `proposed` again on another
   account/GPU. If |rerun difference| exceeds half the R4-R2 gap, report claims only with the pooled noise in the CI.
   Fills: T5.

Total ~17 GPU-h (inside the 15-25 envelope; tiny-aya, ~3B parameters [unverified], should run faster than estimated).
Estimates from c1-proxy-005: 90 s per 252 items at 96 tokens on Qwen2.5-7B fp16 over two T4s; judge ~0.3 s per item and
criterion. Llama-3.1-8B fp16 (~16 GB) needs `device_map=auto` over both T4s like the Qwen runs.

PROTOCOL change-log entry needed before c3-r1 (no results seen on these data): required models become the reference
for H1-H3 (Qwen stays exploratory); held-out q30-69 for reporting; Qwen3-8B judge; norm-relative alpha grid; pair
subsets fixed in a committed file; 384 tokens for the report.

**Update 2026-12-03 (big round, builder): §8 steps 1-4 are now built as two rounds** (cycles.md C3): c3-r1 = 5 sessions
(s1 Llama, s2 tiny-aya, s3 Qwen2.5-7B, s4 Mistral-7B-Instruct-v0.3 as a second ungated family, s5 three-judge agreement), each
opening with the c3-r0 access/hook/judge gate; norm-relative grid moved one step lower (layer fractions 0.1875-0.5, ratios
0.125-2); c3-r2 = held-out report on all four models + the noise rerun (old c3-r3) as s5. Budget ~30 + ~23 session-h
(owner wants a generous round; decision D2 in the C3 card).

## 9. Risks, fallback story, owner decisions

Risks:
- **Model access.** Llama's manual gate may not be granted on the token's account -> c3-r0 fails; nothing else moves.
- **Submission format / rules unknown** (target/source-language ID visible? vectors bundled?). Mitigation: `vs_rest`
  arm and a self-contained package; if the source language is not given, R2/R4 are reported in `vs_rest` mode.
- **fp16 on T4 vs bf16 on A100/H100**: steering strength tuned in fp16 may behave differently; dtype check + clamping.
- **Proxy judge != official judge**: mitigated by the Qwen3-8B switch and T4.
- **96-token sweeps vs 1024-token official generations**: late drift back to the source language; 384-token report
  and F2 address it; DiffMean may look better in sweeps than in the official run.
- **Competition**: many teams will submit DiffMean variants; a high rank is unlikely, the paper must rest on analysis.
- **tiny-aya behaviour unknown** (prompting beat steering on its relative Aya-Expanse in CLaS-Bench).

Fallback story (if c3-r1 kills every component): "Vectors, neurons or heads?": R0-R3 plus the failed components as
negative ablations on two models and three tracks, F1 trade-off curves, the LAPE > DiffMean reversal on some models
and on Hindi-like targets, proxy-validity table. Still a complete 5-page system paper.

Three decisions for the owner:
1. **Access + registration:** confirm the HF_TOKEN account is approved for Llama-3.1-8B-Instruct and has accepted the
   tiny-aya licence; register the team before 31 Dec; approve sending `docs/ORGANIZER_QUESTIONS.md` now.
2. **Budget and scope:** cap this task at ~17-20 GPU-h (c3-r0..r3), enter T1+T2+T3, skip the refusal bonus, accept
   that there is no training/LoRA component in this paper.
3. **Protocol changes before c3-r1:** held-out q30-69, Qwen3-8B proxy judge, norm-relative alpha grid, required
   models as the confirmatory reference (PROTOCOL change log), and whether C2 components (exploratory) may enter R4
   if they pass on fresh questions.

## 10. Paper skeleton (SemEval system paper: 5 pages + references + limitations)

| Section | One line | Pages |
|---|---|---|
| Abstract | Task, method in one sentence, both models, LSS gain vs DiffMean (or the comparison finding) | 0.15 |
| 1 Introduction | Language steering without instructions; what fails (compliance vs quality); RQ1-RQ3; contributions | 0.6 |
| 2 Background | CLaS task, tracks, metric; DiffMean, LAPE, head-level / adaptive steering, Fox analogy | 0.5 |
| 3 System | DiffMean recap; norm-relative alpha; probe gate; orthogonal projection; decision window / heads (survivors only); one figure of the hook | 1.0 |
| 4 Experimental setup | Data (FLORES fit, CLaS-Bench q0-29 select / q30-69 report), pair subsets, proxy scorer, judge, bootstrap, compute (2 x T4, fp16) | 0.5 |
| 5 Results | Main table (R0-R5), official test numbers, one paragraph per track | 0.9 |
| 6 Analysis | Ablation A1; F1 trade-off curve; F2 drift; T2 per-target table; proxy validity T4 | 1.1 |
| 7 Conclusion | What to steer, when, and where it fails | 0.2 |
| Limitations | Proxy judge, short sweeps, fp16 vs bf16, subsampled pairs, no source-language ID assumption, two models only | (extra) |
