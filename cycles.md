# Cycles: semeval2027-task07-clas
One card per cycle (one hypothesis, one release/round). Append only. The paper's ablation table is built from these.

```
## C<n> · <date> · release <tag>
H: <one sentence> | kill if: <criterion>
Run: <config diff vs C<n-1>>, seeds=<n>, GPU-h=<x> (ledger: <spent>/<envelope>)
Result: dev <metric> mean±CI vs baseline <b> and vs best-so-far <c>
Why: <1-2 lines: error slice or critic finding; write "unexplained" if so>
Decision: continue | pivot | park | promote   -> next H: <one line>
Needs user: none | <exact question>
```

## C1 · planned (not launched) · release <tag>
H: Probe-gated, content-orthogonal DiffMean beats the organizers' constant-alpha residual DiffMean on a local LSS proxy (H1-H3 in PROTOCOL.md). | kill if: on the dev model, no gated/orthogonal variant has a paired CI over questions of delta vs best DiffMean that excludes 0 AND is positive; then park the novel idea and switch to tuned multi-layer DiffMean (candidate 1 in RESEARCH.md). Also kill the whole stage if the proxy cannot reproduce the known ordering DiffMean > LAPE > no-steering.
Run: stage `c1_baseline_proxy` (configs/c1_baseline_proxy.yaml): reproduce DiffMean (pair mode, unit vector, one layer, all positions) and LAPE; sweep 5 layers x 4 alphas; then variants at the best (layer, alpha) x alpha multiplier {1, 1.5, 2} x {orth, gate, gate+orth, gate+orth+source ablation} plus vs_rest. 3 sources x 7 targets x 12 questions, 96 new tokens, greedy; deterministic so seeds=1. Dev model Qwen2.5-7B-Instruct (ungated) with a Qwen2.5-7B 4-bit judge; Llama-3.1-8B and tiny-aya-global only once an HF token is available. GPU-h estimate: 2-2.5 h wall on 2 x T4 (about 4-5 T4-h), unmeasured. (ledger: 0 / envelope not set)
Result: pending (dev LSS_proxy mean + CI vs `none`, vs best DiffMean, vs prompting reference).
Why: pending
Decision: pending -> next H: if H1 holds, fit a multi-layer gated variant and test it on Llama / tiny-aya; if not, tune multi-layer DiffMean.
Needs user: (1) an HF token in a Kaggle secret (or Llama and tiny-aya weights as Kaggle Models inputs) for the real models; (2) approval to send docs/ORGANIZER_QUESTIONS.md; (3) approval to launch the Kaggle round (keep kaggle-run.yml on STAGE=smoke until then).

## C2 · planned (not launched) · release <tag>
H: Restricting the language steering to the attention heads that most favour the default language, to the first K decoding steps, and gating the intervened distribution by its conflict (truncated JSD) with the original one beats whole-layer constant-alpha DiffMean on the proxy (a Fox-style analogy, see below). | kill if: no arm family beats the in-session C1-style baseline on the proxy harmonic mean by more than 1 SD (max of the seed SD and the paired-bootstrap SD); then park the Fox-style idea and report.
Run: stage `c2_night` (configs/c2_night.yaml), dev model Qwen2.5-7B-Instruct fp16 (ungated), proxy judge Qwen2.5-7B 4-bit logit mode, judge_batch 4, 3 sources x 7 targets x 20 questions, 96 new tokens, greedy, seeds 42/123/2024 (seed = head-calibration sample only). Arms: `base` (DiffMean at the C1 best layer, alpha; pinned in the yaml or chosen by a 6-arm mini-sweep), `none`; +heads (attention-logit scale beta in {0.5, 0}, top 5% heads, x3 seeds; plus diagnostic `heads_alone` without the residual delta); +decision-steps (K=4, alpha x {1, 2}); +gate (tau in {0.05, 0.3}, all steps, two KV streams); all three (beta 0.5, K=4, alpha x {1, 2}, tau in {0.05, 0.3}, x3 seeds). Session 1: base, none, steps, heads. Session 2: base, none, gate, all3. No target-language instruction anywhere in the prompt (interventions are internal hooks only; `prompt_reference` is not used). GPU-h estimate (unmeasured): about 2.5-3 h wall per session on 2 x T4 (about 5-6 T4-h), about 12 T4-h for the two; budget_hours 8 each. (ledger: 0 / envelope not set)
Honest framing: Fox is designed for vision-language attention (risky heads that detach from the image and attach to the system prompt); applying it to language steering is an analogy, and the head score here (projection of each head's contribution at the last prompt position on the default-language direction) is our own heuristic with no validation. Fox's "logit saturation" relies on softmax numerical precision and is NOT copied: the head intervention is an exact q-scale (= attention-logit scale) on selected heads. Our gate is a smooth log-space interpolation, not Fox's z_obs + lambda z_do.
Result: pending (per family: LSS mean over seeds, gain vs base, seed SD, bootstrap SD, CI; `ablation.csv`, `summary.json` -> `kill`).
Why: pending
Decision: pending -> next H: if an arm survives, confirm on fresh questions (n_q 20..70) and on Llama/tiny-aya once a token exists; if killed, park and return to C1's best (tuned multi-layer DiffMean).
Needs user: (1) fill `baseline:` in configs/c2_night.yaml with the C1 best (layer, alpha) once c1-proxy-005 is read (otherwise each session spends about 15 min on a mini-sweep); (2) accept that the 4 C2 variants are exploratory outside the 8-variant budget (PROTOCOL change log); (3) approval to launch.

