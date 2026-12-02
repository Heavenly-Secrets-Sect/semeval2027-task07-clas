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
