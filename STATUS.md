# STATUS: semeval2027-task07-clas
Last updated: 2026-12-02 (tooling session). Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 7: CLaS (conditional): https://clas-semeval2027.github.io/clas.semeval2027/task/
- Platform: Register through the form on clas-semeval2027.github.io/clas.semeval2027/register/ (registration deadline 31 Dec 2026 CONFIRMED on the Dates page; registering does not commit to a method). Submit CODE through a form on the site (instructions published closer to evaluation); organizers run it on A100/H100 GPUs. Contact clas.semeval2027@gmail.com.
- Data: GitHub d-gurgurov/CLaS-SemEval-2027 (FLORES-200 devtest subsets, CLaS-Bench validation set, baselines); local copy in data/task-repo (gitignored). No training set; 100 unseen questions per language at test.
- Metric: Harmonic mean of language compliance, query relevance (LLM judge) and language quality (LLM judge). Tracks: T1 high-resource (10 languages), T2 low-resource, T3 steering into ja/ru/de, bonus refusal.
- Rules: Required models Llama-3.1-8B-Instruct and CohereLabs/tiny-aya-global. Methods must be inference-time internal interventions; a target-language instruction in the input or system prompt is NOT allowed. 2 test submissions + 1 final per track. LoRA/fine-tuning rules and team size: not stated (ask the organizers).
- Dates: Registration 31 Dec 2026; evaluation 10-31 Jan 2027; paper February; notification March; camera-ready April; workshop summer 2027 with ACL.

## Current state
- Phase: Dựng công cụ cho C1 (tooling built and tested locally; no Kaggle session launched).
- Built (2026-12-02): `src/clas_steer/` (DiffMean + LAPE + probe-gated alpha + content-orthogonal projection + source ablation as hooks), local proxy scorer (organizers' LID and rubrics, local judge, bootstrap, pairwise ranking), stages `c1_smoke` and `c1_baseline_proxy`, 18 unit tests (tiny random models). The end-to-end loop is NOT verified: it must be run via the Kaggle stage `c1_smoke` (orchestrator launches it).
- Found in the organizers' code: baseline repo has no steering code; scoring = fastText lid218 (P>=0.9) + Qwen3-8B judge, LSS = harmonic of the means; DiffMean = unit(mu_tgt - mu_src), one layer, all positions (from d-gurgurov/CLaS-Bench). Details in README and RESEARCH.md.
- Numbers: CLaS-Bench (not ours): residual DiffMean 84.5, LAPE 80.1 on Llama-3.1-8B over 32 languages. Ours: none yet.

## Next step
- C2 prepared 2026-12-03 (NOT launched): stage `c2_night` (Fox-style heads / decision steps / conflict gate; card in cycles.md, code in src/clas_steer/decision.py and c2_stage.py, config configs/c2_night.yaml, kaggle-run.yml set to 2 sessions). Unit-tested on a tiny random model only; the Kaggle smoke gate at the start of each session is the first real check. Before releasing: pin `baseline:` to the C1 best if known, push, release.
- Get an HF token (Kaggle secret HF_TOKEN) or the weights as Kaggle Models inputs; then, with approval, run C1 (`STAGE=c1_baseline_proxy`) first on Qwen2.5-7B, then on Llama and tiny-aya. Send docs/ORGANIZER_QUESTIONS.md (needs approval). Freeze PROTOCOL.md before the first C1 session.

## Open questions and unverified items
- Everything about the submission runner (format, runtime limit, how vectors are bundled): question 6 in docs/ORGANIZER_QUESTIONS.md.
- LoRA / trained intervention module, probes during generation, target-language ID visible to the code: questions 1-3 in docs/ORGANIZER_QUESTIONS.md. The primary method is therefore a pure inference-time hook with fixed vectors and probes.
- Both required models are gated on Hugging Face and the Kaggle session has no token (README, section Running the real models). tiny-aya-global behaviour under steering is unknown.
- Proxy judge (Qwen2.5-7B 4-bit, logit mode) is not the organizers' Qwen3-8B: how well it ranks configs like the official scorer is untested.

## Kaggle runs (2026-12-02; see ../KAGGLE-RUNBOOK.md)
- c1-smoke-001 failed in 37 s (pip could not build fasttext-wheel); c1-smoke-002 done in 0.35 h after fasttext was installed separately (numbers meaningless, tiny model).
- c1-proxy-001 failed: the unquoted Norwegian code `no` in configs/c1_baseline_proxy.yaml parsed as False (validation fetch 404). Fixed by quoting.
- c1-proxy-002 running: DiffMean/LAPE sweep and the gated + orthogonal variants with the local proxy (dev model Qwen2.5-7B-Instruct). Next: read results_sweep.csv, ranking.csv and drift_trace.csv from the zip.
- Still blocked: the real Llama-3.1-8B-Instruct and tiny-aya-global are gated (need an HF token or Kaggle Models input); the organizer questions in docs/ORGANIZER_QUESTIONS.md are not sent.

## C2 night notes (checker, 2026-12-03)
- The manual decode loop now applies the model's `repetition_penalty` (Qwen2.5-Instruct ships 1.05) like `model.generate`; tested against HF on a tiny model. Still, C2 baselines come from a different decode path than C1: compare arms inside the same C2 session, not against C1 numbers, unless the smoke gate shows identical text.
- The baseline mini-sweep now stops at the deadline. Pin `baseline:` in `configs/c2_night.yaml` once c1-proxy-005 is read.

## C1/C2 judge OOM (2026-12-03)
c1-proxy-005 and c2-night-001 (both sessions) died with CUDA OOM when the 4-bit judge loaded after generation. Cause: `model, tok = models.gen()` in the stage's main frame (stats collection) stayed alive, so `Models.free()` could not release the generator and accelerate offloaded judge layers to CPU. Fix: `del model, tok` after use (stages.py, c2_stage.py). Generation of base + 6 sweep arms had completed (about 53 min) in the failed zips; nothing from them is reusable in a fresh session. Needs a new commit + release to rerun.
