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
- Built (2026-12-02): `src/clas_steer/` (DiffMean + LAPE + probe-gated alpha + content-orthogonal projection + source ablation as hooks), local proxy scorer (organizers' LID and rubrics, local judge, bootstrap, pairwise ranking), stages `c1_smoke` and `c1_baseline_proxy`, 18 unit tests passing, local smoke on Qwen2.5-0.5B passes end to end (about 3 min on CPU; numbers meaningless, the 0.5B judge rates everything 1.0).
- Found in the organizers' code: baseline repo has no steering code; scoring = fastText lid218 (P>=0.9) + Qwen3-8B judge, LSS = harmonic of the means; DiffMean = unit(mu_tgt - mu_src), one layer, all positions (from d-gurgurov/CLaS-Bench). Details in README and RESEARCH.md.
- Numbers: CLaS-Bench (not ours): residual DiffMean 84.5, LAPE 80.1 on Llama-3.1-8B over 32 languages. Ours: none yet.

## Next step
- Get an HF token (Kaggle secret HF_TOKEN) or the weights as Kaggle Models inputs; then, with approval, run C1 (`STAGE=c1_baseline_proxy`) first on Qwen2.5-7B, then on Llama and tiny-aya. Send docs/ORGANIZER_QUESTIONS.md (needs approval). Freeze PROTOCOL.md before the first C1 session.

## Open questions and unverified items
- Everything about the submission runner (format, runtime limit, how vectors are bundled): question 6 in docs/ORGANIZER_QUESTIONS.md.
- LoRA / trained intervention module, probes during generation, target-language ID visible to the code: questions 1-3 in docs/ORGANIZER_QUESTIONS.md. The primary method is therefore a pure inference-time hook with fixed vectors and probes.
- Both required models are gated on Hugging Face and the Kaggle session has no token (README, section Running the real models). tiny-aya-global behaviour under steering is unknown.
- Proxy judge (Qwen2.5-7B 4-bit, logit mode) is not the organizers' Qwen3-8B: how well it ranks configs like the official scorer is untested.
