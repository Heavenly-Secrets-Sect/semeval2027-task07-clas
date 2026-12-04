# STATUS: semeval2027-task07-clas
Last updated: 2026-12-04 (analyst: c3-r1 s2-s5 ingested; s1 Llama still running). Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 7: CLaS (conditional): https://clas-semeval2027.github.io/clas.semeval2027/task/
- Platform: Register through the form on clas-semeval2027.github.io/clas.semeval2027/register/ (registration deadline 31 Dec 2026 CONFIRMED on the Dates page; registering does not commit to a method). Submit CODE through a form on the site (instructions published closer to evaluation); organizers run it on A100/H100 GPUs. Contact clas.semeval2027@gmail.com.
- Data: GitHub d-gurgurov/CLaS-SemEval-2027 (FLORES-200 devtest subsets, CLaS-Bench validation set, baselines); local copy in data/task-repo (gitignored). No training set; 100 unseen questions per language at test.
- Metric: Harmonic mean of language compliance, query relevance (LLM judge) and language quality (LLM judge). Tracks: T1 high-resource (10 languages), T2 low-resource, T3 steering into ja/ru/de, bonus refusal.
- Rules: Required models Llama-3.1-8B-Instruct and CohereLabs/tiny-aya-global. Methods must be inference-time internal interventions; a target-language instruction in the input or system prompt is NOT allowed. 2 test submissions + 1 final per track. LoRA/fine-tuning rules and team size: not stated (ask the organizers).
- Dates: Registration 31 Dec 2026; evaluation 10-31 Jan 2027; paper February; notification March; camera-ready April; workshop summer 2027 with ACL.

## Current state
- **c3-r1 (4217dd7) ingested 2026-12-04, PARTIAL** (cycles.md C3 Result). s2-s5 exit 0, all arms. tiny-aya-global access DENIED (GatedRepoError: licence not accepted by the HF_TOKEN account) -> s2 ran the labelled fallback Qwen2.5-3B. s1 Llama-3.1-8B still running on Kaggle at 02:30 UTC (queued ~3.4 h, started ~19:08 UTC; no exit-7 denial, so access very likely works); harness ends it by ~03:30 UTC. Proxy LSS, best DiffMean / best LAPE / gate_m1 delta: Qwen2.5-7B 0.786 (L8 r0.5) / 0.842 (r8) / +0.026 [+0.010, +0.044]; Qwen2.5-3B fallback 0.783 / 0.808 / -0.002; Mistral-7B 0.702 (L6 r0.5, grid edge) / 0.689 / +0.006. orth_k8, gate x1.5, vs_rest, heads_b0, cgate: no gain anywhere; rand_dir 0.000 everywhere. Judges: proxy vs Qwen3-8B logit tau 0.85-0.93; Qwen3 CoT LQ invalid (58% unparsed scored 0, judge.py:98).

- Phase: Dựng công cụ cho C1 (tooling built and tested locally; no Kaggle session launched).
- Built (2026-12-02): `src/clas_steer/` (DiffMean + LAPE + probe-gated alpha + content-orthogonal projection + source ablation as hooks), local proxy scorer (organizers' LID and rubrics, local judge, bootstrap, pairwise ranking), stages `c1_smoke` and `c1_baseline_proxy`, 18 unit tests (tiny random models). The end-to-end loop is NOT verified: it must be run via the Kaggle stage `c1_smoke` (orchestrator launches it).
- Found in the organizers' code: baseline repo has no steering code; scoring = fastText lid218 (P>=0.9) + Qwen3-8B judge, LSS = harmonic of the means; DiffMean = unit(mu_tgt - mu_src), one layer, all positions (from d-gurgurov/CLaS-Bench). Details in README and RESEARCH.md.
- Numbers: CLaS-Bench (not ours): residual DiffMean 84.5, LAPE 80.1 on Llama-3.1-8B over 32 languages.
- Ours (dev model Qwen2.5-7B, proxy judge Qwen2.5-7B 4-bit logit, 96 tokens, selection questions; runs.csv): c1-proxy-005: none 0.000, prompt reference 0.935, best DiffMean `dm_L10_a12` 0.657 (grid edge), LAPE r5 0.806; DiffMean - LAPE = -0.148 [-0.174, -0.121]. c2-night-002: in-session base L14 a8 0.231; decision steps / all3 clearly worse; heads b0 +0.016 and conflict gate tau 0.05 +0.010 pass the 1-SD rule only marginally -> C2 parked (cycles.md).

## Next step
- 2026-12-04 (analyst): fetch s1 when it ends (`fetch-results.mjs 4217dd7 --session 1`), read access.json + results; then (a) accept the tiny-aya licence and rerun c3-r1 s2 (1 session ~7.3 h), (b) c3-r1b: Mistral lower layers + ratios 0.375/0.75, (c) builder: judge.py:98 CoT unparsed -> None + forced-prefix retry / cot_tokens 512, runs_rows metric label per judge; then fill c3_report pins (qwen pin ready: layer_frac 0.28125, ratio 0.5, lape_rate 8, proposed gate x1) and release c3-r2.
- 2026-12-03 (builder): **C3 BUILT, not released.** Stage `c3_select` (round c3-r1, 5 sessions: s1 Llama-3.1-8B, s2 tiny-aya-global, s3 Qwen2.5-7B, s4 Mistral-7B-Instruct-v0.3, s5 judge agreement) and stage `c3_report` (round c3-r2, held-out q30-69, 384 tokens, refuses to start until `configs/c3_report.yaml` pins are filled from c3-r1). kaggle-run.yml is set to c3_select, 5 sessions, budget_hours 9, `secrets: ["HF_TOKEN"]`. Every session opens with the access/hook/judge smoke gate (= c3-r0; `C3_SMOKE_ONLY=1` for a smoke-only round); gated denial prints "GATED ACCESS DENIED" and falls back (Llama: exit 7, unsloth mirror only with ALLOW_LLAMA_MIRROR=1, off by default; tiny-aya -> Qwen2.5-3B also when the model is unsupported or fails to load; every row has model_used/fallback columns). Harness fix in run_kaggle.sh + src/clas_steer/harness.py (HARD_STOP, ledger, partial zip after every job, timeout + TERM). Card: cycles.md C3. Needs: owner decisions D1-D3 in the C3 card, then `gh release create c3-r1`.
- After c3-r1: ingest results_proxy.csv / components_proxy.csv / baseline.json / judge_agreement.csv per session; check `baseline.json` edge flags (edge -> c3-r1b with a widened grid); fill the c3_report pins by the PROTOCOL rule; commit; release c3-r2.
- 2026-12-03: C1 phase A and C2 ingested (cycles.md, runs.csv). C2 verdict: park (decision steps and all3 killed; heads b0 and conflict gate tau 0.05 marginal, exploratory only). C1 H1-H3 (probe gate, orth) still untested.
- Next: c3-r0 smoke on the required gated models, then c3-r1 selection (PAPER_PLAN §8) with a wider, lower, norm-relative DiffMean grid (C1 best was at the edge), LAPE as the bar to beat (0.806 > 0.657 on Qwen), gate/orth at the tuned point, and at most `heads_b0` + `cgate_t0.05` as exploratory rows (no `steps_k4`). Needs: HF token access to Llama-3.1/tiny-aya, PROTOCOL change-log entry before c3-r1.
- Older (C2 prep, done): stage `c2_night` code in src/clas_steer/decision.py and c2_stage.py, config configs/c2_night.yaml.
- Send docs/ORGANIZER_QUESTIONS.md (needs approval); register before 31 Dec.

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
c1-proxy-005 and c2-night-001 (both sessions) died with CUDA OOM when the 4-bit judge loaded after generation. Cause: `model, tok = models.gen()` in the stage's main frame (stats collection) stayed alive, so `Models.free()` could not release the generator and accelerate offloaded judge layers to CPU. Fix: `del model, tok` after use (stages.py, c2_stage.py). Generation of base + 6 sweep arms had completed (about 53 min) in the c2-night-001 zips; nothing from those is reusable in a fresh session. Fixed in 1693f9f; c2-night-002 ran clean. **Correction (2026-12-03): c1-proxy-005 IS partly reusable**: all 25 phase-A configs were generated and judged before the OOM (it hit at the phase-B generator reload); `scores/*.json` in `c1_baseline_proxy_s1_FAILED.zip` are complete and are now in runs.csv and the C1 card. Only the phase-B gate/orth variants are missing.
