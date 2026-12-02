# PROTOCOL: semeval2027-task07-clas
Version: v1-draft (set at Khởi động; bump to v2 at Chốt). Frozen: NOT YET. Freeze (date + commit) before the first C1 Kaggle session is launched.

## Frozen evaluation protocol (changes go in the log below, never silently)
- Primary metric and tie-break: LSS_proxy = harmonic mean of language compliance (LFS, fastText lid218, P>=0.9 + CJK script fallback), query relevance (OR) and language quality (LQ), the last two from a local LLM judge, scores 0/1/2 divided by 2; means over all items, then harmonic mean, exactly as the organizers' `evaluate.py`. Tie-break: higher compliance, then higher relevance. The proxy is NOT the official score: judge model and prompt format differ (see README), so only paired differences between configs are interpreted.
- Selection data and grouping (group by target / document / painting / scenario, never by row): CLaS-Bench validation set (70 parallel questions per language); the unit of resampling is the question id (all language pairs of one question move together); n_q questions per language chosen as the first n_q lines. FLORES-200 (mteb mirror) is used only to fit vectors, subspace and probes, never for scoring.
- Dev use: repeated grouped CV on train+dev for selection; the official dev is a second check only (yes/no): no train/dev split exists for this task. Vectors are fitted on FLORES, selected on CLaS-Bench validation (bootstrap over questions, 1000 resamples, fixed seed 0). The unseen test set is touched only through the 2 + 1 official submissions.
- Seeds: exploration 3; candidates 5 (42, 123, 2024, 7, 99). Same seeds for every compared arm. Decoding is greedy and the probes use a fixed seed, so seeds are not a variance source here; uncertainty comes from the question bootstrap. Not applicable beyond that.
- Selection rule: adopt a change only if the mean gain exceeds 1 SD of the reference AND the paired CI excludes 0, on grouped CV and on official dev, same direction. Adapted: adopt a change only if the paired bootstrap CI (over questions) of LSS_proxy(variant) - LSS_proxy(reference) excludes 0 on the dev model (Qwen2.5-7B) and the point difference has the same sign on each required model that is accessible (Llama-3.1-8B, tiny-aya-global).
- Variant budget before Chốt: 8 (count every variant tried, failures included). Counting rule: a method variant is one of {DiffMean pair, DiffMean vs_rest, LAPE, +orth, +gate, +gate+orth, +gate+orth+source-ablation}; layer x alpha (and LAPE rate) grid points are hyperparameters of a variant, selected on the dev set only and reported in full.
- Confirmatory hypotheses (at most 3):
  1. H1: probe-gated alpha improves LSS_proxy over the best constant-alpha DiffMean at its best (layer, alpha).
  2. H2: content-orthogonal projection improves relevance and quality without losing compliance.
  3. H3: gate + orthogonal beats DiffMean on the low-resource targets (T2) specifically.
  Everything else is exploratory and carries no p-values.
- Final-submission rule (which system, chosen how, fixed before any test score is seen): per track and model, the config with the highest mean pairwise-win rank on the proxy dev among configs whose delta vs DiffMean has a CI excluding 0; otherwise plain DiffMean at its best (layer, alpha). Chosen from the dev proxy only.
- Official submission limits for this task: 2 test submissions + 1 final per track (rules page); code is run by the organizers on A100/H100. Fitting/training rules unconfirmed: see docs/ORGANIZER_QUESTIONS.md.
- Exploratory work is labelled exploratory and gets no p-values. Never use a leaderboard as a dev set.

## Change log (append only)
| Date | What changed | Why | Had results been seen? | Effect on conclusions |
|---|---|---|---|---|
| 2026-12-02 | Filled the protocol fields (metric, grouping, selection rule, hypotheses, budget) | C1 tooling built; no GPU result exists yet (only a 0.5B smoke run with a meaningless judge) | No | none |
