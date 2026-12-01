# STATUS: semeval2027-task07-clas
Last updated: 2026-12-02. Update this file at the end of every working session.

## Task
- SemEval-2027 Task 7: CLaS (conditional): https://clas-semeval2027.github.io/clas.semeval2027/task/
- Platform: Register at /clas.semeval2027/register/ (deadline 31 Dec 2026 unconfirmed; check /dates/). Submit CODE through a website form; organizers run it on their A100/H100 GPUs.
- Data: GitHub d-gurgurov/CLaS-SemEval-2027 (FLORES-200 devtest subsets, CLaS-Bench validation set, baselines); local copy in data/task-repo (gitignored). No training set; 100 unseen questions per language at test.
- Metric: Harmonic mean of language compliance, query relevance (LLM judge) and language quality (LLM judge). Tracks: T1 high-resource (10 languages), T2 low-resource, T3 steering into ja/ru/de, bonus refusal.
- Rules: Required models Llama-3.1-8B-Instruct and CohereLabs/tiny-aya-global. A target-language instruction in the prompt/system prompt is NOT allowed as steering. 2 test submissions + 1 final per track.
- Dates: Submissions/evaluation 10-31 Jan 2027.

## Current state
- Phase: Khởi động (not started)
- Not started. Rules and code-submission format not confirmed from the official page.
- Numbers: CLaS-Bench (not ours): residual DiffMean 84.5, LAPE 80.1 on Llama-3.1-8B over 32 languages.

## Next step
- Confirm format and registration deadline; ask organizers about gray zones (LoRA, prompt rewriting). Drop if unverified by 31 Dec.

## Open questions and unverified items
- Everything about the submission runner.
