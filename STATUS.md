# STATUS: semeval2027-task07-clas
Last updated: 2026-12-02. Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 7: CLaS (conditional): https://clas-semeval2027.github.io/clas.semeval2027/task/
- Platform: Register through the form on clas-semeval2027.github.io/clas.semeval2027/register/ (registration deadline 31 Dec 2026 CONFIRMED on the Dates page; registering does not commit to a method). Submit CODE through a form on the site (instructions published closer to evaluation); organizers run it on A100/H100 GPUs. Contact clas.semeval2027@gmail.com.
- Data: GitHub d-gurgurov/CLaS-SemEval-2027 (FLORES-200 devtest subsets, CLaS-Bench validation set, baselines); local copy in data/task-repo (gitignored). No training set; 100 unseen questions per language at test.
- Metric: Harmonic mean of language compliance, query relevance (LLM judge) and language quality (LLM judge). Tracks: T1 high-resource (10 languages), T2 low-resource, T3 steering into ja/ru/de, bonus refusal.
- Rules: Required models Llama-3.1-8B-Instruct and CohereLabs/tiny-aya-global. Methods must be inference-time internal interventions; a target-language instruction in the input or system prompt is NOT allowed. 2 test submissions + 1 final per track. LoRA/fine-tuning rules and team size: not stated (ask the organizers).
- Dates: Registration 31 Dec 2026; evaluation 10-31 Jan 2027; paper February; notification March; camera-ready April; workshop summer 2027 with ACL.

## Current state
- Phase: Khởi động (not started)
- Not started. Rules and code-submission format not confirmed from the official page.
- Numbers: CLaS-Bench (not ours): residual DiffMean 84.5, LAPE 80.1 on Llama-3.1-8B over 32 languages.

## Next step
- Confirm format and registration deadline; ask organizers about gray zones (LoRA, prompt rewriting). Drop if unverified by 31 Dec.

## Open questions and unverified items
- Everything about the submission runner.
