# RESEARCH: semeval2027-task07-clas
Last updated: 2026-12-02. Not imported by CLAUDE.md (long): read it when planning a cycle. Items marked [U] are unverified.

## Verified facts (CLaS site re-read 2026-12-02)
- **Registration deadline: 31 Dec 2026** (Dates page), via a form on the site; registering does not commit to a method. Evaluation 10-31 Jan 2027; paper February; workshop summer 2027 with ACL. Submit CODE and dependency requirements through a form on the site (instructions to be published closer to the evaluation); organizers run it on A100/H100 GPUs. 2 test submissions + 1 final per track. Required models: meta-llama/Llama-3.1-8B-Instruct and CohereLabs/tiny-aya-global. Methods must be inference-time internal interventions; a target-language instruction in the input or system prompt is not allowed. LoRA/fine-tuning rules and team size: not stated. Contact: clas.semeval2027@gmail.com.
- Tracks: T1 high-resource (10 languages, 90 pairs), T2 low-resource targets (cs, el, fa, vi, uk, mt, no, sw, th, tr), T3 into ja/ru/de, bonus multilingual refusal. Metric: harmonic mean of language compliance, query relevance (LLM judge), language quality (LLM judge).
## Organizer code facts (read 2026-12-02: data/task-repo and github.com/d-gurgurov/CLaS-Bench, both MIT)
- Baseline repo: prompting only (`"{q} Respond in {Language}."`), vLLM greedy 1024 tokens, chat template with a user turn only. No steering code. Data: FLORES+ (gated, `openlanguagedata/flores_plus`) dev+devtest = 2009 sentences per language as "train"; CLaS-Bench `DGurgurov/CLaS-Bench` 70 parallel questions per language as validation.
- Metric: LFS = fastText lid218 label == target with P>=0.9 (script fallback for zh/ja/ko); OR and LQ = Qwen3-8B judge (vLLM, greedy, 512 tokens, rating 0/1/2 in `Rating: [[n]]`), normalised /2; LSS = harmonic(mean LFS, mean OR, mean LQ). Refusal bonus has its own scorer (rating 0-2 and LID).
- CLaS-Bench DiffMean (`2-diffmean_generate.py`): per-language mean residual (post-layer, summed residual) over raw tokens of CulturaX; steering vector = unit(mu_tgt - mu_src) per layer; added with strength alpha at every position of the chosen layer(s); the shell scripts sweep layers 4..28 step 4 at alpha 1.0. The "layer ~20, alpha ~5" in our brief is not in that code; our sweep covers it.
- CLaS-Bench LAPE: P(silu(gate)>0) per neuron and language, entropy across languages, filter + lowest-entropy top 1-5 %, then neurons above the 95th-percentile activation bar belong to a language; intervention adds (mean act target - mean act others) to those neurons.
## Prior work
CLaS-Bench (arxiv 2601.08331; ACL Findings 2026): residual DiffMean 84.5, LAPE neurons 80.1, prompting ~67 on Llama-3.1-8B (32 languages); amplifying language-specific neurons (arxiv 2507.22581); LangFIR (arxiv 2604.03532, summary only).
## Candidate methods (inference-only, cheap on 2xT4)
1. Tuned multi-layer DiffMean with an adaptive alpha chosen by a quality-aware local proxy: 1-2 GPU-h for vectors plus sweeps.
2. Quality-preserving steering: strong in the first generated tokens or only where a language-ID probe shows drift; project out only the language direction.
3. LAPE neuron intervention hybridised with DiffMean (interpretability ablation).
4. Language-family-shared vectors for low-resource targets (T2).
## First cycle and kill criterion
Reproduce the CLaS-Bench baseline repo (github.com/d-gurgurov/CLaS-SemEval-2027), build a local proxy evaluator (language ID + a judge + fluency proxy), sweep layer and alpha. Drop the task if the submission format and rules are still unverified by 31 Dec. Ask the organizers about LoRA and prompt rewriting before using a trained module.
## Risks
Code is run on hardware we do not control and cannot be iterated against a leaderboard; many teams will submit DiffMean variants; tiny-aya behaviour is unknown (prompting beat steering on its relative Aya-Expanse).
