# RESEARCH: semeval2027-task07-clas
Last updated: 2026-12-02. Not imported by CLAUDE.md (long): read it when planning a cycle. Items marked [U] are unverified.

## Verified facts (CLaS site re-read 2026-12-02)
- **Registration deadline: 31 Dec 2026** (Dates page), via a form on the site; registering does not commit to a method. Evaluation 10-31 Jan 2027; paper February; workshop summer 2027 with ACL. Submit CODE and dependency requirements through a form on the site (instructions to be published closer to the evaluation); organizers run it on A100/H100 GPUs. 2 test submissions + 1 final per track. Required models: meta-llama/Llama-3.1-8B-Instruct and CohereLabs/tiny-aya-global. Methods must be inference-time internal interventions; a target-language instruction in the input or system prompt is not allowed. LoRA/fine-tuning rules and team size: not stated. Contact: clas.semeval2027@gmail.com.
- Tracks: T1 high-resource (10 languages, 90 pairs), T2 low-resource targets (cs, el, fa, vi, uk, mt, no, sw, th, tr), T3 into ja/ru/de, bonus multilingual refusal. Metric: harmonic mean of language compliance, query relevance (LLM judge), language quality (LLM judge).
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
