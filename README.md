# semeval2027-task07-clas

System for **SemEval-2027 Task 7: CLaS cross-lingual alignment and steering**: steer `meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global` into a target language with inference-time internal interventions only (no target-language instruction in the input or system prompt).

- Task page: https://clas-semeval2027.github.io/clas.semeval2027/task/
- Protocol, cycles and runs: `PROTOCOL.md`, `cycles.md`, `runs.csv`; open questions for the organizers: `docs/ORGANIZER_QUESTIONS.md`
- Run on Kaggle: publish a release (pre-release = dry run only); see `kaggle-run.yml`. It stays on `STAGE=smoke` until a round is approved.

Task data is not in this repo (`data/` is git-ignored). `python -m clas_steer.data --out data` fetches the FLORES-200 mirror (`mteb/flores`, ungated) and the CLaS-Bench validation questions (`DGurgurov/CLaS-Bench`).

## What is here (`src/clas_steer/`)
| module | content |
|---|---|
| `steer.py` | forward hooks on decoder layers: residual DiffMean (organizers' recipe), probe-gated token-adaptive alpha, content-orthogonal projection, source-direction ablation; each switchable in `SteerConfig` |
| `collect.py`, `probe.py` | language means per layer, language-averaged sentence means (content subspace), linear language-ID probe, from parallel FLORES sentences |
| `lape.py` | LAPE baseline re-implemented from the organizers' CLaS-Bench code |
| `lid.py`, `judge.py`, `metrics.py` | local proxy of the official scorer; bootstrap CIs over questions; pairwise-win ranking and ranking agreement |
| `stages.py`, `dtype_check.py` | stage runner (`c1_smoke`, `c1_baseline_proxy`) and the fp16/bf16/fp32 check |
| `decision.py`, `c2_stage.py` | C2 (`c2_night`): Fox-style analogy for language steering: head diagnosis (attention-logit scale on selected heads via a q_proj hook), decision-step window (first K generated tokens), conflict-gated mixing (truncated JSD, two KV streams); arms and kill rule in `cycles.md` C2. Fox targets vision-language attention; this is an analogy, and Fox's softmax-precision "logit saturation" is deliberately not copied |

### The method in one paragraph
Organizers' DiffMean: `v_l = unit(mean_target,l - mean_source,l)` and `h_l <- h_l + alpha * v_l` at every position of one layer `l`, where the means are over residual-stream tokens. We reproduce it (`mode=pair, unit_norm, gate off`) and add two optional pieces. **Gate:** a linear language-ID probe on the hidden state at the hooked layer gives `p_target`; `alpha_t = alpha * (floor + (1 - floor) * (1 - p_target))`, so prompt positions (source language) and drifting output tokens get the full push and tokens already in the target language fade. **Content-orthogonal projection:** the component of `v` along the top-k principal components of the language-averaged activations of the same parallel sentences is removed, so the vector keeps language identity and loses content. Optional source ablation removes the source-language direction from `h`. Flags: `orth_k=0` (off), `gate=False`, `ablate_src=False`, `positions=all|prompt|generated`, `mode=pair|vs_rest` (`vs_rest` needs no source language).

## How the organizers compute the metrics (read from their `evaluate.py`)
- **Language compliance (LFS):** fastText lid218 (`facebook/fasttext-language-identification`), hit if the label equals the target and confidence is at least 0.9; below 0.9, pure CJK text is decided by script (zh/ja/ko), else `unk` (miss).
- **Relevance (OR) and quality (LQ):** LLM judge, default `Qwen/Qwen3-8B` through vLLM, greedy, up to 512 tokens, thinking off; two system prompts (rubrics 0/1/2, "brief explanation, then `Rating: [[score]]`"), the user turn shows question and response; score = rating / 2; unparsable counts 0. The quality judge is told not to judge language identity or relevance.
- **Score:** `LSS = harmonic(mean LFS, mean OR, mean LQ)` over all items (not a mean of per-pair harmonics). Generation: greedy, 1024 new tokens, chat template, user turn only.
- The released baseline repo has **no steering code**. DiffMean and LAPE come from `d-gurgurov/CLaS-Bench`; we reproduce them (DiffMean: unit vector, one layer, all positions; LAPE: 1-5 % neurons, additive boost of target neurons).

Our proxy (`lid.py` is identical; the judge differs): `judge_mode=logit` forces the prefix `Rating: [[` and reads the next-token distribution over 0/1/2 (one forward pass, argmax as score, expectation as a smoother second column). `judge_mode=cot` writes an explanation first like the organizers. The Qwen2.5-7B 4-bit proxy judge is not Qwen3-8B, so absolute numbers are not comparable with the leaderboard; only paired differences between configs are used.

## Commands
```bash
python -m pytest -q                      # unit tests on tiny random models (no downloads, seconds)
# the whole C1 loop is verified only through the Kaggle stage c1_smoke (no local model runs)
```
Kaggle stages (via `run:` in `kaggle-run.yml`; every stage is resume-safe, writes exactly one zip to `$CI_OUTPUT_DIR`, exits non-zero on failure or missing GPU; a failed stage leaves `<stage>_s<k>_FAILED.zip`):
```yaml
run: "STAGE=c1_baseline_proxy bash run_kaggle.sh {session}"        # dev model Qwen2.5-7B-Instruct
run: "CLAS_MODEL=meta-llama/Llama-3.1-8B-Instruct STAGE=c1_baseline_proxy bash run_kaggle.sh {session}"
run: "CLAS_MODEL=CohereLabs/tiny-aya-global STAGE=c1_baseline_proxy bash run_kaggle.sh {session}"
```
`budget_hours` for the real stage: set 3 (estimate 2-2.5 h wall on 2 x T4, unmeasured). Stage outputs in the zip: `vectors.pt` (language means, probes, content basis; never commit), `results_sweep.csv` (layer, alpha, compliance, relevance, quality, harmonic, CI), `results_all.csv` (all configs with flags, rank, delta vs no steering), `ranking.csv` (pairwise win probability over bootstrap), `drift_trace.csv` (mean `p_target` and gate per generated token), `runs_rows.csv` (rows to paste into `runs.csv`), `dtype_check.csv`, `summary.json`, `config_used.yaml`, `stage.log`.

## Running the real models (BLOCKER: both are gated on Hugging Face)
Checked against the Hugging Face API on 2026-12-02: `meta-llama/Llama-3.1-8B-Instruct` has **manual** gating (Meta licence, approval by Meta); `CohereLabs/tiny-aya-global` has **auto** gating (licence cc-by-nc-4.0, accepted on its page by a logged-in account; unauthenticated download returns 401). The Kaggle session has no HF token, so without one of the following the stage stops at the pre-flight check, before using the GPU:
1. a Hugging Face account that has been granted access, a read token stored as a **Kaggle secret named `HF_TOKEN`** (Add-ons > Secrets, attached to the notebook; picked up by `hf_auth.get_token`, never printed), or
2. the weights attached as a **Kaggle Models input** and `CLAS_MODEL=/kaggle/input/<model path>` in the `run:` line.
Also gated: the organizers' FLORES source `openlanguagedata/flores_plus`; we use the ungated mirror `mteb/flores` (same FLORES-200 sentences, dev + devtest = 2009 per language). Everything else runs with ungated models; `Qwen/Qwen2.5-7B-Instruct` is the development stand-in.

## Dtype
All steering maths runs in fp32 inside the hook and is cast back to the layer dtype; fp16 results are clamped to the finite range. `dtype: auto` picks bf16 on A100/H100 (compute capability 8+) and fp16 on T4. The fp32/bf16/fp16 agreement check (`dtype_check.py`) runs on the GPU as part of `c1_smoke` and `c1_baseline_proxy` and writes `dtype_check.csv`; unit tests cover bf16/fp16 closeness to fp32 and fp16 overflow clamping on a tiny random model.

## Results
_(table to be filled from verified runs: metric, seeds, baseline)_ No result yet; the pipeline has not been verified on Kaggle.
