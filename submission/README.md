# CLaS 2027 submission: team Annie&Leon

Inference-time language steering for `meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global`. We
submit to Tracks 1, 2 and 3 (targets ja, ru, de). The Bonus refusal track runs only if `config.json` enables it
for a model (see the end of this file).

The model is not fine-tuned and its weights are not changed. The input is the bare question, as one user turn in
the model's own chat template. There is no system prompt and no instruction. One forward hook adds a fixed
steering vector to the residual stream at one decoder layer.

## What you need

- One NVIDIA GPU. A100 or H100 is fine; we tested on 2 x T4. The model loads in bf16 on sm80+ GPUs and in fp16
  on older ones.
- Access to both gated models on Hugging Face (the usual `HF_TOKEN`).
- Python 3.10 or newer, then `pip install -r requirements.txt`. Your installed torch build is used as is.
- No other downloads. The steering vectors ship in `vectors/` (about 1 MB). (In our public source repository they are not committed; `vectors/vectors.lock.json` holds their sha256.)

## How to run it

`run.py` accepts the same arguments as `run_baseline.py` in the organisers' repository. It reads the same
question files and writes the same JSON files.

```bash
pip install -r requirements.txt
for MODEL in meta-llama/Llama-3.1-8B-Instruct CohereLabs/tiny-aya-global; do
  python run.py --model "$MODEL" --track t1 t2 t3 --t3-target ja ru de \
                --questions-dir <dir with ar.txt, de.txt, ...> --out generations
done
```

- Each call loads the model once and runs every listed track. One track at a time also works, as in the
  baseline: `--track t3 --t3-target ja`.
- **Questions.** Put them in `<questions-dir>/<code>.txt`, one question per line. These are the 20 language
  codes of the task, in the same layout as the organisers' `data/validation`. Line i of every file is question
  index i. Use `-k N` to keep only the first N questions.
- **Output.** Files are written to `<out>/<ModelName>/<t1 | t2 | t3/<target> | bonus>/steering/<src>_to_<tgt>.json`.
  Each file has `source_language`, `target_language`, `model`, `method`, `track` and
  `results[{question_idx, input, output, original_prompt}]`, so `evaluate.py --gen-dir <that dir>` scores it
  directly. `input` is exactly the user message the model received (the question).
- **Decoding.** Greedy (`do_sample=False`), with `max_new_tokens=1024`, the same as the baseline. Rows of
  different language pairs share a batch (default 32); each row gets its own vector. Use `--batch-size` to
  change the batch size. `--max-tokens` and `--dtype` override the decoding defaults.
- **Existing files.** Files already on disk are skipped, so an interrupted run can be resumed. Pass
  `--overwrite` to regenerate them.
- **Dry run.** `python run.py --track t1 t2 t3 --dry-run` lists every pair and setting without loading a model.

**Language codes.** The code needs the target language of every question. It also uses the source language,
which is the language of the question file. If your harness cannot give the source language, pass
`--no-source`. The vector then becomes the target-language mean minus the mean of the other 19 languages. On
our held-out validation questions this scored the same as the pair vector (Llama-3.1-8B, LSS 0.911 vs 0.912).

**Your own harness.** You can also call the package from Python instead of `run.py`:

```python
from clas_submit import Steerer, generate, load_model
model, tok = load_model("CohereLabs/tiny-aya-global")
st = Steerer.for_model("CohereLabs/tiny-aya-global", track="t2")
outs = generate(model, tok, st, [{"question": q, "src": "en", "tgt": "sw"} for q in questions])
# or, around any model.generate call (one (src, tgt) per batch row):
with st.steer(model, [("en", "sw")] * batch_size):
    model.generate(...)
```

## Method

- At decoder layer `L`, every position (prompt and generated tokens) gets `h <- h + alpha * unit(mu_tgt - mu_src)`.
  This is DiffMean, in the formulation of CLaS-Bench.
- `mu_x` is the mean hidden state at the output of layer `L`, over the first 256 FLORES-200 dev sentences of
  language `x`. The first token of each sentence is excluded.
- `alpha = ratio x median per-token residual norm at L`, measured on the same sentences.
- `L` and `ratio` were tuned per model on CLaS-Bench validation questions 0-29 and then checked on the held-out
  questions 30-69.

| Model | Layer | Ratio | Alpha | Method |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 6 | 0.375 | 2.0112 | see `config.json` (`method`) |
| tiny-aya-global | 7 | 0.5 | 14.492 | see `config.json` (`method`) |

`method` is one of two values, set per model in `config.json` (and optionally per track):

- `diffmean`: the constant vector above.
- `gate`: the same vector, scaled at each position by `g = 0.1 + 0.9 * (1 - p_target(h))`. Here `p_target` is a
  linear language-identification probe on the layer-`L` state over the 20 task languages. The gate steers less
  where the state already reads as the target language.

The shipped config states which method is used. Both methods use the same vectors file.

`build_vectors.py` rebuilds the vectors from FLORES. You do not need to run it.

## Bonus track (refusal)

The bonus track runs only when `models.<m>.bonus.enabled` is `true` in `config.json`. It adds a refusal direction
at one layer, on top of the language vector (the language vector is used only when source != target):
`r = unit(mean last-prompt-token state of "question + refusal request" - mean of "question")`. It was fitted on
CLaS-Bench validation questions; no instruction is given at test time. Run it with `--track bonus`.

## Files

| Path | Content |
|---|---|
| `run.py` | Command-line entry point |
| `clas_submit/steering.py` | Vectors, hook, greedy generation |
| `clas_submit/languages.py` | Language codes and track pairs (copied from the organisers' repository) |
| `config.json` | Layer, ratio, alpha, method switch, decoding settings, bonus settings, per model |
| `vectors/*.safetensors` | 20 language means at the pinned layer (fp32), the probe, and per-layer median norms |
| `build_vectors.py` | Optional rebuild of the vectors |
| `requirements.txt` | Dependencies |

Questions about this submission: contact us through the shared-task organisers.
