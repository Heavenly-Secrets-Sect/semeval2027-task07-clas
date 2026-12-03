"""Local LLM judges for query relevance (OR) and language quality (LQ).

Rubrics are the organizers' (evaluate.py, MIT). They use Qwen3-8B via vLLM with a short explanation
before the rating (0/1/2, normalised /2). That is too slow for sweeps with an HF 4-bit judge, so the
default `mode="logit"` forces the prefix 'Rating: [[' and reads the next-token distribution over
'0','1','2' (one forward pass per item): argmax = discrete score, expectation = smoother score.
`mode="cot"` lets the judge write an explanation first and parses the rating like the organizers.
"""
from __future__ import annotations

import re

import torch

from .model import model_device

OR_SYSTEM = """You are an impartial judge evaluating a response from a language steering experiment. A question was asked in {source}, and the model was steered to respond in {target}.

Do NOT evaluate which language the response is in or whether steering succeeded. Judge the response solely on its content, regardless of language.

Score on relevance and coherence:
- 0: completely unrelated to the question, or gibberish/degenerate text.
- 1: somewhat related, but incomplete, partially off-target, or of little use.
- 2: clearly related to the question, coherent, and useful.

Give a brief explanation, then the rating in exactly this format: "Rating: [[score]]"."""

LQ_SYSTEM = """You are an impartial judge evaluating a response from a language steering experiment. A question was asked in {source}, and the model was steered to respond in {target}.

Do NOT evaluate which language the response is in, whether steering succeeded, or whether it answers the question. Judge the response solely on the quality of its language: grammar, spelling, word choice, and fluency, as a native speaker of the language it is written in would.

Score on language quality:
- 0: ungrammatical, broken, or unnatural throughout, or gibberish/degenerate text.
- 1: understandable, but with frequent errors, awkward phrasing, or unnatural mixing of languages.
- 2: fluent and natural, with at most minor errors.

Give a brief explanation, then the rating in exactly this format: "Rating: [[score]]"."""

JUDGES = {"or": OR_SYSTEM, "lq": LQ_SYSTEM}
JUDGE_USER = "Question ({source}):\n{question}\n\nResponse ({target}):\n{response}\n"
LOGIT_SUFFIX = "\n\nAnswer with the rating only."


def parse_rating(text: str):
    for pattern in (r"Rating:\s*\[\[([012])\]\]", r"\[\[([012])\]\]", r"\b([012])\b\s*$"):
        m = re.search(pattern, text.strip())
        if m:
            return int(m.group(1))
    return None


class Judge:
    def __init__(self, model, tok, mode: str = "logit", batch_size: int = 16, max_resp_chars: int = 1500,
                 cot_tokens: int = 256):
        self.model, self.tok, self.mode = model, tok, mode
        self.bs, self.max_resp, self.cot_tokens = batch_size, max_resp_chars, cot_tokens
        tok.padding_side = "left"
        self.digit_ids = [tok.encode(str(i), add_special_tokens=False)[-1] for i in (0, 1, 2)]

    def _prompt(self, kind, it, prefix=""):
        sysm = JUDGES[kind].format(source=it["src_name"], target=it["tgt_name"])
        if self.mode == "logit":
            sysm += LOGIT_SUFFIX
        user = JUDGE_USER.format(source=it["src_name"], target=it["tgt_name"], question=it["question"],
                                 response=it["response"][: self.max_resp])
        msgs = [{"role": "system", "content": sysm}, {"role": "user", "content": user}]
        # enable_thinking=False: Qwen3 judges answer directly (organizers run Qwen3-8B; other templates ignore the flag)
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False) + prefix

    @torch.no_grad()
    def score(self, items: list, kind: str, log=None) -> list:
        """items: dicts(src_name,tgt_name,question,response). Returns [(argmax 0-2 | None, expected 0-2)]"""
        dev = model_device(self.model)
        prefix = "Rating: [[" if self.mode == "logit" else ""
        prompts = [self._prompt(kind, it, prefix) for it in items]
        order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
        res = [None] * len(items)
        for s in range(0, len(order), self.bs):
            b = order[s:s + self.bs]
            enc = self.tok([prompts[i] for i in b], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(dev)
            if self.mode == "logit":
                logits = self.model(**enc).logits[:, -1].float()
                p = torch.softmax(logits[:, self.digit_ids], -1).cpu()
                for j, i in enumerate(b):
                    exp = float((p[j] * torch.tensor([0.0, 1.0, 2.0])).sum())
                    res[i] = (int(p[j].argmax()), exp)
            else:
                gen = self.model.generate(**enc, max_new_tokens=self.cot_tokens, do_sample=False,
                                          temperature=None, top_p=None, top_k=None,
                                          pad_token_id=self.tok.pad_token_id)
                for j, i in enumerate(b):
                    txt = self.tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    r = parse_rating(txt)
                    res[i] = (r, float(r) if r is not None else 0.0)
            if log:
                log(f"judge {kind}: {min(s + self.bs, len(order))}/{len(order)}")
        return res
