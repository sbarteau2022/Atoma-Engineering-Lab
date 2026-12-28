#!/usr/bin/env python3
"""Replies of Qwen3.5-0.8B with the runner-up tokens of every row.

Usage: record.py fetch DATA_DIR MODEL_DIR
       record.py prompts DATA_DIR MODEL_DIR OUT.json
       record.py replies MODEL_DIR PROMPTS.json KIND SPLIT OUT.npz
`fetch` gets the model and four public files at the revisions below. `prompts` checks each file's sha256 and takes, in
file order, 16 prompts of each kind for FIT and the next 32 for TEST. `replies` writes the greedy reply of up to 512
tokens to each, with the 64 likeliest tokens of every row and their log-probability in thousandths of a nat.
The checkpoint runs in its own bfloat16 on the CPU; the output head runs in float32 so that runner-ups do not tie.
A recording, not a measurement: nothing here is timed or judged.
Needs torch (CPU), transformers, numpy, pyarrow; versions in the evidence folder.

Provenance: written in this repository for trial LEFTOVERS-1 (ONE_MIND.md section 3.7.20), 2026-12-28.
"""

import hashlib
import json
import sys

import numpy as np

FIT, TEST, REPLY, TOPK, CONTEXT = 16, 32, 512, 64, 3000
MODEL = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
FILES = {
    "code": ("humaneval.parquet", "openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
             "openai_humaneval/test-00000-of-00001.parquet",
             "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"),
    "math": ("gsm8k.parquet", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
             "main/test-00000-of-00001.parquet",
             "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
    "chat": ("mt_bench.jsonl", "HuggingFaceH4/mt_bench_prompts", "e3a795c5e9a82ee40611c416b8a7786c73198991",
             "raw/question.jsonl",
             "420ae1d63cbf0f499d8afc3b28d86714e77f13e44c133eedf942ed16c544dd34"),
    "agent": ("swe_smith.parquet", "SWE-bench/SWE-smith-trajectories", "08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
              "data/tool-00003-of-00008.parquet",
              "677831f640fb14e5b7bc02fd2aa729c05cd2068750777eaf877084de03157594"),
}


def fetch(data, model):
    import shutil

    from huggingface_hub import hf_hub_download, snapshot_download
    snapshot_download(MODEL[0], revision=MODEL[1], local_dir=model)
    for name, repo, revision, source, _ in FILES.values():
        shutil.copy(hf_hub_download(repo, source, repo_type="dataset", revision=revision), "%s/%s" % (data, name))


def rows(kind, path):
    import pyarrow.parquet as pq
    if path.endswith(".jsonl"):
        with open(path) as f:
            for line in f:
                yield json.loads(line)
        return
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
        yield from batch.to_pylist()


def agent_cuts(tok, row):
    """The longest start of the session that ends before a model turn and fits CONTEXT tokens."""
    messages, best = [], None
    for m in json.loads(row["messages"]):
        if m["role"] == "assistant" and len(messages) > 2:
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if len(tok(text, add_special_tokens=False)["input_ids"]) > CONTEXT:
                break
            best = text
        content = m["content"]
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content)
        keep = {"role": m["role"], "content": content or ""}
        if m.get("tool_calls"):
            keep["tool_calls"] = [{"type": "function", "function": {
                "name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}}
                for c in m["tool_calls"]]
        messages.append(keep)
    return best


def prompts(data, model, out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    result = {"files": {}}
    for kind, (name, repo, revision, source, pinned) in FILES.items():
        path = "%s/%s" % (data, name)
        with open(path, "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != pinned:
            sys.exit("record: %s has sha256 %s, not %s" % (path, sha, pinned))
        result["files"][kind] = {"repo": repo, "revision": revision, "file": source, "sha256": sha}
        taken, seen = [], set()
        for row in rows(kind, path):
            if kind == "agent":
                task = row["instance_id"].rsplit(".", 1)[0]
                if task in seen:
                    continue
                text = agent_cuts(tok, row)
                if text is None:
                    continue
                seen.add(task)
            else:
                ask = {"code": lambda r: "Complete this Python function.\n\n```python\n%s```" % r["prompt"],
                       "math": lambda r: r["question"], "chat": lambda r: r["prompt"][0]}[kind](row)
                text = tok.apply_chat_template([{"role": "user", "content": ask}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
            taken.append(tok(text, add_special_tokens=False)["input_ids"])
            if len(taken) == FIT + TEST:
                break
        if len(taken) != FIT + TEST:
            sys.exit("record: only %d prompts of kind %s" % (len(taken), kind))
        result[kind] = {"fit": taken[:FIT], "test": taken[FIT:]}
    with open(out, "w") as f:
        json.dump(result, f)
    for kind in FILES:
        for split in ("fit", "test"):
            n = [len(p) for p in result[kind][split]]
            print(kind, split, len(n), "prompts,", sum(n), "tokens, longest", max(n), result["files"][kind]["sha256"])


def load(model):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).eval()
    m.lm_head = torch.nn.Linear(m.lm_head.in_features, m.lm_head.out_features, bias=False)
    m.lm_head.weight.data = m.get_input_embeddings().weight.data.to(torch.float32)
    m.lm_head.register_forward_pre_hook(lambda _, args: (args[0].to(torch.float32),))
    return m


def replies(model, source, kind, split, out):
    import torch
    from transformers import LogitsProcessor
    m = load(model)
    stop = json.load(open("%s/tokenizer_config.json" % model))
    with open(source) as f:
        asked = json.load(f)[kind][split]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    end = tok.convert_tokens_to_ids(stop["eos_token"])
    pad = tok.convert_tokens_to_ids(stop["pad_token"])

    class Keep(LogitsProcessor):
        def __init__(self):
            self.ids, self.lps = [], []

        def __call__(self, _, scores):
            lp, ids = torch.log_softmax(scores.float(), -1).topk(TOPK, -1)
            self.ids.append(ids.to(torch.int32))
            self.lps.append(lp)
            return scores

    order = sorted(range(len(asked)), key=lambda i: len(asked[i]))
    got = {}
    width = 8 if kind == "agent" else 16
    for at in range(0, len(order), width):
        part = order[at:at + width]
        longest = max(len(asked[i]) for i in part)
        ids = torch.tensor([[pad] * (longest - len(asked[i])) + asked[i] for i in part])
        mask = torch.tensor([[0] * (longest - len(asked[i])) + [1] * len(asked[i]) for i in part])
        keep = Keep()
        with torch.inference_mode():
            m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=REPLY, do_sample=False,
                       eos_token_id=end, pad_token_id=pad, logits_processor=[keep])
        top = torch.stack(keep.ids, 1).numpy()
        lps = torch.stack(keep.lps, 1).numpy()
        for row, i in enumerate(part):
            said = top[row, :, 0]
            stops = np.flatnonzero(said == end)
            n = int(stops[0]) + 1 if len(stops) else len(said)
            got[i] = (top[row, :n], np.clip(np.rint(-1000 * lps[row, :n]), 0, 65535).astype(np.uint16))
        print(kind, split, at + len(part), "of", len(order), flush=True)
    np.savez_compressed(out, prompt=np.concatenate([np.array(p, np.int32) for p in asked]),
                        prompt_len=np.array([len(p) for p in asked]),
                        reply_len=np.array([len(got[i][0]) for i in range(len(asked))]),
                        top=np.concatenate([got[i][0] for i in range(len(asked))]),
                        lp=np.concatenate([got[i][1] for i in range(len(asked))]))


def main():
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "prompts":
        prompts(*a[1:])
    elif len(a) == 6 and a[0] == "replies":
        replies(*a[1:])
    elif len(a) == 3 and a[0] == "fetch":
        fetch(*a[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
