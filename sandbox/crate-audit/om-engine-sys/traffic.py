# Provenance: written in this repository, 2026-12-24, for check S2 of the om-engine-sys crate audit
# (evidence/crate-audit/om-engine-sys/PREREG.txt). Idea: arXiv 2605.11202. No code from there.
"""Random timed traffic at om-server's reference engine, then every answer again, alone, on a fresh server.

    python3 -I -B traffic.py --server BIN --out DIR --requests N [--seed S] [--per-server N]

Each round starts a server under one random setting (model shape, prefix reuse, pipeline depth, policy, drafts), sends
requests at random times (steady, in bursts, or all at once), lets some clients hang up part way, stops the server and
reads its exit. The answers are then compared with those of a server that gets one request at a time, with prefix
reuse off, depth 1 and no drafts. The reference engine loads no weights: this tests the serving, not a model.
"""
import argparse
import asyncio
import collections
import json
import os
import pathlib
import random
import shutil
import signal
import socket
import time

VOCAB = None  # set by main from the cut tokenizer
DENSE = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 3,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 64, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True,
         "torch_dtype": "float32", "max_position_embeddings": 4096}


def hybrid(real):
    """The shape of the owner's baseline checkpoint (its own config.json), shrunk to what the reference engine takes."""
    c = json.loads(pathlib.Path(real).read_text())
    c.pop("vision_config", None)
    t = c["text_config"]
    t.update(vocab_size=VOCAB, hidden_size=32, head_dim=32, num_attention_heads=2, num_key_value_heads=1,
             intermediate_size=64, num_hidden_layers=4, layer_types=t["layer_types"][:4], linear_num_key_heads=2,
             linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8, eos_token_id=VOCAB - 1)
    t["rope_parameters"]["mrope_section"] = [2, 1, 1]
    return c


def cut_tokenizer(real, to):
    """The real tokenizer files cut to 256 byte pieces and the added tokens, as crates/om-server/tests/common does.
    Requests here carry token ids; the server only needs a tokenizer to exist. Returns the number of ids."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in keep]
    t = json.loads((real / "tokenizer.json").read_text())
    t["model"]["vocab"] = {chr(b) if b in keep else chr(256 + other.index(b)): b for b in range(256)}
    t["model"]["merges"] = []
    for i, a in enumerate(t["added_tokens"]):
        a["id"] = 256 + i
    (to / "tokenizer.json").write_text(json.dumps(t))
    for f in ("tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(real / f, to / f)
    return 256 + len(t["added_tokens"])


def weight_file():
    head = b'{"model.embed_tokens.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}'
    return len(head).to_bytes(8, "little") + head + bytes((i * 7 + 1) % 256 for i in range(16))


async def one(port, req, cut):
    """Sends one request. Returns {status, tokens, reason, whole}; `cut` tokens in, the client hangs up."""
    got = {"status": None, "tokens": [], "reason": None, "whole": False}
    try:
        r, w = await asyncio.open_connection("127.0.0.1", port, limit=1 << 22)
    except OSError as e:
        got["status"] = "connect: %s" % type(e).__name__
        return got
    try:
        body = json.dumps(req).encode()
        w.write(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nConnection: close\r\n"
                b"Content-Length: %d\r\n\r\n" % len(body) + body)
        await w.drain()
        if cut == 0:
            got["status"] = "hung up"
            return got
        head = (await r.readuntil(b"\r\n\r\n")).decode()
        got["status"] = int(head.split()[1])
        chunked = "transfer-encoding: chunked" in head.lower()
        text = b""
        while True:
            if chunked:
                n = int((await r.readline()).strip() or b"0", 16)
                part = await r.readexactly(n)
                await r.readline()
                if n == 0:
                    break
            else:
                part = await r.read(1 << 16)
                if not part:
                    break
            text += part
            if req["stream"] and got["status"] == 200:
                while b"\n\n" in text:
                    event, text = text.split(b"\n\n", 1)
                    fields = dict(x.split(": ", 1) for x in event.decode().splitlines() if ": " in x)
                    d = json.loads(fields["data"])
                    if fields.get("event") == "engine":
                        continue
                    if fields.get("event") == "token":
                        got["tokens"] += d["t"]
                    elif "reason" in d:
                        got["reason"], got["whole"] = d["reason"], True
                        if d["tokens"] != len(got["tokens"]):
                            got["status"] = "count: %d said, %d sent" % (d["tokens"], len(got["tokens"]))
                    else:
                        got["status"] = "event: " + event.decode()[:200]
                    if cut is not None and len(got["tokens"]) >= cut:
                        return got
        if got["status"] == 200 and not req["stream"]:
            d = json.loads(text)
            got.update(tokens=d["tokens"], reason=d.get("finish_reason", d.get("reason")), whole=True)
        elif got["status"] != 200:
            got["error"] = text.decode("utf-8", "replace")[:300]
    except (OSError, asyncio.IncompleteReadError, ValueError) as e:
        got["status"] = "broken: %s after %s" % (type(e).__name__, got["status"])
    finally:
        w.close()
    return got


class Server:
    def __init__(self, a, where, model, flags):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        shutil.rmtree(where, ignore_errors=True)
        where.mkdir(parents=True)
        self.cmd = [a.server, "--listen", "127.0.0.1:%d" % self.port, "--engine", "reference", "--model", str(model),
                    "--run-dir", str(where / "run"), *flags]
        self.log = open(where / "log", "wb")
        self.where = where

    async def __aenter__(self):
        self.p = await asyncio.create_subprocess_exec(*self.cmd, stdout=self.log, stderr=self.log)
        for _ in range(400):
            if self.p.returncode is not None:
                raise SystemExit("server did not start: %s\n%s" % (self.cmd, (self.where / "log").read_text()[-2000:]))
            try:
                _, w = await asyncio.open_connection("127.0.0.1", self.port)
                w.close()
                return self
            except OSError:
                await asyncio.sleep(0.025)
        raise SystemExit("server never listened")

    async def __aexit__(self, *_):
        if self.p.returncode is None:
            self.p.send_signal(signal.SIGINT)
        try:
            await asyncio.wait_for(self.p.wait(), 60)
        except asyncio.TimeoutError:
            self.p.kill()
            await self.p.wait()
            self.hung = True
        self.log.close()


def setting(rng, prefix=None):
    model = rng.choice(["dense", "hybrid"])
    flags = ["--prefix", rng.choice(["off", "pages", "dag"]), "--pipeline-depth", rng.choice("12"),
             "--sched-policy", rng.choice(["fcfs-lazy-lru", "fcfs-reuse", "fcfs-lane"]),
             "--ref-pages", str(rng.choice([24, 48, 200])), "--ref-max-running", str(rng.choice([2, 4, 8])),
             "--ref-max-waiting", str(rng.choice([4, 32, 256]))]
    flags[1] = prefix or flags[1]
    if model == "hybrid":  # the scheduler refuses a recurrent model without a stride, reuse on or off
        flags += ["--checkpoint-stride", rng.choice("12")]
    if rng.random() < 0.3:
        flags += ["--draft", "lookup"]
    return model, flags


def request(rng, stems):
    stem = rng.choice(stems)
    prompt = stem[:rng.randrange(1, len(stem))] if rng.random() < 0.7 else []
    prompt = prompt + [rng.randrange(VOCAB) for _ in range(rng.randrange(1, 20))]
    req = {"prompt_tokens": prompt, "max_new_tokens": rng.randrange(1, 61), "stream": rng.random() < 0.6}
    if rng.random() < 0.3:
        req["stop_tokens"] = sorted(rng.sample(range(VOCAB), 12))
    if rng.random() < 0.3:
        req["lane"] = {"class": rng.randrange(3), "agent": rng.randrange(1, 5)}
    cut = rng.randrange(0, 20) if req["stream"] and rng.random() < 0.15 else None
    return req, cut


async def main(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = {}
    for name in ("dense", "hybrid"):
        models[name] = out / name
        models[name].mkdir(exist_ok=True)
        global VOCAB
        VOCAB = cut_tokenizer(pathlib.Path(a.tokenizer), models[name])
        config = dict(DENSE, vocab_size=VOCAB) if name == "dense" else hybrid(a.hybrid_config)
        (models[name] / "config.json").write_text(json.dumps(config))
        (models[name] / "model.safetensors").write_bytes(weight_file())
    count = collections.Counter()
    raw = open(out / "disagreements.jsonl", "w")
    rounds, t0 = 0, time.time()
    while count["sent"] < a.requests:
        rng = random.Random("%d/%d" % (a.seed, rounds))
        model, flags = setting(rng, a.prefix)
        stems = [[rng.randrange(VOCAB) for _ in range(rng.choice([20, 70, 180]))] for _ in range(6)]
        asks = [request(rng, stems) for _ in range(a.per_server)]
        style = rng.choice(["steady", "bursts", "at once"])
        async with Server(a, out / "busy", models[model], flags) as srv:
            async def later(delay, req, cut):
                await asyncio.sleep(delay)
                return await asyncio.wait_for(one(srv.port, req, cut), 120)
            at, jobs = 0.0, []
            for i, (req, cut) in enumerate(asks):
                if style == "steady":
                    at += rng.expovariate(1 / 0.004)
                elif style == "bursts" and i % 20 == 0:
                    at += 0.08
                elif style == "at once" and i % 100 == 0:
                    at += 0.5
                jobs.append(later(at, req, cut))
            got = await asyncio.gather(*jobs, return_exceptions=True)
            alive = srv.p.returncode is None
        code = srv.p.returncode
        what = {"round": rounds, "model": model, "flags": flags, "style": style}
        if not alive or code != 0 or getattr(srv, "hung", False):
            count["server ended badly"] += 1
            raw.write(json.dumps(dict(what, kind="server", exit=code, alive=alive, log=(out / "busy/log").read_text()[-3000:])) + "\n")
        async with Server(a, out / "alone", models[model], ["--prefix", "off", "--pipeline-depth", "1"]
                          + (["--checkpoint-stride", "1"] if model == "hybrid" else [])) as solo:
            seen = {}
            for (req, cut), g in zip(asks, got):
                count["sent"] += 1
                if isinstance(g, BaseException):
                    count["no answer in 120 s"] += 1
                    raw.write(json.dumps(dict(what, kind="hang", req=req)) + "\n")
                    continue
                count["status %s" % g["status"]] += 1
                if g["status"] != 200:
                    if not (g["status"] in (429, "hung up")):
                        raw.write(json.dumps(dict(what, kind="refused", req=req, got=g)) + "\n")
                    continue
                key = json.dumps([req["prompt_tokens"], req["max_new_tokens"], req.get("stop_tokens")])
                if key not in seen:
                    seen[key] = await one(solo.port, {k: v for k, v in dict(req, stream=False).items() if k != "lane"}, None)
                want = seen[key]
                if want["status"] != 200:
                    raise SystemExit("the lone server refused: %s" % want)
                count["compared"] += 1
                count["tokens compared"] += len(g["tokens"])
                same = (g["tokens"] == want["tokens"] and g["reason"] == want["reason"]) if g["whole"] else (
                    cut is not None and g["tokens"] == want["tokens"][:len(g["tokens"])])
                if not same:
                    count["DIFFERENT"] += 1
                    raw.write(json.dumps(dict(what, kind="different", req=req, cut=cut, got=g, alone=want)) + "\n")
        raw.flush()
        rounds += 1
        if rounds % 10 == 0:
            print("%d rounds, %.0f s: %s" % (rounds, time.time() - t0, dict(count)), flush=True)
    print("TRAFFIC %d rounds, %.0f s: %s" % (rounds, time.time() - t0, json.dumps(count)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hybrid-config", required=True, help="config.json of Qwen3.5-0.8B")
    p.add_argument("--tokenizer", required=True, help="folder with Qwen3.5's tokenizer files")
    p.add_argument("--requests", type=int, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--prefix", help="this reuse index in every round")
    p.add_argument("--per-server", type=int, default=200)
    a = p.parse_args()
    a.server = os.path.abspath(a.server)
    asyncio.run(main(a))
