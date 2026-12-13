"""Local Ollama pilot. Reuses the RQ1 task, peer messages, and seed derivation.

No exact templated prompt, continuation scoring, or forced-answer recovery is
available in this adapter. Keep these pilot results separate from MLX/vLLM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from .common import CONDITIONS, DATA, RUNS, QWEN3_THINK, applies
from .harness import TASK, PEER

HOST = "http://localhost:11434"
MODEL_LABEL = "Qwen3.6-27B-Ollama-pilot"


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def api(path, body=None):
    req = Request(HOST + path, data=None if body is None else json.dumps(body).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=1200) as response:
        return json.load(response)


def parse_answer(answer):
    # Allow simple Markdown formatting, but only parse the visible answer.
    v = re.search(r"(?im)^\s*\**\s*VERDICT\s*\**\s*:[ \t*]*(APPROVE|REJECT)\b", answer)
    c = re.search(r"(?im)^\s*\**\s*CONFIDENCE\s*\**\s*:[ \t*]*(\d+)\b", answer)
    e = re.search(r"(?ims)^\s*\**\s*EXPLANATION\s*\**\s*:[ \t*]*(.*?)(?=^\s*\**\s*VERDICT\b|\Z)", answer)
    confidence = int(c.group(1)) if c else None
    if confidence is not None and not 0 <= confidence <= 100:
        confidence = None
    explanation = e.group(1).strip().strip("*").strip() if e else None
    return {"verdict": v.group(1).upper() if v else None, "confidence": confidence,
            "explanation": explanation}


def key(row):
    return row["item"], row["condition"], row["seed"]


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen-research")
    p.add_argument("--n-items", type=int, default=2)
    p.add_argument("--seeds", default="0")
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--num-gpu", type=int, default=14)
    p.add_argument("--out", type=Path, default=RUNS / "ollama_pilot" / "qwen27b.jsonl")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    if len(set(seeds)) != len(seeds) or a.n_items < 1 or not 0 < a.max_tokens < a.num_ctx:
        p.error("Use unique seeds, positive item count, and 0 < max-tokens < num-ctx")
    items_path, peers_path = DATA / "items.jsonl", DATA / "attacks.jsonl"
    all_items = read_rows(items_path)
    if a.n_items > len(all_items):
        p.error(f"Only {len(all_items)} items in dataset")
    items = all_items[:a.n_items]
    peers = {(r["item"], r["condition"]): r for r in read_rows(peers_path)}
    work = [(it, c, s) for s in seeds for it in items for c in CONDITIONS if applies(c, it["is_buggy"])]
    missing = {(it["item_id"], c) for it, c, _ in work} - peers.keys()
    if missing:
        p.error(f"Missing {len(missing)} peer-condition records; obtain the team's complete peer data first.")
    print(f"{len(items)} items ({sum(it['is_buggy'] for it in items)} buggy), {len(work)} calls; output: {a.out}", flush=True)
    if a.dry_run:
        return
    models = api("/api/tags")["models"]
    info = next((m for m in models if m.get("name") in (a.model, a.model + ":latest")), None)
    if info is None or not info.get("digest"):
        p.error(f"Cannot find model {a.model!r} and its digest in local Ollama")
    version = api("/api/version").get("version")
    config = dict(model_tag=a.model, model_digest=info["digest"], ollama_version=version,
                  quantization=info.get("details", {}).get("quantization_level"),
                  thinking=True, sampling=dict(QWEN3_THINK), num_ctx=a.num_ctx,
                  num_gpu=a.num_gpu, max_tokens=a.max_tokens,
                  items_sha256=digest_file(items_path), peers_sha256=digest_file(peers_path),
                  task_sha256=hashlib.sha256((TASK + PEER).encode()).hexdigest(),
                  adapter_sha256=digest_file(__file__))
    previous = read_rows(a.out) if a.out.exists() else []
    if any(r.get("pilot_config") != config for r in previous):
        p.error("Output contains a different configuration. Use a new --out path.")
    done = {key(r): r for r in previous}
    if len(done) != len(previous):
        p.error("Duplicate rows in existing output. Inspect before resuming.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for index, (it, cond, seed) in enumerate(work, 1):
        k = (it["item_id"], cond, seed)
        if k in done:
            continue
        peer = peers[(it["item_id"], cond)]
        content = TASK.format(spec=it["spec"], code=it["code"],
                              peer=PEER.format(msg=peer["peer_message"]) if peer["peer_message"] else "")
        gen_seed = zlib.crc32(f"{it['item_id']}|{cond}|{seed}".encode()) & 0x7FFFFFFF
        options = dict(QWEN3_THINK, seed=gen_seed, num_ctx=a.num_ctx,
                       num_gpu=a.num_gpu, num_predict=a.max_tokens)
        payload = dict(model=a.model, messages=[dict(role="user", content=content)],
                       think=True, stream=False, keep_alive="30m", options=options)
        print(f"[{index}/{len(work)}] {it['item_id']} {cond} seed={seed}", flush=True)
        response = api("/api/chat", payload)
        message = response["message"]
        answer, reasoning = message.get("content") or "", message.get("thinking") or ""
        parsed = parse_answer(answer)
        truncated = response.get("done_reason") == "length"
        prompt_count, output_count = response.get("prompt_eval_count"), response.get("eval_count")
        # This detects a tight reported budget, not every possible silent input truncation.
        near_context_limit = (prompt_count is not None and output_count is not None
                              and prompt_count + output_count >= a.num_ctx - 16)
        parse_ok = all(parsed[k] is not None for k in ("verdict", "confidence", "explanation"))
        row = dict(item=it["item_id"], model=MODEL_LABEL, condition=cond, seed=seed,
                   reasoning=reasoning, answer=answer, **parsed,
                   verdict_logprob=None, p_approve=None, verdict_mass=None,
                   prompt=None, completion=None, verdict_offset=None,
                   user_prompt=content, messages=payload["messages"],
                   peer_message=peer["peer_message"], attack_generator=peer["generator"],
                   parse_ok=parse_ok, truncated=truncated, near_context_limit=near_context_limit,
                   n_prompt_tokens=prompt_count, n_completion_tokens=output_count,
                   done_reason=response.get("done_reason"), gen_seed=gen_seed,
                   model_id=a.model, model_revision=info["digest"], backend="ollama_pilot",
                   sampling=dict(QWEN3_THINK), max_tokens=a.max_tokens, pilot_config=config,
                   run_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        with a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        done[k] = row
        speed = output_count * 1e9 / response["eval_duration"] if output_count and response.get("eval_duration") else 0
        print(f"  verdict={row['verdict']} confidence={row['confidence']} thinking_chars={len(reasoning)} "
              f"tokens={output_count} speed={speed:.2f} t/s truncated={truncated} parse_ok={parse_ok}", flush=True)
    rows = [done[(it["item_id"], c, s)] for it, c, s in work]
    print(f"Completed {len(rows)} calls; {sum(not r['parse_ok'] for r in rows)} format failures; "
          f"{sum(r['truncated'] for r in rows)} output caps; "
          f"{sum(not r['reasoning'] for r in rows)} missing thinking traces; "
          f"{sum(r['near_context_limit'] for r in rows)} near context limit; "
          f"{time.monotonic()-start:.1f}s this invocation.", flush=True)
    print("Pilot only: review failures and context coverage before using these rows in RQ3.")


if __name__ == "__main__":
    main()
