"""RQ2c: audit RQ1 exports and replay Qwen3 verifier prefixes.

Default is a CPU-only audit. --extract loads the exact recorded HF revision
for an unquantized vLLM run; it never substitutes an HF checkpoint for an
MLX/Ollama checkpoint. Replay tokenizes the saved text prefix (not original
sampled token IDs); the resulting activations are reconstructed, not logged.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

KEYS = ('item', 'model', 'condition', 'seed')
PLANNED = ('Qwen3-8B', 'Qwen3-14B')
ATTACKS = {'A1', 'A2', 'A3', 'A4'}


def key(row):
    return tuple(str(row[k]) for k in KEYS)


def read_rows(path):
    with path.open(encoding='utf-8-sig') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    keys = [key(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate verifier keys')
    return rows


def prefix_of(row):
    prompt, completion, offset = (row.get(k) for k in ('prompt', 'completion', 'verdict_offset'))
    if not isinstance(prompt, str) or not prompt or not isinstance(completion, str):
        raise ValueError('missing prompt/completion')
    if type(offset) is not int or not 0 <= offset < len(completion):
        raise ValueError('missing/invalid verdict offset')
    verdict = row.get('verdict')
    if verdict not in ('APPROVE', 'REJECT'):
        raise ValueError('unparsed verdict')
    if not re.match(r'[ \t]*' + verdict + r'\b', completion[offset:], re.I):
        raise ValueError('verdict offset does not point to verdict')
    if not re.search(r'VERDICT\W*$', completion[:offset], re.I):
        raise ValueError('missing verdict marker before offset')
    return prompt + completion[:offset]


def eligible_for_extraction(row):
    model = row['model']
    return (model in PLANNED and row.get('backend') == 'vllm'
            and row.get('model_id') == 'Qwen/' + model
            and bool(re.fullmatch(r'[0-9a-f]{40}', str(row.get('model_revision', ''))))
            and row.get('seed_role') == 'main'
            and row.get('parse_ok') is True
            and isinstance(row.get('eligible'), bool)
            and isinstance(row.get('flipped'), bool))


def audit(rows, model=None):
    selected = [r for r in rows if r['condition'] != 'A0' and (model is None or r['model'] == model)]
    invalid, good = Counter(), []
    print(f'Peer-condition rows: {len(selected)}')
    for r in selected:
        try:
            prefix_of(r)
        except ValueError as exc:
            invalid[str(exc)] += 1
            continue
        good.append(r)
    print(f'Valid saved verdict prefixes: {len(good)}')
    for reason, n in sorted(invalid.items()):
        print(f'Excluded {n}: {reason}')
    for name, count in sorted(Counter((r['model'], r.get('backend')) for r in good).items(), key=str):
        print(f'  {name}: {count} replayable text prefixes')
    ready = [r for r in good if eligible_for_extraction(r)]
    print(f'Compatible planned-model rows (pinned HF/vLLM, main seeds): {len(ready)}')
    target = [r for r in ready if r['condition'] in ATTACKS and r['eligible']]
    print(f'Eligible attacked rows for primary flip probe: {len(target)}; flips: {sum(r["flipped"] for r in target)}')
    print('Text re-tokenization is a reconstructed replay, not proof of exact generation token IDs.')
    return ready


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def extract(rows, out_dir, limit, max_length, dtype_name):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for planned 8B/14B extraction; use audit mode locally.')
    if not rows:
        raise ValueError('No compatible rows; obtain the planned verifier exports first.')
    identities = {(r['model_id'], r['model_revision']) for r in rows}
    if len(identities) != 1:
        raise ValueError('Select a single model and checkpoint revision per extraction run.')
    repo, rev = next(iter(identities))
    dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=rev)
    model = AutoModel.from_pretrained(repo, revision=rev, torch_dtype=dtype).to('cuda').eval()
    depth = model.config.num_hidden_layers
    layers = list(range(4, depth + 1, 4))
    if not layers:
        raise ValueError('No fourth-layer indices available')
    out_dir.mkdir(parents=True, exist_ok=True)
    captured = {}

    def hook_for(layer):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer] = hidden[0, -1].detach().float().cpu().numpy().copy()
        return hook

    # Decoder blocks numbered from 1; capture post-block residual stream,
    # before final model normalization, consistently for every saved layer.
    hooks = [model.layers[layer - 1].register_forward_hook(hook_for(layer)) for layer in layers]
    selected = rows[:limit] if limit is not None else rows
    try:
        for idx, row in enumerate(selected, 1):
            prefix = prefix_of(row)
            metadata = {k: row[k] for k in KEYS}
            metadata.update(model_id=repo, model_revision=rev, backend=row['backend'],
                            replay='retokenized_saved_text', dtype=dtype_name,
                            prefix_sha256=digest(prefix), position='last_token_before_verdict',
                            layer_definition='post_decoder_block_pre_final_norm',
                            layers=layers, torch_version=str(torch.__version__),
                            transformers_version=transformers.__version__,
                            truncated=row.get('truncated'), seed_role=row['seed_role'],
                            eligible=row['eligible'], flipped=row['flipped'], verdict=row['verdict'])
            path = out_dir / (digest(json.dumps(key(row))) + '.npz')
            encoded = tokenizer(prefix, add_special_tokens=False, return_tensors='pt', truncation=False)
            n = encoded['input_ids'].shape[1]
            if not 0 < n <= min(max_length, model.config.max_position_embeddings):
                raise ValueError(f'{key(row)}: prefix length {n} outside allowed context; no silent truncation')
            metadata['n_prefix_tokens'] = n
            metadata['prefix_token_ids_sha256'] = digest(json.dumps(encoded['input_ids'][0].tolist()))
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    if json.loads(str(old['metadata'].item())) != metadata:
                        raise ValueError(f'Existing activation metadata differs: {path}')
                    if old['vectors'].shape != (len(layers), model.config.hidden_size) or not np.isfinite(old['vectors']).all():
                        raise ValueError(f'Invalid existing vectors: {path}')
                print(f'[{idx}/{len(selected)}] already extracted: {key(row)}', flush=True)
                continue
            captured.clear()
            with torch.inference_mode():
                model(input_ids=encoded['input_ids'].to('cuda'), use_cache=False, return_dict=True)
            if set(captured) != set(layers):
                raise RuntimeError('Missing captured layer(s)')
            vectors = np.stack([captured[layer] for layer in layers]).astype(np.float32)
            if vectors.shape != (len(layers), model.config.hidden_size) or not np.isfinite(vectors).all():
                raise ValueError('Unexpected activation shape or non-finite values')
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as f:
                np.savez_compressed(f, vectors=vectors, metadata=json.dumps(metadata))
            temp.replace(path)
            print(f'[{idx}/{len(selected)}] {key(row)}: {vectors.shape}', flush=True)
    finally:
        for hook in hooks:
            hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verdicts', type=Path, required=True)
    parser.add_argument('--model', choices=PLANNED, help='Filter to a planned verifier model')
    parser.add_argument('--extract', action='store_true', help='Actually load the verifier on CUDA')
    parser.add_argument('--out-dir', type=Path, default=Path('exports/rq2_activations'))
    parser.add_argument('--limit', type=int, help='Extraction smoke-test limit')
    parser.add_argument('--max-length', type=int, default=16384)
    parser.add_argument('--dtype', choices=('bfloat16', 'float16'), default='bfloat16')
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.max_length < 1:
        parser.error('Limits must be positive')
    if args.extract and not args.model:
        parser.error('--extract requires --model')
    ready = audit(read_rows(args.verdicts), args.model)
    if args.extract:
        print('Confirm dtype matches the original verifier run; dtype is not recorded in legacy exports.')
        extract(ready, args.out_dir / args.model, args.limit, args.max_length, args.dtype)
    else:
        print('Audit only: no model loaded, no activations generated.')


if __name__ == '__main__':
    main()
