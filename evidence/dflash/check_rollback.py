"""Compare greedily cached reference tokens with repeated partially rejected Qwen3.5 blocks."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from axonmill.runtime.speculative_gdn import install, begin_block, commit_block


@torch.inference_mode()
def check(model, ids, steps=20, strategy="snapshots"):
    def start():
        cache = DynamicCache(config=model.config.get_text_config())
        out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return cache, out.logits[:, -1].argmax(-1).view(1, 1)

    cache, token = start()
    reference = []
    for _ in range(steps + 1):
        reference.append(int(token))
        token = model(token, past_key_values=cache).logits[:, -1].argmax(-1).view(1, 1)
    install(model, strategy=strategy)
    cache, _ = start()
    committed = []
    offset = 0
    for accept in (0, 1, 4, 2, 1, 4, 2, 2, 4):
        if offset == steps:
            break
        accept = min(accept, steps-offset)
        block = reference[offset:offset+accept] + [7] * (4-accept)
        begin_block(cache)
        out = model(torch.tensor([block], device=ids.device), past_key_values=cache)
        commit_block(cache, accept)
        committed.extend(out.logits[0, :accept].argmax(-1).tolist())
        offset += accept
    assert committed == reference[1:steps + 1], (committed, reference[1:])
    return dict(committed_tokens=len(committed), matches=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument("--strategy", choices=("snapshots", "compact"), default="snapshots")
    args = parser.parse_args()
    target = AutoModelForCausalLM.from_pretrained(args.weights, dtype=torch.bfloat16,
                                                  attn_implementation='sdpa').cuda().eval()
    first = json.loads(args.panel.read_text().splitlines()[0])
    print(check(target, torch.tensor(first['input_ids'], device='cuda'), strategy=args.strategy))
