"""Compare BF16 and unrounded target logits at observed official DSpark divergences."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from deepspec.eval.base_evaluator import resolve_stop_token_ids
from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator

from axonmill.runtime.vocab_precision import fp32_logits


def rows(path):
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if r["repeat"] == 0}


def observe(head, hidden, logits, offset, pair):
    # Keep the complete projection shape used by this call. A sliced 1xH
    # matrix-vector product can choose a different reduction than block GEMM.
    shadow = fp32_logits(head, hidden)[0, offset]
    stock = logits[0, offset]
    return dict(position_in_block=offset, width=hidden.shape[-2],
                bf16_best=int(stock.argmax()), fp32_best=int(shadow.argmax()),
                bf16_pair=stock[pair].float().tolist(), fp32_pair=shadow[pair].tolist())


@torch.inference_mode()
def probe(args):
    ordinary, official = rows(args.ordinary), rows(args.official)
    ev = Qwen3DSparkEvaluator(0, SimpleNamespace(
        target_name_or_path=str(args.target), draft_name_or_path=str(args.draft), tasks=[],
        max_new_tokens=args.max_new_tokens, temperature=0, confidence_threshold=args.confidence,
        seed=args.seed, tensorboard_dir=None, step=None))
    model = ev.target_model
    head = model.get_output_embeddings()
    stops = resolve_stop_token_ids(model, ev.tokenizer)
    inputs = {}

    def remember(module, callargs):
        inputs["hidden"] = callargs[0]
    head_hook = head.register_forward_pre_hook(remember)
    changes = []
    try:
        for key, row in ordinary.items():
            ar = row["token_ids"][0]
            spec = official[key]["token_ids"][0]
            if ar == spec:
                continue
            if len(ar) != len(spec) or row["input_ids"] != official[key]["input_ids"]:
                raise ValueError(f"unaligned stock traces for {key}")
            idx = next(i for i in range(len(ar)) if ar[i] != spec[i])
            pair = [ar[idx], spec[idx]]
            ids = torch.tensor(row["input_ids"], device="cuda")
            generation = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=idx + 1,
                                        eos_token_id=stops, pad_token_id=model.generation_config.pad_token_id,
                                        do_sample=False, return_dict_in_generate=True, output_logits=True)
            if generation.sequences[0, -1].item() != pair[0]:
                raise ValueError(f"ordinary generation did not reproduce row {key}")
            ordinary_scores = observe(head, inputs["hidden"], generation.logits[-1][:, None], -1, pair)
            block_scores = []
            absolute = ids.shape[1] + idx - 1

            def at_position(module, callargs, kwargs, output):
                pos = kwargs.get("position_ids")
                if pos is not None:
                    offset = absolute - int(pos[0, 0])
                    if 0 <= offset < output.logits.shape[1]:
                        block_scores.append(observe(head, inputs["hidden"], output.logits, offset, pair))
            hook = model.register_forward_hook(at_position, with_kwargs=True)
            try:
                generated = ev.generate_one_sample(input_ids=ids, stop_token_ids=stops)
            finally:
                hook.remove()
            if generated.output_ids[0, ids.shape[1]:].tolist() != spec or block_scores[-1]["bf16_best"] != pair[1]:
                raise ValueError(f"official verification did not reproduce row {key}")
            final = block_scores[-1]
            changes.append(dict(id=key, first_mismatch=idx, token_pair=pair, ordinary=ordinary_scores,
                                final_verification=final, same_fp32_choice=ordinary_scores["fp32_best"] == final["fp32_best"]))
    finally:
        head_hook.remove()
    return dict(scope="Stock BF16 trajectories. Only the vocabulary outputs at the original first mismatch are recalculated.",
                target=args.target.name, draft=args.draft.name, confidence=args.confidence, max_new_tokens=args.max_new_tokens,
                torch_version=torch.__version__, device=torch.cuda.get_device_name(),
                traces={role:hashlib.sha256(path.read_bytes()).hexdigest()
                        for role, path in (("ordinary", args.ordinary), ("official", args.official))},
                recovered_at_original_prefix=sum(row["same_fp32_choice"] for row in changes), rows=changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "ordinary", "official", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--confidence", type=float, default=.3)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=980406)
    a = p.parse_args()
    a.output.write_text(json.dumps(probe(a), indent=2) + "\n")
