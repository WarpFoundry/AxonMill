"""Measure the upstream full-vocabulary XPress graph on a frozen token panel."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM


def upstream_model(checkout):
    # The upstream benchmark imports this source from its checkout.
    sys.path.insert(0, str(checkout.resolve()))
    spec = importlib.util.spec_from_file_location("xpress_upstream_dflash", checkout / "model/dflash.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DFlashDraftModel


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["checkout", "target", "draft", "panel", "output"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--fp8-revision")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    draft_model = upstream_model(args.checkout)
    from refiners.xpress import XPressRefineGraphRunner
    from refiners.xpress_head import XPressRefinerHead

    if args.fp8_revision:
        from axonmill.runtime.fp8_shared_input import pin_cuda_kernel
        pin_cuda_kernel(args.fp8_revision)
    options = dict(dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.target, **options).to("cuda").eval()
    draft = draft_model.from_pretrained(args.draft, **options).to("cuda").eval()
    cfg = json.loads((args.draft / "config.json").read_text())
    width, rank = cfg["block_size"], cfg["xpress_rank"]
    head = XPressRefinerHead(cfg["vocab_size"], cfg["hidden_size"], width, markov_rank=rank,
                            mlp_ratio=cfg["xpress_mlp_hidden"] // rank).to(device=model.device, dtype=model.dtype).eval()
    with safe_open(args.draft / "model.safetensors", framework="pt") as reader:
        weights = {key.removeprefix("xpress_head."): reader.get_tensor(key)
                   for key in reader.keys() if key.startswith("xpress_head.")}
    missing, extra = head.load_state_dict(weights, strict=False)
    if set(missing) != {"mix.tril"} or extra:
        raise ValueError(f"incomplete upstream refiner checkpoint: missing={missing}, unexpected={extra}")
    head.fold_mixer_()
    passes = cfg["xpress_num_passes"]
    graph = XPressRefineGraphRunner(head, width, passes, cfg["hidden_size"], cfg["vocab_size"], model.device)
    eos = json.loads((args.target / "generation_config.json").read_text())["eos_token_id"]
    stops = eos if isinstance(eos, list) else [eos]

    def generate(row):
        prompt = torch.tensor(row["input_ids"], device=model.device)
        start = perf_counter()
        reply = draft.spec_generate(prompt, model, args.tokens, temperature=0, stop_token_ids=stops,
                                    return_dict=True, xpress_refine_passes=passes, xpress_refiner=head,
                                    xpress_graph_runner=graph)
        tokens = reply.output_ids[0, reply.num_input_tokens:].tolist()
        elapsed = perf_counter() - start
        if not 1 <= len(tokens) <= args.tokens or (len(tokens) < args.tokens and tokens[-1] not in stops):
            raise ValueError("upstream output violates the shared token budget")
        # Upstream divides its synchronized decode interval by the entire output length.
        return dict(token_ids=[tokens], elapsed_s=elapsed, decode_tokens=len(tokens) - 1,
                    decode_elapsed_s=reply.time_per_output_token * len(tokens) if len(tokens) > 1 else 0,
                    verification_steps=len(reply.acceptance_lengths))

    rows = [json.loads(line) for line in args.panel.read_text().splitlines()]
    for row in rows[:4]:
        generate(row)
    with args.output.open("x") as out:
        for rep in range(args.repeats):
            for row in rows:
                print(json.dumps(dict(**row, repeat=rep, **generate(row))), file=out, flush=True)


if __name__ == "__main__":
    main()
