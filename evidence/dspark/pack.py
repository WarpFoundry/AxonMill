"""Export a full-width W4A16 overlay for the target's dense MLP projections."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
from safetensors import safe_open
import torch
from torchao.quantization import Int4WeightOnlyConfig
from axonmill.plugins.torchao import save_packed_linear


def pack_proposal_head(checkpoint, output, config):
    cfg = json.loads((checkpoint / "config.json").read_text())
    keys = ["lm_head.weight"]
    if cfg.get("tie_word_embeddings"):
        keys.append("model.embed_tokens.weight")
    shards = sorted(checkpoint.glob("*.safetensors"))
    for key in keys:
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as reader:
                if key in reader.keys():
                    weight = reader.get_tensor(key)
                    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
                        raise ValueError("expected a BF16 output vocabulary")
                    save_packed_linear(weight, config, output)
                    return weight.numel()
    raise ValueError("cannot locate the checkpoint output vocabulary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--group', type=int, default=128)
    parser.add_argument('--mlp-prefix', default='', help='only pack MLPs below this module path (e.g. layers)')
    parser.add_argument('--include-head', action='store_true', help='also pack an explicit lm_head, retaining every row')
    parser.add_argument('--proposal-head-from', type=Path,
                        help='pack a private drafter copy of the specified target vocabulary')
    args = parser.parse_args()
    args.output.mkdir()
    select = re.compile(r'.*\.mlp\.(gate_proj|up_proj|down_proj)\.weight')
    config = Int4WeightOnlyConfig(group_size=args.group, set_inductor_config=False)
    modules = {}
    elements = 0
    for shard in sorted(args.target.glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as reader:
            for key in reader.keys():
                eligible = select.fullmatch(key) and (not args.mlp_prefix or key.startswith(args.mlp_prefix + '.'))
                if not eligible and not (args.include_head and key == 'lm_head.weight'):
                    continue
                matrix = reader.get_tensor(key)
                n, k = matrix.shape
                name = key.removesuffix('.weight')
                filename = name + '.pt'
                save_packed_linear(matrix, config, args.output / filename)
                modules[name] = filename
                elements += n * k
    if args.include_head and "lm_head" not in modules:
        raise ValueError("checkpoint has no explicit lm_head.weight")
    if args.proposal_head_from:
        name = "proposal_output_head"
        modules[name] = name + ".pt"
        elements += pack_proposal_head(args.proposal_head_from, args.output / modules[name], config)
    if not modules:
        raise ValueError('no supported MLP projections in checkpoint')
    metadata = dict(torchao_version=version('torchao'), bits=4, group_size=args.group,
                    weight_elements=elements, modules=modules)
    from axonmill.source import digest
    metadata['source_shards'] = {shard.name: digest(shard) for shard in sorted(args.target.glob('*.safetensors'))}
    if args.proposal_head_from:
        metadata['head_source_shards'] = {shard.name: digest(shard)
                                          for shard in sorted(args.proposal_head_from.glob('*.safetensors'))}
    shutil.copyfile(Path(__file__).resolve().parents[2] / 'axonmill/runtime/torchao_weights.py',
                    args.output / 'torchao_weights.py')
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    with torch.inference_mode():
        main()
