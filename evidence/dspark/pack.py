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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--group', type=int, default=128)
    parser.add_argument('--include-head', action='store_true', help='also pack an explicit lm_head, retaining every row')
    args = parser.parse_args()
    args.output.mkdir()
    select = re.compile(r'.*\.mlp\.(gate_proj|up_proj|down_proj)\.weight')
    config = Int4WeightOnlyConfig(group_size=args.group, set_inductor_config=False)
    modules = {}
    elements = 0
    for shard in sorted(args.target.glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as reader:
            for key in reader.keys():
                if not select.fullmatch(key) and not (args.include_head and key == 'lm_head.weight'):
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
    if not modules:
        raise ValueError('no supported MLP projections in checkpoint')
    metadata = dict(torchao_version=version('torchao'), bits=4, group_size=args.group,
                    weight_elements=elements, modules=modules)
    shutil.copyfile(Path(__file__).resolve().parents[2] / 'axonmill/runtime/torchao_weights.py',
                    args.output / 'torchao_weights.py')
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    with torch.inference_mode():
        main()
