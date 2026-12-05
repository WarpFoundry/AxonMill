"""Measure the DFlash reference or a resident MuxRT service on identical prompt IDs."""

import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter_ns
import uuid


def stage(a, package=None, model_name='dflash-comparison'):
    package = package or a.output / 'package'
    package.mkdir()
    files = []
    for folder, source in [('target', a.target), ('draft', a.draft)]:
        dest = package / folder
        dest.mkdir()
        for file in sorted(source.iterdir()):
            if file.suffix in ('.safetensors', '.json', '.txt', '.jinja'):
                os.link(file.resolve(), dest / file.name)
                files.append(f'{folder}/{file.name}')
    if a.draft_mlp_overlay:
        meta = json.loads((a.draft_mlp_overlay / "metadata.json").read_text())
        from axonmill.source import digest
        for key, source in [("source_shards", a.draft), ("head_source_shards", a.target)]:
            if key in meta and {shard.name: digest(shard) for shard in source.glob("*.safetensors")} != meta[key]:
                raise ValueError(f"draft overlay {key} does not match the selected checkpoint")
        (package / "torchao").mkdir()
        for filename in ["metadata.json", *meta["modules"].values()]:
            if Path(filename).name != filename:
                raise ValueError("invalid draft overlay filename")
            os.link(a.draft_mlp_overlay / filename, package / "torchao" / filename)
            files.append("torchao/" + filename)
    shutil.copy(Path(__file__).resolve().parents[1] / 'chat_request.py', package / 'chat_request.py')
    shutil.copy(Path(__file__).with_name('target.py'), package / 'target.py')
    shutil.copy(a.muxrt_root / 'src/plugins/decoding/dflash_block.py', package / 'dflash_block.py')
    (package / 'release.json').write_text(json.dumps(dict(target_revision=a.target_revision, fp8_kernel_revision=a.fp8_kernel_revision,
                                                           fp8_packed=a.fp8_packed, pad_verification=a.pad_verification,
                                                           sibling_count=a.sibling_count, continuation_length=a.continuation_length, fp8_verify_tile=a.fp8_verify_tile,
                                                           fp8_graph_width=a.width + a.sibling_count + a.continuation_length if a.fp8_packed and a.graph_capacity else 0,
                                                           group_projections=a.group_projections, pack_draft=a.pack_draft,
                                                           graph_capacity=a.graph_capacity, resident_kv=a.resident_kv,
                                                           gdn_strategy=a.gdn_strategy, fused_residual=a.fused_residual,
                                                           shared_draft_context=a.shared_draft_context,
                                                           affine_norm=a.affine_norm, pack_parallel=a.pack_parallel)))
    profile = dict(requires=['cuda'], resident_mib={'$device': a.resident_mib, 'cpu:0': 2048},
                   session_mib={'$device': 256}, work_mib={'$device': 512}, context=a.context,
                   speculative_decoding=dict(entrypoint='dflash_block:bind', options=dict(
                       trained_for=a.target_revision, draft_path='draft', block_size=a.width,
                       rounds_per_step=a.rounds_per_step)),
                   plugin_warmups={'speculative_decoding': dict(input_ids=[17, 19, 23], max_new_tokens=a.width + 1)})
    if a.xpress:
        runtime = Path(__file__).resolve().parents[2] / "axonmill/runtime"
        for name in ("xpress_refiner.py", "xpress_choices.py"):
            shutil.copy(runtime / name, package / name)
            files.append(name)
        profile["speculative_decoding"]["options"].update(proposal_refiner="xpress", draft_architecture="Qwen3XPressModel",
                                                         refine_passes=a.refine_passes,
                                                         refine_candidates=a.refine_candidates, capture_refiner=a.capture_refiner)
    if a.continuation_length:
        profile["speculative_decoding"]["options"]["continuation_length"] = a.continuation_length
    if a.sibling_count:
        profile["speculative_decoding"]["options"]["sibling_count"] = a.sibling_count
    if a.min_width is not None:
        profile["speculative_decoding"]["options"]["min_block_size"] = a.min_width
    ordinary = {k: v for k, v in profile.items() if k not in ('speculative_decoding', 'plugin_warmups')}
    ordinary['profile'] = 'ar'
    ordinary['files'] = ['target.py', 'chat_request.py', 'release.json', *[f for f in files if f.startswith('target/')]]
    profile['profile'] = 'dflash'
    manifest = dict(abi=1, model=model_name, tasks=['spec-generate', 'chat'], entrypoint='target:load',
                    files=['target.py', 'chat_request.py', 'release.json', 'dflash_block.py', *files], targets={'cuda': [ordinary, profile]})
    (package / 'muxrt_model.json').write_text(json.dumps(manifest, indent=2))
    return package


def measure(a, client):
    prompts = [json.loads(line) for line in a.panel.read_text().splitlines()]
    if any(len(row['input_ids']) != 1 or len(row['input_ids'][0]) + a.tokens > a.context for row in prompts):
        raise ValueError('panel exceeds the declared batch or context')
    for row in prompts if a.warm_panel else prompts[:a.warmup]:
        client(row['input_ids'][0])
    with (a.output / 'trials.jsonl').open('x') as stream:
        for repeat in range(a.repeats):
            for row in prompts:
                start = perf_counter_ns()
                result = client(row['input_ids'][0])
                end = perf_counter_ns()
                elapsed = (end - start) / 1e9
                if 'decode_started_ns' in result:
                    first = result.pop('decode_started_ns')
                    if not start <= first <= end:
                        raise ValueError('inconsistent first-token clock')
                    count = len(result['token_ids'])-1
                    result.update(decode_elapsed_s=(end-first)/1e9 if count else 0, decode_tokens=count)
                ids = result['token_ids']
                if not (len(ids) == a.tokens or (0 < len(ids) < a.tokens and ids[-1] in a.stop_id)):
                    raise ValueError('output ended outside the requested token budget or stop policy')
                result['token_ids'] = [result['token_ids']]
                print(json.dumps(dict(**row, repeat=repeat, elapsed_s=elapsed, **result)), file=stream, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=('ar', 'official', 'muxrt', 'muxrt-ar', 'package'))
    for field in ['target', 'draft', 'output']:
        p.add_argument('--'+field, type=Path, required=True)
    for field in ['muxrt-root', 'binary', 'worker-python', 'cache']:
        p.add_argument('--'+field, type=Path)
    p.add_argument('--panel', type=Path)
    p.add_argument('--target-revision')
    p.add_argument('--width', type=int, default=16)
    p.add_argument('--xpress', action='store_true', help='load the causal refiner from the co-trained checkpoint')
    p.add_argument('--capture-refiner', action='store_true', help='capture the full-width refinement passes')
    p.add_argument('--refine-passes', type=int, help='number of parallel token refinement passes')
    p.add_argument('--refine-candidates', type=int, help='draft readout candidates per position; zero uses the full vocabulary')
    p.add_argument('--continuation-length', type=int, default=0, help='verify a second path conditioned on the runner-up token')
    p.add_argument('--sibling-count', type=int, default=0, help='verify a second draft choice at the first N positions')
    p.add_argument('--min-width', type=int, help='adapt proposal widths between this minimum and --width')
    p.add_argument('--rounds-per-step', type=int, default=4)
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--fp8-kernel-revision', help='use a pinned local CUDA kernel for an official FP8 checkpoint')
    p.add_argument('--fp8-verify-tile', type=int, choices=(32, 64, 128), default=0)
    p.add_argument('--fp8-packed', action='store_true', help='use packed FP8 target projections in MuxRT')
    p.add_argument('--draft-mlp-overlay', type=Path, help='prepacked full-width MLPs for the draft model')
    p.add_argument('--measure-decode', action='store_true')
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--stop-id', type=int, action='append', default=[], help='retain and stop on these token IDs')
    p.add_argument('--warm-panel', action='store_true')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--resident-mib', type=int, default=12160, help='fixed device resident allocation for this package')
    p.add_argument('--context', type=int, default=2048)
    p.add_argument('--group-projections', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--pack-draft', action='store_true')
    group.add_argument('--shared-draft-context', action='store_true')
    p.add_argument('--graph-capacity', type=int, default=0)
    p.add_argument('--resident-kv', action='store_true')
    p.add_argument('--pad-verification', action='store_true', help='verify short causal tails at the resident graph width')
    p.add_argument('--fused-residual', action='store_true')
    p.add_argument('--pack-parallel', action='store_true', help='pack parallel hybrid recurrent and attention projections')
    p.add_argument('--affine-norm', action='store_true')
    p.add_argument('--gdn-strategy', choices=('snapshots', 'compact'), default='snapshots')
    a = p.parse_args()
    if a.continuation_length and not (0 < a.continuation_length < a.width and a.xpress and not a.sibling_count
                                      and a.fused_residual and a.min_width is None):
        p.error("a conditioned secondary path requires XPress and a fixed-width fused tree verifier")
    if a.sibling_count and not (0 < a.sibling_count < a.width and a.fused_residual and a.min_width is None):
        p.error("tree verification requires a fused dense graph with a fixed width and valid fork count")
    if a.pad_verification and not (a.resident_kv and a.graph_capacity and not a.fused_residual):
        p.error("padded tails require the standard dense resident verifier")
    if a.fp8_verify_tile and not (a.fp8_packed and a.graph_capacity and a.width + a.sibling_count + a.continuation_length <= 64):
        p.error("column tiling requires a packed FP8 graph with at most 64 verifier positions")
    if a.fp8_packed and not a.fp8_kernel_revision:
        p.error("packed FP8 requires the pinned reference kernel")
    if a.measure_decode and a.arm == "muxrt-ar":
        p.error("this package only exposes a first-token timestamp for speculative execution")
    if a.fused_residual and not (a.graph_capacity and a.group_projections and a.resident_kv):
        p.error('fused residuals require a packed dense target and a resident graph')
    if a.arm == 'package':
        if not (a.target_revision and a.muxrt_root):
            p.error('package requires the target revision and MuxRT source checkout')
        stage(a, a.output, a.target.name)
        return
    if not a.panel:
        p.error('benchmark arms require a rendered token panel')
    a.output.mkdir(parents=True)
    if a.arm in ('muxrt', 'muxrt-ar'):
        if not all((a.target_revision, a.muxrt_root, a.binary, a.worker_python, a.cache)):
            p.error('MuxRT requires a target revision, checkout, binary, interpreter and cache')
        from axonmill.measure import endpoints, exchange
        pkg = stage(a)
        with endpoints(a.binary, [pkg], a.worker_python, a.cache, a.output, 1280, native=True,
                       profile='dflash' if a.arm == 'muxrt' else 'ar') as sock:
            def serve(ids):
                request = dict(id=uuid.uuid4().hex, model='dflash-comparison', task='spec-generate',
                               input=dict(input_ids=ids, max_new_tokens=a.tokens, stop_ids=a.stop_id, measure_decode=a.measure_decode))
                return exchange(sock, request)['ok']
            measure(a, serve)
    else:
        import torch
        if a.fp8_kernel_revision:
            from axonmill.runtime.fp8_shared_input import pin_cuda_kernel
            pin_cuda_kernel(a.fp8_kernel_revision)
        from dflash.benchmark import load_transformers_models
        from dflash.model import dflash_generate
        model, draft, _ = load_transformers_models(str(a.target), str(a.draft), 'cuda')

        def generate(ids):
            prompt = torch.tensor([ids], device=model.device)
            output = dflash_generate(draft, model, prompt, a.tokens, a.stop_id or None,
                                     block_size=1 if a.arm == 'ar' else a.width, return_stats=a.measure_decode)
            timing = {}
            if a.measure_decode:
                count = output.num_output_tokens - 1
                timing = dict(decode_tokens=count, decode_elapsed_s=output.time_per_output_token * output.num_output_tokens if count else 0)
                output = output.output_ids
            return dict(token_ids=output[0, len(ids):].tolist(), **timing)
        measure(a, generate)


if __name__ == '__main__':
    main()
