"""Local benchmark target with model-owned speculative cache transactions."""

import json
from pathlib import Path


def load(context):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    root = Path(context['root'])
    spec = json.loads((root / 'release.json').read_text())
    if spec.get('fp8_kernel_revision'):
        from axonmill.runtime.fp8_shared_input import pin_cuda_kernel
        pin_cuda_kernel(spec['fp8_kernel_revision'])
    model = AutoModelForCausalLM.from_pretrained(
        root / 'target', dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
    ).to('cuda').eval()
    from .chat_request import chat_preparer
    tokenizer = AutoTokenizer.from_pretrained(root / 'target', local_files_only=True)
    prepare = chat_preparer(model, tokenizer, context['plan']['context'])
    config = model.config.get_text_config()
    if spec.get('affine_norm'):
        from axonmill.runtime.norm import bind as bind_norm
        bind_norm(model, root, {'fuse_reduction': False})
    if spec.get('fp8_packed'):
        from axonmill.runtime import fp8_packed
        fp8_packed.bind(model)
        if spec.get("fp8_graph_width") and context["plan"]["options"].get("speculative_decoding"):
            from axonmill.runtime import fp8_graph
            fp8_graph.bind(model, spec["fp8_graph_width"], column_tile=spec.get("fp8_verify_tile", 0))
    elif spec['group_projections']:
        if (root / "packed_ops/projections.py").is_file():
            from .packed_ops import projections
        else:
            from axonmill.runtime import projections
        if config.model_type == 'qwen3':
            projections.bind_qwen3(model)
        else:
            projections.bind(model, root, {})
    if 'linear_attention' in getattr(config, 'layer_types', ()):
        if spec.get('pack_parallel'):
            from axonmill.runtime import grouped
            grouped.bind(getattr(model.model, 'language_model', model.model), root, {})
        from axonmill.runtime.speculative_gdn import begin_block, commit_block, install
        install(model, strategy=spec.get('gdn_strategy', 'snapshots'))

        class CacheTransaction:
            def __init__(self):
                self.cache = DynamicCache(config=config)

            def begin(self):
                begin_block(self.cache)

            def commit(self, consumed, width):
                commit_block(self.cache, consumed)

    @torch.inference_mode()
    def generate(task, payload):
        format_output = None
        if task != 'spec-generate':
            prepared = prepare(task, payload)
            if prepared is None:
                raise ValueError(task)
            payload, format_output = prepared
        ids = torch.tensor([payload['input_ids']], device=model.device)
        output = model.generate(input_ids=ids, do_sample=False, max_new_tokens=payload['max_new_tokens'],
                                attention_mask=torch.ones_like(ids), eos_token_id=payload.get('stop_ids') or None,
                                pad_token_id=model.generation_config.pad_token_id)
        result = dict(token_ids=output[0, ids.shape[1]:].tolist())
        return format_output(result) if format_output else result

    def warm(plan):
        ids = torch.zeros((1, max(1, int(plan['context']) - 2)), device=model.device, dtype=torch.long)
        with torch.inference_mode():
            model(ids, use_cache=True, logits_to_keep=1)
        return dict(input_tokens=ids.shape[1])

    if spec.get('pad_verification') and config.model_type != 'qwen3':
        raise ValueError("padded verification requires the dense Qwen3 target")

    if spec.get('graph_capacity'):
        from axonmill.runtime.speculative_graph import TargetGraph
        graph = None
        capacity = spec['graph_capacity']

        def open_verifier(taps, width, length):
            nonlocal graph
            if length + width > capacity:
                return None
            resident = spec.get('resident_kv', False)
            if graph is None:
                if resident:
                    from axonmill.runtime.dense_verifier import DenseVerifier
                    graph = DenseVerifier(model, tuple(taps), capacity)
                else:
                    graph = TargetGraph(model.model, model.get_output_embeddings(), tuple(taps))

            class Verifier:
                def __init__(self):
                    self.slot = graph.open() if resident else None
                    self.cache = self.slot.cache if self.slot else DynamicCache(config=config)
                    self.cache.activate_past_recording()
                    self.tail = False

                def verify(self, ids):
                    self.tail = ids.shape[1] < width
                    if self.tail and spec.get('pad_verification'):
                        self.tail = False
                        return self.slot.verify_prefix(ids, width)
                    if self.tail:
                        if self.slot is not None:
                            self.slot.finish_graph()
                        result = model(ids, past_key_values=self.cache, use_cache=True, output_hidden_states=True)
                        return result.logits.argmax(-1), tuple(result.hidden_states[i+1] for i in taps)
                    if self.slot is not None:
                        return self.slot.verify(ids)
                    _, predicted, features = graph.verify(self.cache, ids, capacity)
                    return predicted, features

                def commit(self, consumed, verified_width):
                    if self.tail:
                        self.cache.crop(consumed - verified_width)
                    elif self.slot is not None:
                        self.slot.commit(consumed, verified_width)
                    else:
                        graph.commit(self.cache, consumed)

                def close(self):
                    if self.slot is not None:
                        self.slot.close()

            return Verifier()

        if 'linear_attention' in getattr(config, 'layer_types', ()):
            from axonmill.runtime.dflash_hybrid import open_hybrid_verifier
            generate.open_dflash_verifier = open_hybrid_verifier(model, capacity)
        elif config.model_type == 'qwen3':
            if spec.get('fused_residual'):
                def install_verifier(factory, **options):
                    verifier = factory(model, capacity, **options)
                    if spec.get("sibling_count") or spec.get("continuation_length"):
                        generate.open_dflash_tree_verifier = lambda taps, parents, length: verifier(
                            taps, len(parents), length, parents)
                    else:
                        generate.open_dflash_verifier = verifier

                stages = context.get("stage_providers", {})
                if "target" in stages.get("verify", {}):
                    def bind_stages(selected):
                        options = {}
                        confirmed = {"target": selected["verify"]["target"]}
                        if "prediction" in stages["verify"]:
                            options["prediction_factory"] = stages["verify"]["prediction"](model.get_output_embeddings())
                            confirmed["prediction"] = selected["verify"]["prediction"]
                        if "mlp_gate" in stages["verify"]:
                            width = context["plan"]["options"]["speculative_decoding"]["options"]["block_size"]
                            stages["verify"]["mlp_gate"](model, width)
                            confirmed["mlp_gate"] = selected["verify"]["mlp_gate"]
                        install_verifier(stages["verify"]["target"], **options)
                        return {"verify": confirmed}
                    generate.bind_stages = bind_stages
                else:
                    from axonmill.runtime.dflash_dense import fused_verifier
                    install_verifier(fused_verifier)
            else:
                generate.open_dflash_verifier = open_verifier
        else:
            raise ValueError('the selected graph needs a compatible dense or hybrid target adapter')
    if spec.get('shared_draft_context'):
        from axonmill.runtime.dflash_context_projection import bind as pack_context
        generate.prepare_dflash_draft = pack_context
    elif spec.get('pack_draft'):
        from axonmill.runtime.dflash_projection import bind as pack_draft
        generate.prepare_dflash_draft = pack_draft
    overlay = root / 'torchao/metadata.json'
    if overlay.is_file():
        from axonmill.runtime.torchao_weights import bind as bind_overlay
        transform = getattr(generate, 'prepare_dflash_draft', None)

        def prepare_draft(draft):
            if transform is not None:
                transform(draft)
            metadata = json.loads(overlay.read_text())
            if "proposal_output_head" in metadata["modules"]:
                from torch import nn
                head = model.get_output_embeddings()
                if type(head) is not nn.Linear or head.bias is not None:
                    raise ValueError("a draft vocabulary overlay requires a bias-free linear target head")
                proposal = nn.Linear(head.in_features, head.out_features, bias=False,
                                     dtype=head.weight.dtype, device="meta")
                proposal.weight = head.weight
                draft.proposal_output_head = proposal
            bind_overlay(draft, root, metadata)

        generate.prepare_dflash_draft = prepare_draft
    if (root / "xpress_refiner.py").is_file():
        from .xpress_refiner import ProjectedRefiner, load as load_refiner

        def build_proposer(draft, path, checkpoint, options):
            if options["proposal_refiner"] != "xpress":
                raise ValueError("unknown proposal refiner for this package")
            head = getattr(draft, "proposal_output_head", model.get_output_embeddings())
            extra = {"continuation_length": options["continuation_length"]} if options.get("continuation_length") else {}
            refiner = load_refiner(path, checkpoint, model.device, model.dtype,
                                   options.get("refine_passes"), options.get("refine_candidates"), **extra)
            return ProjectedRefiner(refiner, lambda hidden: draft.compute_logits(hidden, head),
                                    checkpoint["block_size"], options.get("capture_refiner", False))

        generate.build_dflash_proposer = build_proposer
    generate.prepare_speculative_request = prepare
    generate.fixed_warmup = warm
    generate.speculative_target = model
    generate.speculative_target_id = spec['target_revision']
    if 'linear_attention' in getattr(config, 'layer_types', ()):
        generate.open_speculative_cache = CacheTransaction
    return generate
