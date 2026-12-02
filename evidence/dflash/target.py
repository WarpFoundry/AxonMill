"""Local BF16 benchmark target with model-owned speculative cache transactions."""

import json
from pathlib import Path


def load(context):
    import torch
    from transformers import AutoModelForCausalLM, DynamicCache

    root = Path(context['root'])
    spec = json.loads((root / 'release.json').read_text())
    model = AutoModelForCausalLM.from_pretrained(
        root / 'target', dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
    ).to('cuda').eval()
    config = model.config.get_text_config()
    if spec['group_projections']:
        from axonmill.runtime import projections
        if config.model_type == 'qwen3':
            projections.bind_qwen3(model)
        else:
            projections.bind(model, root, {})
    if 'linear_attention' in getattr(config, 'layer_types', ()):
        from axonmill.runtime.speculative_gdn import begin_block, commit_block, install
        install(model, strategy='compact')

        class CacheTransaction:
            def __init__(self):
                self.cache = DynamicCache(config=config)

            def begin(self):
                begin_block(self.cache)

            def commit(self, consumed, width):
                commit_block(self.cache, consumed)

    @torch.inference_mode()
    def generate(task, payload):
        if task != 'spec-generate':
            raise ValueError(task)
        ids = torch.tensor([payload['input_ids']], device=model.device)
        output = model.generate(input_ids=ids, do_sample=False, max_new_tokens=payload['max_new_tokens'],
                                attention_mask=torch.ones_like(ids))
        return dict(token_ids=output[0, ids.shape[1]:].tolist())

    def warm(plan):
        ids = torch.zeros((1, max(1, int(plan['context']) - 2)), device=model.device, dtype=torch.long)
        with torch.inference_mode():
            model(ids, use_cache=True, logits_to_keep=1)
        return dict(input_tokens=ids.shape[1])

    if spec.get('pack_draft'):
        from axonmill.runtime.dflash_projection import bind as pack_draft
        generate.prepare_dflash_draft = pack_draft
    generate.fixed_warmup = warm
    generate.speculative_target = model
    generate.speculative_target_id = spec['target_revision']
    if 'linear_attention' in getattr(config, 'layer_types', ()):
        generate.open_speculative_cache = CacheTransaction
    return generate
