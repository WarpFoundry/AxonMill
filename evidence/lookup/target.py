"""Dense BF16 causal model used by the library and isolated service comparisons."""
from pathlib import Path


def model_from(path):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                  local_files_only=True).to('cuda').eval()
    return model


def generate(model, ids, limit, options=None):
    import torch
    prompt = torch.tensor([ids], device=model.device)
    with torch.inference_mode():
        out = model.generate(
            input_ids=prompt, attention_mask=torch.ones_like(prompt),
            do_sample=False, max_new_tokens=limit, eos_token_id=None, pad_token_id=0, **(options or {})
        )
    return out[0, len(ids):].tolist()


def load(context):
    from types import SimpleNamespace
    model = model_from(Path(context['root'])/'target')

    class Target:
        speculative_target = model

        def open(self, task, payload):
            if task != 'spec-generate':
                raise ValueError(task)
            return SimpleNamespace(payload=payload)

        def step(self, state):
            p = state.payload
            ids = generate(model,p['input_ids'],p['max_new_tokens'])
            return dict(phase='forward',work=dict(unit='output_tokens',count=len(ids)),output=dict(token_ids=ids))

        def fixed_warmup(self, plan):
            ids = [1] * (int(plan['context'])-1)
            generate(model,ids,1)
            return dict(input_tokens=len(ids))
    target = Target()
    options = context['plan']['options'].get('speculative_decoding', {}).get('options', {})
    if options.get('graph_capacity'):
        from axonmill.runtime.lookup_graph import verifier_factory
        target.open_lookup_verifier = verifier_factory(model, options['draft_tokens'], options['graph_capacity'])
    return target
