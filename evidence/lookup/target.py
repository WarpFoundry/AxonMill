"""Dense BF16 text package for ordinary chat and speculative generation."""
from pathlib import Path


def model_from(path):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda").eval()


def generate(model, ids, limit, options=None):
    import torch

    prompt = torch.tensor([ids], device=model.device)
    settings = dict(do_sample=False, max_new_tokens=limit, eos_token_id=None, pad_token_id=0)
    settings.update(options or {})
    with torch.inference_mode():
        out = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), **settings)
    return out[0, len(ids):].tolist()


def load(context):
    from types import SimpleNamespace
    from transformers import AutoTokenizer

    path = Path(context["root"]) / "target"
    model = model_from(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    stops = model.generation_config.eos_token_id
    if stops is None:
        stops = tokenizer.eos_token_id
    stops = [stops] if isinstance(stops, int) else list(stops or ())

    class Target:
        speculative_target = model

        def prepare_lookup_request(self, task, payload):
            if task != "chat":
                return None
            if payload.get("temperature", 0) != 0:
                raise ValueError("this profile supports greedy chat")
            kwargs = dict(payload.get("chat_template_kwargs", {}))
            if "tools" in payload:
                kwargs["tools"] = payload["tools"]
            encoded = tokenizer.apply_chat_template(
                payload["messages"], tokenize=True, add_generation_prompt=True, **kwargs
            )
            ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
            limit = payload.get("max_tokens", 64)
            if not ids or limit < 1 or len(ids) + limit > context["plan"]["context"]:
                raise ValueError("chat input and generation budget exceed the model plan")
            request = dict(input_ids=ids, max_new_tokens=limit, stop_ids=stops)

            def format_output(output):
                tokens = output["token_ids"]
                return dict(**output, text=tokenizer.decode(tokens, skip_special_tokens=True),
                            input_tokens=len(ids), output_tokens=len(tokens))

            return request, format_output

        def open(self, task, payload):
            if task == "spec-generate":
                return SimpleNamespace(request=payload, format_output=None)
            prepared = self.prepare_lookup_request(task, payload)
            if prepared is None:
                raise ValueError(task)
            return SimpleNamespace(request=prepared[0], format_output=prepared[1])

        def step(self, state):
            request = state.request
            tokens = generate(model, request["input_ids"], request["max_new_tokens"],
                              {"eos_token_id": request.get("stop_ids") or None})
            output = dict(token_ids=tokens)
            return dict(phase="forward", work=dict(unit="output_tokens", count=len(tokens)),
                        output=state.format_output(output) if state.format_output else output)

        def fixed_warmup(self, plan):
            ids = [1] * (int(plan["context"]) - 1)
            generate(model, ids, 1)
            return dict(input_tokens=len(ids))

    target = Target()
    options = context["plan"]["options"].get("speculative_decoding", {}).get("options", {})
    if options.get("graph_capacity"):
        from axonmill.runtime.lookup_graph import verifier_factory
        target.open_lookup_verifier = verifier_factory(model, options["draft_tokens"], options["graph_capacity"],
                                                       options.get("natural_width", False))
    return target
