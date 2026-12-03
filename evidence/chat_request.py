"""Apply the checkpoint's own chat protocol to an ordinary or speculative token request."""


def chat_preparer(model, tokenizer, max_context):
    stops = model.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else list(stops or ())
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in stops:
        stops.append(tokenizer.eos_token_id)

    def prepare(task, payload):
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
        if not ids or limit < 1 or len(ids) + limit > max_context:
            raise ValueError("chat input and generation budget exceed the model plan")
        request = dict(input_ids=ids, max_new_tokens=limit, stop_ids=stops)

        def format_output(output):
            tokens = output["token_ids"]
            return dict(**output, text=tokenizer.decode(tokens, skip_special_tokens=True),
                        input_tokens=len(ids), output_tokens=len(tokens))

        return request, format_output

    return prepare
