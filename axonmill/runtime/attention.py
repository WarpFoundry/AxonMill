"""Use the stock Hugging Face SDPA implementation when the model advertises support."""


def bind(model, root, stage):
    model.set_attn_implementation("sdpa")
    if model.config.get_text_config()._attn_implementation != "sdpa":
        raise ValueError("language model did not select SDPA")
    return {"operator": "pytorch-sdpa"}
