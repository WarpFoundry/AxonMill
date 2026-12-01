"""Collect the deployed hidden rows reaching one feed-forward block."""

import torch


def capture_inputs(body, mlp, token_rows):
    class Captured(Exception):
        pass

    samples = []

    def capture(module, args):
        rows = args[0].flatten(0, -2)
        indices = torch.linspace(0, len(rows) - 1, min(len(rows), 256), device=rows.device).long()
        samples.append(rows[indices])
        raise Captured

    handle = mlp.register_forward_pre_hook(capture)
    try:
        for ids in token_rows:
            try:
                body(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
            except Captured:
                continue
            raise ValueError("the candidate did not enter the selected feed-forward block")
    finally:
        handle.remove()
    return torch.cat(samples)
