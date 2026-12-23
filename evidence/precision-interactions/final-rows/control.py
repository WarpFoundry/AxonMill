"""Check original eager BF16 choices on unlabelled prefixes."""
import json
from pathlib import Path
import sys

import torch
from axonmill.compilers.hybrid_export import load_source
from axonmill.compilers.source_panel import verify_manifest


def main(size, checkpoint, manifest, panel):
    identity = verify_manifest(checkpoint, manifest.read_bytes())
    prompt = json.loads(panel.read_bytes())["samples"][8]["prompt"]
    if len(prompt) != 512:
        raise ValueError("expected the frozen 512-token prompt")
    model = load_source(checkpoint).cuda()
    outputs = []
    with torch.inference_mode():
        for rows in (13, 16, 127, 128):
            ids = torch.tensor([prompt[:rows]], device="cuda")
            scores = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            if not scores.isfinite().all():
                raise ValueError("invalid logits")
            first, second = scores.topk(2).values.tolist()
            outputs.append(dict(rows=rows, selected=scores.argmax().item(), margin=first-second))
    print(json.dumps(dict(size=size, checkpoint=identity, runs=outputs)))


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
