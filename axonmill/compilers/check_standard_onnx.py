"""Replay exported models in independent ONNX implementations, without MuxRT."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch


def audit(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(str(path), full_check=True)
    if ([(v.domain, v.version) for v in model.opset_import] != [("", 23)]
            or model.functions or any(n.domain for n in model.graph.node)):
        raise ValueError("expected a self-contained standard ONNX graph")
    locations = {entry.value for w in model.graph.initializer
                 for entry in w.external_data if entry.key == "location"}
    files = {}
    for name in sorted(locations):
        if Path(name).name != name or (path.parent/name).is_symlink():
            raise ValueError("expected adjacent weight file")
        with (path.parent/name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), external_sha256=files,
                operations=Counter(n.op_type for n in model.graph.node))


@torch.no_grad()
def denoiser(path, checkpoint):
    import onnxruntime as ort
    from diffusers import UNet2DModel
    result = audit(path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    model = UNet2DModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True,
                                        low_cpu_mem_usage=False).eval()
    errors = {}
    torch.manual_seed(7)
    for step in (0, 123, 999):
        sample = torch.randn(1, 3, 32, 32)
        t = torch.tensor([step])
        expected = model(sample, t).sample
        noise, = session.run(None, {"sample": sample.numpy(), "code": model.time_proj(t).numpy()})
        actual = torch.from_numpy(noise)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        errors[str(step)] = (actual-expected).abs().max().item()
    return dict(result, onnxruntime=ort.__version__, max_absolute_errors=errors)


@torch.no_grad()
def decoder(path, checkpoint):
    from onnx.reference import ReferenceEvaluator
    from transformers import AutoModelForCausalLM
    result = audit(path)
    evaluator = ReferenceEvaluator(str(path))
    length = evaluator.input_types[0].tensor_type.shape.dim[0].dim_value
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True,
                                                dtype=torch.bfloat16, attn_implementation="eager").eval()
    ids = torch.arange(length) % model.config.vocab_size
    expected = model(ids[None], use_cache=False).logits[0].float().numpy()
    output, = evaluator.run(None, {"ids": ids.numpy()})
    actual = output.astype(np.float32)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("invalid decoder output")
    diff = np.abs(actual-expected)
    mismatches = np.flatnonzero(actual.argmax(-1) != expected.argmax(-1))
    return dict(result, length=length, max_absolute_error=float(diff.max()),
                mean_absolute_error=float(diff.mean()), top1_mismatches=mismatches.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--denoiser", type=Path)
    parser.add_argument("--require-reference-match", action="store_true")
    args = parser.parse_args()
    if not (args.decoder or args.denoiser):
        parser.error("provide at least one reference checkpoint")
    torch.set_num_threads(4)
    report = dict(onnx=onnx.__version__, torch=torch.__version__, opset=23)
    if args.decoder:
        report["decoder"] = decoder(args.exports/"decoder.onnx", args.decoder)
    if args.denoiser:
        report["denoiser"] = denoiser(args.exports/"denoiser.onnx", args.denoiser)
    print(json.dumps(report, indent=2))
    if args.require_reference_match and args.decoder and report["decoder"]["top1_mismatches"]:
        raise SystemExit("independent ONNX decoder differs from reference")


if __name__ == "__main__":
    main()
