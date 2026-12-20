"""Replay exported models in independent ONNX implementations, without MuxRT."""
import argparse
from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import onnx
import torch


def audit(path):
    model = onnx.load(path, load_external_data=False)
    if ([(v.domain, v.version) for v in model.opset_import] != [("", 23)]
            or model.functions or any(n.domain for n in model.graph.node)):
        raise ValueError("expected a self-contained standard ONNX graph")
    # Writer appends each distinct initializer once in graph order. Check
    # that every sidecar byte is accounted for before invoking a reference runtime.
    ends = {}
    for weight in model.graph.initializer:
        if weight.data_location != onnx.TensorProto.EXTERNAL:
            continue
        fields = {e.key: e.value for e in weight.external_data}
        name = fields.get("location", "")
        if (len(fields) != len(weight.external_data) or not re.fullmatch(r"[a-f0-9]{64}\.data", name)
                or (path.parent/name).is_symlink()):
            raise ValueError("expected adjacent content-addressed weight file")
        size = math.prod(weight.dims) * onnx.helper.tensor_dtype_to_np_dtype(weight.data_type).itemsize
        offset = ends.get(name, 0)
        if fields.get("offset") != str(offset) or fields.get("length") != str(size):
            raise ValueError(f"{weight.name}: inconsistent external weight range")
        ends[name] = offset + size
    files = {}
    for name, size in sorted(ends.items()):
        file = path.parent/name
        if file.stat().st_size != size:
            raise ValueError("external weight size mismatch")
        with file.open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if files[name]+".data" != name:
            raise ValueError("external weight digest mismatch")
    onnx.checker.check_model(str(path), full_check=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(sha256=digest, external_sha256=files,
                operations=Counter(n.op_type for n in model.graph.node))


def cpu_session(path):
    import onnxruntime as ort
    result = audit(path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return dict(result, onnxruntime=ort.__version__), session


@torch.no_grad()
def denoiser(path, checkpoint):
    from diffusers import UNet2DModel
    result, session = cpu_session(path)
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
    return dict(result, max_absolute_errors=errors)


@torch.no_grad()
def vae(exports):
    """Compare independent CPU ONNX and CUDA Torch executions on the export probe."""
    result, session = cpu_session(exports/"vae.onnx")
    sample = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(193), dtype=torch.float16)
    expected = torch.export.load(exports/"vae.pt2").module().cuda()(sample.cuda()).cpu()
    output, = session.run(None, {"latent": sample.numpy()})
    actual = torch.from_numpy(output)
    if actual.shape != (1, 3, 512, 512) or actual.dtype != torch.float16 or not actual.isfinite().all():
        raise ValueError("invalid VAE decoder output")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.01)
    error = (actual.float()-expected.float()).abs()
    return dict(result, seed=193, mean_absolute_error=error.mean().item(), max_absolute_error=error.max().item())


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
    parser.add_argument("--vae", action="store_true", help="check vae.onnx against the sibling vae.pt2 on CUDA")
    parser.add_argument("--require-reference-match", action="store_true")
    args = parser.parse_args()
    if not (args.decoder or args.denoiser or args.vae):
        parser.error("select --decoder, --denoiser or --vae")
    torch.set_num_threads(4)
    report = dict(onnx=onnx.__version__, torch=torch.__version__, opset=23)
    if args.decoder:
        report["decoder"] = decoder(args.exports/"decoder.onnx", args.decoder)
    if args.denoiser:
        report["denoiser"] = denoiser(args.exports/"denoiser.onnx", args.denoiser)
    if args.vae:
        report["vae"] = vae(args.exports)
    print(json.dumps(report, indent=2))
    if args.require_reference_match and args.decoder and report["decoder"]["top1_mismatches"]:
        raise SystemExit("independent ONNX decoder differs from reference")


if __name__ == "__main__":
    main()
