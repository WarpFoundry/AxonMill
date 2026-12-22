"""Full builder only. Validate a denoiser deployment against its measured policy."""
import json

from .batch import digest, sha


def inspect_denoiser(folder, *, requested=None):
    package = folder/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    target = manifest["targets"]["cuda"]
    config = json.loads((package/"plugin.json").read_bytes())
    width = config.pop("batch_size", 1)
    sessions = target["max_sessions"]
    memory = target["session_mib"]["$device"]
    if (any(type(v) is not int for v in (width, sessions, memory))
            or not 1 <= width <= min(sessions, 8) or sessions > 64 or memory < 1):
        raise ValueError("invalid diffusion session policy")
    if requested is not None and width != requested:
        return width, None
    if (target.pop("step_batch", {}) != ({"diffuse": width} if width > 1 else {})
            or target.pop("open_batch", []) != (["diffuse"] if width > 1 else [])
            or target["native_worker"] != "worker"):
        raise ValueError("inconsistent batch policy")
    inputs = [json.loads((package/name).read_bytes()) for name in ("config.json", "scheduler_config.json")]
    deployment = json.loads((folder/"deploy.json").read_bytes())
    if deployment != dict(models=[dict(device="gpu", path="package", prewarm=False)]):
        raise ValueError("unexpected deployment")
    return width, dict(max_sessions=sessions,
                       session_mib=memory, worker_sha256=sha(package/"worker"),
                       graph_sha256=digest([manifest, config, inputs]),
                       weights_sha256=sha(package/"diffusion_pytorch_model.safetensors"))
