"""Match a decoder chain from the checked spatial graph, walking back from RGB."""
import json
import numpy as np

if __package__:
    from .spatial import SpatialGraph, Ref, check, import_spatial
else:
    from spatial import SpatialGraph, Ref, check, import_spatial


class Decoder(SpatialGraph):
    shapes = {"latent": (1, 4, 64, 64)}
    output_shape = (1, 3, 512, 512)
    dtype = np.float16
    attention_width = 512

    weights = "vae/diffusion_pytorch_model.fp16.safetensors"
    prefixes = ("post_quant_conv.", "decoder.")

    def finish(self, output):
        check(isinstance(output, Ref) and output.rank == 4, "expected spatial decoder output")
        visited = set()

        def consume(i, op, name=None, kernel=None):
            node = self.nodes[i]
            check(i not in visited and node["op"] == op, f"expected independent {op} at {i}")
            if name is not None:
                check(node.get("name") == name, f"expected {name} at {i}")
            if kernel is not None:
                check(node["kernel"] == kernel and node["stride"] == 1, "unsupported VAE projection")
            visited.add(i)
            return node["inputs"]

        def normalized(i, name):
            norm, = consume(i, "silu")
            x, = consume(norm, "norm", name)
            return x

        def projection(i, name, kernel):
            x, = consume(i, "project", name, kernel)
            return x

        i = projection(output.index, "decoder.conv_out", 3)
        i = normalized(i, "decoder.conv_norm_out")
        blocks = [dict(op="rgb")]
        while i:
            node = self.nodes[i]
            if node["op"] == "project":
                name = node["name"]
                i = projection(i, name, 1 if name == "post_quant_conv" else 3)
                if self.nodes[i]["op"] == "nearest":
                    i, = consume(i, "nearest")
                    blocks.append(dict(op="upsample", name=name))
                else:
                    check(name in ("post_quant_conv", "decoder.conv_in"), "unexpected input projection")
                    blocks.append(dict(op="conv", name=name))
                continue
            skip, branch = consume(i, "add")
            end = self.nodes[branch]
            check(end["op"] == "project", "expected residual projection")
            if end["name"].endswith(".to_out.0"):
                name = end["name"].removesuffix(".to_out.0")
                att = projection(branch, name+".to_out.0", 0)
                qkv = consume(att, "attention")
                check(len(qkv) == 3, "expected three attention inputs")
                sources = {projection(j, name+".to_"+key, 0) for j, key in zip(qkv, "qkv")}
                check(len(sources) == 1, "mismatched attention inputs")
                i, = consume(sources.pop(), "norm", name+".group_norm")
                blocks.append(dict(op="attention", name=name))
            else:
                name = end["name"].removesuffix(".conv2")
                i = normalized(projection(branch, name+".conv2", 3), name+".norm2")
                i = normalized(projection(i, name+".conv1", 3), name+".norm1")
                if skip != i:
                    skip = projection(skip, name+".conv_shortcut", 1)
                blocks.append(dict(op="residual", name=name, channels=end["channels"]))
            check(skip == i, "decoder residual edge mismatch")
        check(len(visited) == len(self.nodes)-1 and self.used == self.params,
              "unreachable nodes or missing decoder parameters")
        return list(reversed(blocks))


def build(source, checkpoint, template, plan=None):
    if plan is not None:
        raise ValueError("VAE implementation plans are unsupported")
    profile = json.loads(template.read_bytes())
    blocks = import_spatial(source, checkpoint, Decoder)
    profile["vae"] = dict(version=1, blocks=blocks)
    return json.dumps(profile, indent=2)+"\n"
