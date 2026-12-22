"""Explicit offline bindings for pure, shape-preserving BF16 matrix calls."""
import hashlib

from .libraries import hashes


class Bindings:
    def __init__(self, path, offer):
        self.path = path
        self.revision = path.stat()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        multi = isinstance(offer, dict) and offer.get("schema") == "matrix-bindings-v2"
        fields = {"schema", "source_sha256", "library_sha256", "calls"}
        if multi:
            fields.add("extra_library_sha256")
        if (not isinstance(offer, dict) or set(offer) != fields
                or (not multi and offer["schema"] != "matrix-bindings-v1") or offer["source_sha256"] != digest
                or not isinstance(offer["calls"], list) or not offer["calls"]):
            raise ValueError("invalid native bindings or source identity")
        count = len(hashes(offer))
        if multi and count < 2:
            raise ValueError("expected multiple library identities")
        self.rules = {}
        self.used = set()
        self.libraries = {}
        fields = {"domain", "name", "version", "arguments", "operation", "contract"}
        if multi:
            fields.add("slot")
        for entry in offer["calls"]:
            if (not isinstance(entry, dict) or set(entry) != fields
                    or type(entry.get("slot", 0)) is not int or not 0 <= entry.get("slot", 0) < count
                    or entry["contract"] != "pure-bf16-same-shape"
                    or not all(isinstance(entry[k], str) for k in ("domain", "name", "operation"))):
                raise ValueError("invalid binding contract")
            domain, name, version = entry["domain"], entry["name"], entry["version"]
            args = entry["arguments"]
            if (not name.isidentifier() or not isinstance(args, list) or not 1 <= len(args) <= 16
                    or any(not isinstance(x, str) or not x.isidentifier() for x in args)
                    or len(set(args)) != len(args)):
                raise ValueError("expected unique tensor argument names")
            if path.suffix == ".pt2":
                if (version is not None or not domain.isidentifier()
                        or domain in {"aten", "prim", "prims", "quantized"}):
                    raise ValueError("invalid Torch namespace or version")
                key = f"{domain}.{name}.default"
            else:
                if (not domain or domain.startswith("ai.onnx") or type(version) is not int or version < 1):
                    raise ValueError("invalid ONNX domain or version")
                key = (domain, name)
            if key in self.rules:
                raise ValueError("duplicate binding")
            self.rules[key] = entry

    def declare_torch(self, torch):
        # Only the isolated offline builder needs schemas. Never install kernels.
        for entry in self.rules.values():
            domain, name = entry["domain"], entry["name"]
            if hasattr(getattr(torch.ops, domain), name):
                raise ValueError("cannot override an existing Torch schema")
            if domain not in self.libraries:
                self.libraries[domain] = torch.library.Library(domain, "FRAGMENT")
            args = ", ".join("Tensor "+x for x in entry["arguments"])
            self.libraries[domain].define(f"{name}({args}) -> Tensor")

    def check_onnx(self, model):
        domains = {v.domain: v.version for v in model.opset_import}
        if len(domains) != len(model.opset_import):
            raise ValueError("duplicate ONNX domain")
        for (domain, _), entry in self.rules.items():
            if domains.get(domain) != entry["version"]:
                raise ValueError("ONNX binding version mismatch")
        if any(t.external_data for t in model.graph.initializer):
            raise ValueError("direct bindings require embedded ONNX weights")

    def emit(self, graph, source, key, inputs, refs):
        rule = self.rules.get(key)
        if (not rule or len(inputs) != len(rule["arguments"])
                or any(x not in refs for x in inputs)):
            raise ValueError(f"{source}: unknown native call or arguments")
        self.used.add(key)
        attrs = {"library": rule["slot"]} if rule.get("slot") else {}
        return graph.emit(source, "native", [refs[x] for x in inputs], operation=rule["operation"], **attrs)

    def check_live(self, graph):
        current = self.path.stat()
        if (self.revision.st_ino != current.st_ino or self.revision.st_dev != current.st_dev
                or self.revision.st_ctime_ns != current.st_ctime_ns):
            raise ValueError("source changed during native import")
        if hasattr(graph, "row_range") and any(
                node["op"] == "native" and any(arg in graph.constants for arg in node["args"])
                for node in graph.nodes):
            raise ValueError("dynamic same-shape calls require row-varying inputs")
        if self.used != self.rules.keys() or graph.nodes[0]["op"] != "input" or not any(
                node["op"] == "native" for node in graph.nodes):
            raise ValueError("unused bindings or missing native matrix call")
