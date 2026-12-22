"""Canonical operator slots for the graph package, independent of source format."""
import hashlib


def filenames(graph):
    slots = set()
    for node in graph["nodes"]:
        if "library" in node and (node["op"] != "native" or type(node["library"]) is not int
                                  or not 1 <= node["library"] < 16):
            raise ValueError("invalid operator library slot")
        if node["op"] == "native":
            slots.add(node.get("library", 0))
    if slots != set(range(len(slots))):
        raise ValueError("non-contiguous operator library slots")
    return ["graph_ops.so" if not i else f"graph_ops_{i}.so" for i in range(len(slots))]


def check_slots(package, expected):
    if {p.name for p in package.glob("graph_ops*.so")} != set(expected):
        raise ValueError("operator library slots differ from graph")


def identities(package, graph):
    result = []
    names = filenames(graph)
    check_slots(package, names)
    for name in names:
        path = package/name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected packaged {name}")
        with path.open("rb") as stream:
            result.append(hashlib.file_digest(stream, "sha256").hexdigest())
    return result


def hashes(record):
    extra = record.get("extra_library_sha256", [])
    if not isinstance(extra, list) or len(extra) > 15:
        raise ValueError("invalid library list")
    values = [record.get("library_sha256"), *extra]
    if any(not isinstance(x, str) or len(x) != 64 for x in values) or len(set(values)) != len(values):
        raise ValueError("invalid or duplicate library identity")
    return values
