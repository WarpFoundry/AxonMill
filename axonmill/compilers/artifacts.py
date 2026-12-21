"""File identities shared by native builds, qualification and offline replay."""
import hashlib
import os
import stat


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class WeightDigests:
    """Read hard-linked weights once within one immutable inspection pass."""

    def __init__(self):
        self.files = {}

    def __call__(self, path):
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("expected regular weights")
            key = info.st_dev, info.st_ino
            stamp = info.st_size, info.st_mtime_ns, info.st_ctime_ns
            if key not in self.files:
                self.files[key] = stamp, hashlib.file_digest(stream, "sha256").hexdigest()
            saved, digest = self.files[key]
            current = path.stat()
            if (stamp != saved or not os.path.samestat(info, current)
                    or stamp != (current.st_size, current.st_mtime_ns, current.st_ctime_ns)):
                raise ValueError("weights changed during verification")
            return digest


def library_files(record):
    """Canonical package file order. Control and alternative may share a prefix."""
    identities = [] if record.get("library_sha256") is None else [record["library_sha256"]]
    extra = record.get("extra_library_sha256", [])
    if not isinstance(extra, list) or len(extra) > 15 or (extra and not identities):
        raise ValueError("invalid operator library list")
    identities.extend(extra)
    if any(not isinstance(x, str) or len(x) != 64 for x in identities) or len(set(identities)) != len(identities):
        raise ValueError("invalid or duplicate operator library")
    return {("graph_ops.so" if i == 0 else f"graph_ops_{i}.so"): value
            for i, value in enumerate(identities)}


def check_libraries(package, record):
    files = library_files(record)
    if ({p.name for p in package.glob("graph_ops*.so")} != set(files)
            or any((package/name).is_symlink() or not (package/name).is_file()
                   or sha(package/name) != expected for name, expected in files.items())):
        raise ValueError("unexpected measured artifact library")
    return files
