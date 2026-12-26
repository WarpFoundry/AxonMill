"""Run the same offline optimizer from a checkout and from a distribution."""
from pathlib import Path
import subprocess
import sys
import tempfile

from .compilers.build_optimizer import build


# Preserve existing experiment scripts without importing their dependencies
# or registering their commands in the graph optimizer.
_EXPERIMENTS = frozenset((
    "catalog", "catalog-export", "history", "release", "run", "family-plan",
    "acquire", "optimize", "report", "status", "kernel-study",
))


def main():
    args = sys.argv[1:]
    if args == ["--version"]:
        from importlib.metadata import version, PackageNotFoundError
        try:
            release = version("axonmill")
        except PackageNotFoundError:
            import tomllib
            with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as f:
                release = tomllib.load(f)["project"]["version"]
        print(f"AxonMill {release}")
        return 0
    if args and args[0] in ("hybrid-bundle", "hybrid-export", "hybrid-plan", "hybrid-screen", "native-profiles"):
        from importlib import import_module
        try:
            tool = import_module(".compilers." + args[0].replace("-", "_"), __package__)
        except ModuleNotFoundError as exc:
            print(f"Missing {exc.name}. Install AxonMill with the [graph] extra.", file=sys.stderr)
            return 2
        return tool.main(args[1:], prog=f"axonmill {args[0]}")
    if args and args[0] in _EXPERIMENTS:
        from .experiments import main as experiments
        return experiments()
    # Keep mixed-workload commands compatible. A full archive can also be
    # requested for replaying receipts produced with that planner identity.
    full = args[:1] == ["--full"]
    if full:
        args = args[1:]
    decoder_only = not full and args[:1] not in (["denoiser-v1"], ["verify-v1"])
    # Deployment and verification hash argv[0]. A source wrapper or a single
    # Python module would leave changes in the planner outside that identity.
    with tempfile.TemporaryDirectory(prefix="axonmill-") as directory:
        tool = Path(directory) / "axonmill"
        build(tool, decoder_only=decoder_only)
        return subprocess.call([sys.executable, "-I", "-S", "-B", tool, *args])


if __name__ == "__main__":
    sys.exit(main())
