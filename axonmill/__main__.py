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
    if args and args[0] in _EXPERIMENTS:
        from .experiments import main as experiments
        return experiments()
    # Deployment and verification hash argv[0]. A source wrapper or a single
    # Python module would leave changes in the planner outside that identity.
    with tempfile.TemporaryDirectory(prefix="axonmill-") as directory:
        tool = Path(directory) / "axonmill"
        build(tool)
        return subprocess.call([sys.executable, "-I", "-S", "-B", tool, *args])


if __name__ == "__main__":
    sys.exit(main())
