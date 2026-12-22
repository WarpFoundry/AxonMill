"""Entry point for the unpacked graph builder."""
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    host = root.parents[1]/"bin/muxrt"
    if len(sys.argv) < 3 or sys.argv[1] != "--muxrt" or Path(sys.argv[2]).resolve(strict=True) != host.resolve(strict=True):
        raise SystemExit("expected --muxrt pointing to the paired native runtime")
    del sys.argv[1:3]
    if sys.argv[1:2] == ["--measure-widths"]:
        from graph.widths import main as widths
        return widths(sys.argv[2:], host=host)
    if sys.argv[1:2] == ["--measure"]:
        from graph.measure import main as measure
        return measure(sys.argv[2:], host=host)
    if sys.argv[1:2] in (["--route"], ["--select"]):
        # Bind policies to the same installation that invoked this builder.
        if sys.argv[1] == "--route":
            from graph.routes import main as deploy
            return deploy(sys.argv[2:], host=host)
        from graph.batch import main as select
        return select(sys.argv[2:], host=host)
    else:
        from graph.cli import main as build
        build(root.parent/"muxrt-graph/worker")


if __name__ == "__main__":
    main()
