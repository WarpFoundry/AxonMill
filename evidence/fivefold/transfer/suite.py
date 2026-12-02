"""Accept a transfer pilot through a real MuxRT instance for each recipe, serially."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .export import export
from .service import measure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "native", "output"):
        cli.add_argument(arg, type=Path)
    for arg in ("muxrt", "worker", "cache"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--driver", type=Path, help="Resident Rust SDK benchmark client")
    cli.add_argument("--peak", type=int, required=True, help="Fixed grant in MiB")
    cli.add_argument(
        "--outside", type=int, default=1536, help="Headroom within that grant in MiB"
    )
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="axonmill-transfer-stage-") as stage:
        for role in ("base", "rotary", "folded"):
            package = Path(stage) / role
            export(args.work, args.native, role, package, True, args.peak)
            measure(
                args.muxrt.resolve(),
                args.worker,
                args.cache,
                package,
                args.work,
                args.output / role,
                args.outside,
                args.driver,
                args.output / "base/support.json" if role != "base" else None,
                True,
            )


if __name__ == "__main__":
    main()
