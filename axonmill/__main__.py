import argparse
from pathlib import Path
from .source import acquire


def main():
    parser = argparse.ArgumentParser(prog="axonmill")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("acquire")
    p.add_argument("weights", type=Path)
    p.add_argument("--hub", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "acquire":
        acquire(args.weights, args.hub, args.revision, args.output)


if __name__ == "__main__":
    main()
