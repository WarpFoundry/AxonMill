"""Run one offline checkpoint audit in a fresh Linux process."""
import argparse
import json
from pathlib import Path
import resource
import tracemalloc

from axonmill.compilers.check_weights import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    # Exclude framework imports from Python tracing. RSS covers the whole process.
    import torch
    import safetensors

    tracemalloc.start()
    report = verify(args.source, args.package)
    peak = tracemalloc.get_traced_memory()[1]
    print(json.dumps(dict(model=args.source.name, report=report, peak_python_bytes=peak,
                          max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


if __name__ == "__main__":
    main()
