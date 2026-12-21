"""Build one deterministic Linux executable with only the offline replay dependencies."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

MODULES = ("check_weights", "text_assets", "decoder_attention", "decoder_graph", "forward_graph", "export_decoder", "standard_onnx",
           "decoder_pair", "runtime_bundle", "artifacts", "competition", "compete_plans", "compete_streams", "compete_decoder", "burst_metrics", "select_regions",
           "channel_view", "check_mixed_graphs", "denoiser_plan", "external", "feedback", "implicit_conv",
           "graph_profile", "phase_memory", "placement", "portable", "prefix", "prefix_memory", "select_batch", "strategies",
           "choice_quality", "decoder_suite", "promotion", "qualify_decoder", "select_prefill")


def build(output):
    root = Path(__file__).resolve().parent
    payload = BytesIO()
    payload.write(b"#!/usr/bin/env -S python3 -I -S -B\n")
    with ZipFile(payload, "a") as archive:
        def add(name, data):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)

        add("__main__.py", "from axonmill.compilers.portable import main\nmain()\n")
        add("axonmill/__init__.py", "")
        add("axonmill/compilers/__init__.py", "")
        for module in MODULES:
            add(f"axonmill/compilers/{module}.py", (root/(module+".py")).read_bytes())
    with output.open("xb") as stream:
        stream.write(payload.getbuffer())
    output.chmod(output.stat().st_mode | 0o100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
