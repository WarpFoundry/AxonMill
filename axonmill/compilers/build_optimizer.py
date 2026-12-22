"""Build one deterministic Linux executable with only the offline replay dependencies."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

DENOISER_MODULES = ("mixed_commands", "check_mixed_graphs", "channel_view", "denoiser_plan", "implicit_conv")
DECODER_MODULES = ("check_panel", "check_weights", "text_assets", "decoder_attention", "decoder_graph", "forward_graph", "export_decoder", "delta_scan", "standard_onnx",
           "decoder_pair", "restore_decoder", "runtime_bundle", "artifacts", "competition", "compete_plans", "compete_streams", "compete_decoder", "burst_metrics", "select_regions",
           "check_decoder", "external", "feedback",
           "graph_profile", "phase_memory", "placement", "portable", "prefix", "prefix_memory", "select_batch", "select_placement", "stream_screen", "strategies",
           "choice_quality", "decoder_suite", "promotion", "qualify_decoder", "select_prefill")


def build(output, *, decoder_only=False):
    root = Path(__file__).resolve().parent
    payload = BytesIO()
    payload.write(b"#!/usr/bin/env -S python3 -I -S -B\n")
    with ZipFile(payload, "a") as archive:
        def add(name, data):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)

        entry = "from axonmill.compilers.portable import main\n"
        if decoder_only:
            entry += "main()\n"
        else:
            entry += "from axonmill.compilers.mixed_commands import register\nmain(register_extra=register)\n"
        add("__main__.py", entry)
        add("axonmill/__init__.py", "")
        add("axonmill/compilers/__init__.py", "")
        modules = DECODER_MODULES if decoder_only else DECODER_MODULES + DENOISER_MODULES
        for module in modules:
            add(f"axonmill/compilers/{module}.py", (root/(module+".py")).read_bytes())
    with output.open("xb") as stream:
        stream.write(payload.getbuffer())
    output.chmod(output.stat().st_mode | 0o100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--decoder-only", action="store_true", help="omit denoiser planning and mixed-service commands")
    args = parser.parse_args()
    build(args.output, decoder_only=args.decoder_only)
