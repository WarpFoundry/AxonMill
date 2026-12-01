"""Build the pairs from the same pinned Bonsai snapshot and benchmark through MuxRT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

from transformers import AutoTokenizer
import transformers

from axonmill.measure import endpoints, exchange
from axonmill.package import emit
from axonmill.panels import emit_panel
from axonmill.fidelity import prepare
from axonmill.portable_speed import render

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
for name in ("snapshot", "kernel", "work"):
    parser.add_argument(name, type=Path)
parser.add_argument("--reference-dtype", choices=("float16", "bfloat16"), default="float16")
parser.add_argument("--timed-repeats", type=int, default=2)
args = parser.parse_args()
if args.timed_repeats < 1:
    parser.error("--timed-repeats must be positive")
work = args.work.resolve()
work.mkdir(parents=True, exist_ok=False)
source = work / "source"
source.mkdir()
checkpoint = source / "checkpoint"
checkpoint.mkdir()
for file in args.snapshot.iterdir():
    if file.is_file():
        os.link(file, checkpoint / file.name)
shutil.copyfile(here / "architecture.py", source / "architecture.py")
sha = hashlib.sha256((source / "architecture.py").read_bytes()).hexdigest()
(source / "source.json").write_text(json.dumps(dict(
    architecture="StudyModel", module="transformers.models.qwen3.modeling_bonsai_study",
    source_sha256=sha, transformers=transformers.__version__,
)))
packages = []
for name in ("dense", "packed"):
    (source / "study.json").write_text(json.dumps(dict(packed=name == "packed", reference_dtype=args.reference_dtype)))
    if name == "packed":
        shutil.copyfile(args.kernel, source / "decode.so")
    out = work / name
    emit(source, out, name, [], context=8192, max_batch=4, attention="auto",
         budgets=dict(resident_mib={"$device": 4800, "cpu:0": 5600},
                      work_mib={"$device": 1250}, session_mib={"$device": 256}))
    # emit hardlinks immutable source files. Remove the staging setting before the next iteration.
    (source / "study.json").unlink()
    shutil.copyfile(here.parent / "gdn-decode-study/cached_worker.py", out / "cached_worker.py")
    manifest = out / "muxrt_model.json"
    spec = json.loads(manifest.read_text())
    spec["files"].append("cached_worker.py")
    spec["entrypoint"] = "cached_worker:build"
    manifest.write_text(json.dumps(spec))
    packages.append(out)
panels = work / "panels"
panels.mkdir()
rendered = render(checkpoint, panels)
emit_panel(Path(os.environ["RSI_ROOT"]), panels, batches=[1, 4], rendered=rendered)
tok = AutoTokenizer.from_pretrained(checkpoint)
result = dict(model="prism-ml/Ternary-Bonsai-1.7B-mlx-2bit", revision=args.snapshot.name,
              reference_dtype=args.reference_dtype, timed_repeats=args.timed_repeats,
              kernel_commit="43f31f400c66dd44ce52a044119db77c271fed06", chat={}, speed=[], quality=[])
with endpoints(os.environ["MUXRT_BIN"], packages, os.environ["WORKER_PYTHON"],
               work / "cache", work, 1152, native=True,
               worker_env={"AXON_STUDY_TRANSFER": str(work)}) as sock:
    def call(name, task, payload):
        return exchange(sock, dict(model=name, id=uuid.uuid4().hex, task=task, input=payload))["ok"]

    for question, answer in [
        ("Give only the number. What is 23 + 19?", "42"),
        ("What is the capital of France? Give just the city.", "Paris"),
        ("请只用中文写出水的化学式。", "H2O"),
    ]:
        msg = [dict(role="user", content=question)]
        result["chat"][question] = {}
        for name in ("dense", "packed"):
            output = call(name, "chat", dict(messages=msg, max_tokens=48, chat_template_kwargs={"enable_thinking": False}))
            result["chat"][question][name] = output["text"]
        ids = tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
        labels = tok.encode(answer, add_special_tokens=False)
        payload = dict(input_ids=ids + labels, target_token_span=[len(ids),len(ids)+len(labels)])
        call("dense","rsi-score",dict(payload,side="base"))
        result["quality"].append(call("packed","rsi-score",dict(payload,side="graph")))
    for panel in ("short","long"):
        rows = [json.loads(line) for line in (panels/f"search-{panel}.jsonl").read_text().splitlines()]
        result.setdefault("sample_ids", {})[panel] = [r["id"] for r in rows]
        for batch in (1,4):
            for repeat in range(1 + args.timed_repeats):
                totals = {n: dict(prefill_s=0, decode_s=0) for n in ("dense","packed")}
                equal = count = 0
                for start in range(0,len(rows),batch):
                    inputs = [r["input_ids"] for r in rows[start:start+batch]]
                    outputs = {}
                    for name in (("packed","dense") if repeat % 2 else ("dense","packed")):
                        outputs[name] = call(name, "rsi-generate", dict(input_ids=inputs, output_tokens=17))
                        for phase in totals[name]:
                            totals[name][phase] += outputs[name][phase]
                    for a,b in zip(outputs["dense"]["token_ids"],outputs["packed"]["token_ids"]):
                        equal += sum(x==y for x,y in zip(a,b))
                        count += len(a)
                row = dict(panel=panel,batch=batch,repeat=repeat,warmup=repeat==0,
                           input_tokens=sum(len(r["input_ids"]) for r in rows),decode_tokens=len(rows)*16,
                           equal_generated_tokens=equal,generated_tokens=count,times=totals)
                result["speed"].append(row)
                print(panel,batch,repeat,totals,flush=True)
    banks = prepare(Path(os.environ["RSI_ROOT"]), checkpoint, work / "fidelity")
    result["cached_fidelity"] = []
    for bank, data in banks["search"].items():
        for line in data.read_text().splitlines():
            row = json.loads(line)
            start, end = row["target_token_span"]
            end = min(end, start + 8)
            payload = dict(input_ids=row["input_ids"][:end], target_token_span=[start, end])
            call("dense", "rsi-score", dict(payload, side="base"))
            values = call("packed", "rsi-score", dict(payload, side="candidate"))
            result["cached_fidelity"].append(dict(id=row["id"], bank=bank, **values))
    (work/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
