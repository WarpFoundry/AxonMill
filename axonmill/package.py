"""Emit a relocatable MuxRT release. Large immutable inputs may share filesystem blocks."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from .source import link

HERE = Path(__file__).parent


def emit(source, output, name, recipe, context=4096):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)/"package"
        shutil.copytree(source, root, copy_function=link)
        shutil.copyfile(HERE/"runtime/model.py",root/"model.py")
        bindings = []
        for stage in recipe:
            from .plugins import resolve
            bindings.extend(resolve(stage["plugin"])(root,stage))
        (root/"recipe.json").write_text(json.dumps({"stages":recipe,"bindings":bindings},indent=2))
        files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
        manifest = dict(abi=1, model=name, entrypoint="model:build", files=files, tasks=["chat","rsi-score","rsi-generate"],
                        targets={"cuda":dict(context=context,max_sessions=1,requires=["cuda"],
                            resident_mib={"$device":3072,"cpu:0":4096},work_mib={"$device":1792},
                            session_mib={"$device":256},worker_timeout_ms=180000)})
        (root/"muxrt_model.json").write_text(json.dumps(manifest,indent=2)+"\n")
        root.rename(output)
