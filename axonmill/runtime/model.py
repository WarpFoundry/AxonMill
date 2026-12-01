"""MuxRT ABI 1 model worker used for inference and RSI measurements."""
import hashlib
import importlib
import importlib.util
import json
import sys
import time
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer
from tokenizers import Tokenizer


def fingerprint(data, sort=False):
    return hashlib.sha256(json.dumps(data, sort_keys=sort, separators=(",", ":")).encode()).hexdigest()


def load_class(root, source):
    if transformers.__version__ != source["transformers"]:
        raise RuntimeError(f"package needs transformers {source['transformers']}, found {transformers.__version__}")
    name = source["module"]
    importlib.import_module(name.rpartition(".")[0])
    spec = importlib.util.spec_from_file_location(name, root / "architecture.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return getattr(module, source["architecture"])


class Worker:
    def __init__(self, context):
        root = context["root"]
        source = json.loads((root / "source.json").read_text())
        cls = load_class(root, source)
        self.model = cls.from_pretrained(root / "checkpoint", local_files_only=True, dtype="auto",
                                         attn_implementation="eager").eval().to("cuda")
        self.tokenizer = AutoTokenizer.from_pretrained(root / "checkpoint", local_files_only=True)
        token_file = root / "checkpoint/tokenizer.json"
        tokens = Tokenizer.from_file(str(token_file)).get_vocab() if token_file.exists() else self.tokenizer.get_vocab()
        active = self.tokenizer.get_vocab()
        if any(active.get(word) != index for word, index in tokens.items()):
            raise ValueError("runtime tokenizer changed a published token ID")
        self.vocab = fingerprint(tokens, sort=True)
        self.context = context["plan"]["context"]
        self.recipe = json.loads((root / "recipe.json").read_text())
        self.load_report = {"source_sha256": source["source_sha256"], "transforms": []}
        for step in self.recipe.get("bindings", []):
            plugin = importlib.import_module("." + step["module"], __package__)
            self.load_report["transforms"].append(plugin.bind(self.model, root, step))

    def fixed_warmup(self, plan):
        # Compiler warmup also happens in RSI's separate, untimed generation wave.
        state = self.open("rsi-generate", {"input_ids": [[1, 2]], "output_tokens": 2})
        while "output" not in self.step(state):
            pass
        return {"tokens": 2}

    def open(self, task, data):
        if task == "rsi-score":
            if len(data["input_ids"]) > self.context:
                raise ValueError("quality input exceeds context")
            return SimpleNamespace(task=task, data=data)
        chat = task == "chat"
        if chat:
            encoded = self.tokenizer.apply_chat_template(data["messages"], tools=data.get("tools"),
                add_generation_prompt=True, tokenize=True, return_dict=True, **data.get("chat_template_kwargs", {}))
            rows, limit = [encoded["input_ids"]], data.get("max_tokens", 32)
        else:
            rows, limit = data["input_ids"], data["output_tokens"]
        if len(rows) != 1 or not rows[0] or limit < 1 or len(rows[0])+limit > self.context:
            raise ValueError("expected one nonempty prompt and a generation within the declared context")
        ids = torch.tensor(rows, device="cuda")
        return SimpleNamespace(task=task, ids=ids, length=len(rows[0]), limit=limit, cache=None,
                               generated=[], prefill=0.0, decode=0.0)

    @torch.inference_mode()
    def score(self, data):
        ids, (start, end), k = data["input_ids"], data["logits_span"], data["k"]
        if not 0 <= start < end <= len(ids):
            raise ValueError("invalid scoring span")
        forced = data.get("token_ids_by_position")
        logits = self.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0]
        width = logits.shape[-1]
        rows = []
        for begin in range(start, end, 16):
            stop = min(begin+16,end)
            block = logits[begin:stop].float()
            index = (block.topk(k).indices if forced is None else
                     torch.tensor(forced[begin-start:stop-start],device="cuda"))
            selected = block.gather(-1,index)
            argmax = block.argmax(-1).tolist()
            labels = ids[begin+1:stop+1]
            observed = block[:len(labels)].gather(-1,torch.tensor(labels,device="cuda",dtype=torch.long)[:,None]).flatten()
            tail = block.scatter(-1,index,-torch.inf).logsumexp(-1)
            norm = torch.cat((selected,tail[:,None]),-1).logsumexp(-1)
            gold = (observed-norm[:len(labels)]).tolist()
            for j,(tokens,values,remaining) in enumerate(zip(index.tolist(),(selected-norm[:,None]).tolist(),(tail-norm).tolist())):
                rows.append(dict(ids=tokens,logp=values,tail_logp=remaining,
                                 gold_logp=gold[j] if j<len(gold) else None,argmax=argmax[j]))
        return dict(vocab_sha256=self.vocab,vocab_size=width,input_sha256=fingerprint(ids),
                    logits_span=[start,end],rows=rows)

    @torch.inference_mode()
    def step(self, state):
        if state.task == "rsi-score":
            return {"phase":"score","output":self.score(state.data)}
        prefill = not state.generated
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = self.model(input_ids=state.ids,past_key_values=state.cache,use_cache=True,logits_to_keep=1)
        state.cache = out.past_key_values
        state.ids = out.logits[:,-1].argmax(-1,keepdim=True)
        token = state.ids.item()
        elapsed = time.perf_counter()-start
        state.generated.append(token)
        if prefill:
            state.prefill = elapsed
        else:
            state.decode += elapsed
        report = {"phase":"prefill" if prefill else "decode","work":{"unit":"tokens","count":state.length if prefill else 1}}
        if len(state.generated)==state.limit or (state.task=="chat" and token==self.tokenizer.eos_token_id):
            if state.task=="chat":
                report["output"]=dict(token_ids=state.generated,text=self.tokenizer.decode(state.generated,skip_special_tokens=True))
            else:
                report["output"]=dict(input_tokens=[state.length],output_tokens=[len(state.generated)],
                                      prefill_s=state.prefill,decode_s=state.decode,cached_input_tokens=[0],
                                      vocab_sha256=self.vocab,token_ids=state.generated)
        return report


def build(context):
    return Worker(context)
