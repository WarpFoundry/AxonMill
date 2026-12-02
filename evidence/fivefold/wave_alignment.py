"""Refine a deployed folded model's head on singleton and mixed-length teacher distributions."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from axonmill.package import package_hashes
from axonmill.source import digest
from .calibration_panel import read_training_bank
from .distill_alignment import evaluate, logits
from .exact_bank import load_worker


def packed(records, budget):
    batch = []
    for row in sorted(records, key=lambda r: len(r["input_ids"])):
        if batch and (len(batch) == 32 or (len(batch)+1)*len(row["input_ids"]) > budget):
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


@torch.no_grad()
def hidden(workers, batches, sampled):
    result = {}
    for rows in batches:
        seq = [r["input_ids"] for r in rows]
        n = max(map(len,seq))
        ids = torch.tensor([tokens+[0]*(n-len(tokens)) for tokens in seq],device="cuda")
        outputs = [w.model.base_model(input_ids=ids,use_cache=False).last_hidden_state for w in workers]
        for lane,row in enumerate(rows):
            length = len(seq[lane])
            take = torch.linspace(0,length-1,min(length,256),device=ids.device).long() if sampled else None
            states = [out[lane,:length] for out in outputs]
            result[row["id"]] = tuple((v.index_select(0,take) if sampled else v.clone()) for v in states)
    return result


def train(run, recipe, training, output, epochs):
    if epochs < 1:
        raise ValueError("at least one epoch is required")
    paths = [run/"packages"/recipe,run/"packages/base"]
    students, teachers = (load_worker(p, role) for p,role in zip(paths,("student","teacher"),strict=True))
    workers = (students,teachers)
    teacher_head = teachers.model.get_output_embeddings().weight.detach()
    if not torch.equal(teacher_head,students.model.get_output_embeddings().weight):
        raise ValueError("the teacher and student vocabulary bases differ")
    source = paths[0]/"head_alignment.safetensors"
    previous = load_file(source,device="cuda")
    rng = torch.Generator(device="cpu").manual_seed(81507)
    train_rows, validation, panels, ids = {}, {}, {}, {}
    for bank in ("flat","agent"):
        rows, panels[bank+"-development"] = read_training_bank(training,run,bank)
        fit = [{**row,"input_ids":row["input_ids"][:4096]} for row in rows]
        if not fit or any(len(row["input_ids"]) == 0 for row in fit):
            raise ValueError("empty training input")
        val = run/"fidelity-panels"/f"search-{bank}.jsonl"
        check = list(map(json.loads,val.read_text().splitlines()))
        episodes = lambda seq: {r.get("episode_id") or r["id"] for r in seq}
        if episodes(fit) & episodes(check):
            raise ValueError("training and check sets overlap")
        panels[bank+"-search"] = digest(val)
        ids[bank] = dict(fit=[r["id"] for r in fit],check=[r["id"] for r in check])
        separate = hidden(workers,([r] for r in fit),True)
        together = hidden(workers,packed(fit,3072),True)
        train_rows[bank] = [(separate[r["id"]],together[r["id"]]) for r in fit]
        grouped = hidden(workers,packed(check,3072),False)
        validation[bank] = [(r["id"],*grouped[r["id"]]) for r in check]
    down = previous["down"].clone().requires_grad_()
    up = previous["up"].clone().requires_grad_()
    options = {"deployed":(previous["down"],previous["up"])}
    optim = torch.optim.AdamW([down,up],lr=0.0002,weight_decay=0)
    history = []
    banks = tuple(train_rows)
    if len(train_rows["flat"]) != len(train_rows["agent"]):
        raise ValueError("expected equally sized training banks")
    for epoch in range(1,epochs+1):
        indices = {b:torch.randperm(len(train_rows[b]),generator=rng).tolist() for b in banks}
        losses = []
        for start in range(0,len(indices["flat"]),2):
            pairs = []
            for bank in banks:
                for slot,i in enumerate(indices[bank][start:start+2]):
                    x,y = train_rows[bank][i][(slot+epoch)%2]
                    positions = torch.randint(len(x),(16,),generator=rng).to(x.device)
                    pairs.append((x[positions],y[positions]))
            x,y = (torch.cat(ts) for ts in zip(*pairs,strict=True))
            with torch.no_grad():
                target = logits(y,teacher_head)
            pred = logits(x,teacher_head,(down,up))
            loss = (target.exp()*(target-pred)).sum()/len(x)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        history.append(torch.stack(losses).mean().item())
        if epoch in (1,4,8,epochs):
            options[f"epoch{epoch}"] = (down.detach().clone(),up.detach().clone())
        print("epoch",epoch,history[-1],flush=True)
    scores = evaluate(validation, teacher_head, options)
    means = {b:{tag:mean(r["kl"] for r in records) for tag,records in groups.items()}
             for b,groups in scores.items()}
    best = min((tag for tag in options if means["flat"][tag] <= means["flat"]["deployed"] + .01),
               key=lambda tag: (max(means[b][tag] for b in banks),sum(means[b][tag] for b in banks)))
    output.mkdir(parents=True,exist_ok=True)
    with safe_open(source,framework="pt") as f:
        meta=f.metadata()
    meta["fit_recipe"] = recipe
    meta["development_panels"] = json.dumps(panels,sort_keys=True)
    a,b = options[best]
    checkpoint = output/"selected.safetensors"
    save_file(dict(down=a.cpu().contiguous(),up=b.cpu().contiguous()),checkpoint,metadata=meta)
    return dict(packages={role:package_hashes(p) for role,p in zip(("student","teacher"),paths,strict=True)},
                initial=digest(source), panels=panels, ids=ids, seed=81507, training_max_tokens=4096,
                wave_token_budget=3072, sampled_positions=256, learning_rate=.0002, losses=history,
                check_method="full vocabulary, every position of the search banks in right-padded waves",
                scores=scores, means=means, selected=best, selected_sha256=digest(checkpoint))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("recipe")
    for key in ("training","output","report"):
        p.add_argument(key,type=Path)
    p.add_argument("--epochs",type=int,default=12)
    a=p.parse_args()
    data=train(a.run,a.recipe,a.training,a.output,a.epochs)
    a.report.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(data["means"],data["selected"],flush=True)
