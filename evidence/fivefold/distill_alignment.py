"""Fit a prefill output correction against full teacher probabilities on search episodes."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from axonmill.package import package_hashes
from axonmill.source import digest
from .calibration_panel import read_training_bank
from .exact_bank import load_worker
from .head_alignment import transforms


@torch.no_grad()
def collect(run, workers, extra=None, batched=False):
    fit, check, ids, fingerprints = {}, {}, {}, {}
    for bank in ("flat", "agent"):
        panel = run / "fidelity-panels" / f"search-{bank}.jsonl"
        records = list(map(json.loads, panel.read_text().splitlines()))
        episodes = [r.get("episode_id") or r["id"] for r in records]
        if len(set(episodes)) != len(records) or len(records) < 25:
            raise ValueError("expected independent calibration and check episodes")
        fingerprints[bank] = digest(panel)
        fit[bank], check[bank], ids[bank] = [], [], {"fit": [], "check": []}
        if extra:
            training, fingerprints[bank + "_additional"] = read_training_bank(extra, run, bank)
            records.extend(training)
        for i, row in enumerate(records):
            tokens = torch.tensor([row["input_ids"][:2048]], device="cuda")
            x, y = (w.model.base_model(input_ids=tokens, use_cache=False).last_hidden_state[0].detach()
                    for w in workers)
            # Keep the original twelve evaluation episodes fixed for direct comparison.
            if 12 <= i < 24:
                check[bank].append((row["id"], x, y))
                ids[bank]["check"].append(row["id"])
            else:
                indices = torch.linspace(0, len(x)-1, min(192, len(x)), device=x.device).long()
                fit[bank].append((x[indices], y[indices]))
                ids[bank]["fit"].append(row["id"])
        if batched:
            # Exercise the serving route on fresh disjoint four-lane contexts. Each
            # group contributes terminal states from several lengths of one episode.
            windows = [r for r in training if len(r["input_ids"]) >= 320]
            ids[bank]["batched_fit"] = []
            for start in range(0, len(windows) - 3, 4):
                group = windows[start:start + 4]
                observations = [[], []]
                for width in range(256, 321, 8):
                    payload = dict(input_ids=[r["input_ids"][:width - pad] for r, pad in
                                             zip(group, (0, 7, 13, 11), strict=True)], output_tokens=1)
                    for worker, samples in zip(workers, observations, strict=True):
                        state = worker.open("rsi-generate", payload)
                        def save_head_input(module, args):
                            samples.append(args[0][:, -1].detach().clone())
                        hook = worker.model.get_output_embeddings().register_forward_pre_hook(save_head_input)
                        try:
                            worker.model(input_ids=state.ids, attention_mask=state.mask, use_cache=True,
                                         **worker.last_logits)
                        finally:
                            hook.remove()
                fit[bank].append(tuple(torch.cat(values) for values in observations))
                ids[bank]["batched_fit"].append([r["id"] for r in group])
            if not ids[bank]["batched_fit"]:
                raise ValueError("insufficient long disjoint episodes for batched calibration")
    return fit, check, ids, fingerprints


def logits(hidden, weight, factors=None):
    if factors is not None:
        down, up = factors
        x = hidden.float()
        hidden = (x + (x @ down) @ up).to(hidden.dtype)
    return F.linear(hidden, weight).float().log_softmax(-1)


@torch.no_grad()
def evaluate(check, weight, options):
    result = {}
    for bank, rows in check.items():
        result[bank] = {}
        for key, factors in options.items():
            scores = []
            for uid, xs, ys in rows:
                total = 0.
                for x, y in zip(xs.split(64), ys.split(64), strict=True):
                    lp = logits(y, weight)
                    lq = logits(x, weight, factors)
                    total += (lp.exp() * (lp - lq)).sum(dtype=torch.float64).item()
                scores.append(dict(id=uid, positions=len(xs), kl=total/len(xs)))
            result[bank][key] = scores
    return result


def measure(run, recipe, calibration, epochs, export, extra=None, batched=False):
    if batched and extra is None:
        raise ValueError("batched calibration requires a disjoint training panel")
    torch.manual_seed(3721)
    rng = torch.Generator(device="cpu").manual_seed(3721)
    packages = [run / "packages" / name for name in (recipe, "base")]
    workers = [load_worker(path, "distill") for path in packages]
    weight = workers[1].model.get_output_embeddings().weight.detach()
    if not torch.equal(workers[0].model.get_output_embeddings().weight, weight):
        raise ValueError("the BF16 vocabulary basis differs")
    installed = packages[0] / "head_alignment.safetensors"
    if installed.is_file():
        if digest(calibration) != digest(installed):
            raise ValueError("the reference correction differs from the model under test")
    else:
        with safe_open(calibration, framework="pt") as source:
            if json.loads(source.metadata()["parent"]) != package_hashes(packages[0]):
                raise ValueError("reference correction was fitted to a different parent package")
    initial = load_file(calibration, device="cuda")
    fit, check, ids, panels = collect(run, workers, extra, batched)
    # Equalize bank contribution to the starting ridge when panel sizes differ.
    pairs = [pair for rows in fit.values() for pair in rows]
    weights = [1 / (len(fit) * len(rows)) for rows in fit.values() for _ in rows]
    with torch.no_grad():
        ridge = transforms(pairs, weights)["ridge0.1-rank128"]
        down, up = ridge
        gain = (up.norm(dim=1) / down.norm(dim=0).clamp_min(1.e-8)).sqrt()
        down, up = (down * gain).contiguous(), (up / gain[:, None]).contiguous()
    options = dict(original_head=(initial["down"], initial["up"]), expanded_ridge=ridge)
    down.requires_grad_()
    up.requires_grad_()
    optimizer = torch.optim.AdamW([down, up], lr=0.0004, weight_decay=0.)
    loss_history = []
    for epoch in range(1, epochs + 1):
        losses = []
        # Every step samples one complete episode per bank with equal token weight.
        orders = {b:torch.randperm(len(rows), generator=rng).tolist() for b,rows in fit.items()}
        for i in range(max(map(len, orders.values()))):
            samples = []
            for bank, rows in fit.items():
                x, y = rows[orders[bank][i % len(rows)]]
                picks = torch.randint(len(x), (32,), generator=rng).to(x.device)
                samples.append((x[picks], y[picks]))
            xs, ys = (torch.cat(pair) for pair in zip(*samples, strict=True))
            with torch.no_grad():
                p = logits(ys, weight)
            q = logits(xs, weight, (down, up))
            loss = (p.exp() * (p - q)).sum() / len(xs)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        loss_history.append(torch.stack(losses).mean().item())
        if epoch in {1, 4, 8, epochs}:
            options[f"kl_epoch{epoch}"] = (down.detach().clone(), up.detach().clone())
    scores = evaluate(check, weight, options)
    means = {bank:{k:sum(r["kl"] for r in rows)/len(rows) for k,rows in variants.items()}
             for bank, variants in scores.items()}
    if export is not None:
        export.mkdir(parents=True, exist_ok=True)
        with safe_open(calibration, framework="pt") as src:
            metadata = src.metadata()
        for name, (a, b) in options.items():
            if name != "original_head":
                save_file(dict(down=a.detach().contiguous().cpu(), up=b.detach().contiguous().cpu()),
                          export / f"{name}.safetensors", metadata=metadata)
    return dict(method="Full-vocabulary teacher KL on frozen hidden states; search split only",
                seed=3721, positions_per_fit_episode=192, maximum_prefix=2048, learning_rate=.0004,
                samples_per_bank_per_step=32, loss_history=loss_history, means=means, scores=scores,
                panels=panels, ids=ids, original_calibration=digest(calibration),
                packages=[package_hashes(p) for p in packages])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("recipe")
    p.add_argument("calibration", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--extra-panel", type=Path)
    a = p.parse_args()
    if a.epochs < 1:
        p.error("at least one epoch is required")
    report = measure(a.run, a.recipe, a.calibration, a.epochs, a.export, a.extra_panel)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["means"], flush=True)
