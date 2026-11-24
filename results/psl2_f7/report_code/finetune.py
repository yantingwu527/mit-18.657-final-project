"""Adapt a learned multiplication model while preserving its initial predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train import GroupMLP, metrics, synchronize, write_json


class AdaptedGroupMLP(GroupMLP):
    def __init__(self, m, d, seed=0, hidden_bias=False, extra_layer=False):
        super().__init__(m=m, d=d, seed=seed)
        self.register_parameter("hidden_bias", nn.Parameter(torch.zeros(m)) if hidden_bias else None)
        self.register_parameter("hidden_matrix", nn.Parameter(torch.eye(m)) if extra_layer else None)

    def forward(self, pairs):
        left = self.E_left @ self.W[:self.d]
        right = self.E_right @ self.W[self.d:]
        preactivation = left[pairs[:, 0]]+right[pairs[:, 1]]
        if self.hidden_bias is not None:
            preactivation = preactivation+self.hidden_bias
        hidden = F.relu(preactivation)
        if self.hidden_matrix is not None:
            hidden = F.relu(hidden @ self.hidden_matrix)
        return hidden @ self.U


def copy_blocks(target, source, name, target_d, source_d, source_m):
    if name in {"E_left", "E_right"}:
        target[:, :source_d].copy_(source)
    elif name == "W":
        target[:source_d, :source_m].copy_(source[:source_d])
        target[target_d:target_d+source_d, :source_m].copy_(source[source_d:])
    elif name == "U":
        target[:source_m].copy_(source)
    elif name == "hidden_bias":
        target[:source_m].copy_(source)
    elif name == "hidden_matrix":
        target[:source_m, :source_m].copy_(source)
    else:
        raise ValueError(name)


def prepare(source, m, d, bias, seed, device, lr=None, wd=None, extra_layer=False):
    old = source["config"]
    source_m, source_d = old["m"], old["d"]
    assert m >= source_m and d >= source_d
    source_bias = "hidden_bias" in source["model"]
    bias = bias or source_bias
    extra_layer = extra_layer or "hidden_matrix" in source["model"]
    model = AdaptedGroupMLP(m=m, d=d, seed=seed, hidden_bias=bias, extra_layer=extra_layer)
    with torch.no_grad():
        # Extra embedding features / hidden projections are random, while their
        # paths to the original output are zero initially. Added paths can learn.
        model.W[:, :source_m].zero_()
        model.U.zero_()
        for name, value in source["model"].items():
            copy_blocks(dict(model.named_parameters())[name], value, name, d, source_d, source_m)
    model.to(device)
    learning_rate = old["learning_rate"] if lr is None else lr
    weight_decay = old["weight_decay"] if wd is None else wd
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=tuple(old["betas"]),
                                 eps=old["eps"], weight_decay=weight_decay, foreach=False)
    old_names = source.get("model_parameter_names", list(source["model"]))
    old_ids = [i for group in source["optimizer"]["param_groups"] for i in group["params"]]
    assert len(old_ids) == len(old_names)
    parameters = dict(model.named_parameters())
    for name, identifier in zip(old_names, old_ids):
        if identifier not in source["optimizer"]["state"]:
            continue
        old_state = source["optimizer"]["state"][identifier]
        new_state = {"step": old_state["step"].cpu().clone()}
        for key in ["exp_avg", "exp_avg_sq"]:
            target = torch.zeros_like(parameters[name])
            copy_blocks(target, old_state[key].to(device), name, d, source_d, source_m)
            new_state[key] = target
        optimizer.state[parameters[name]] = new_state
    config = dict(old, m=m, d=d, hidden_bias=bias, learning_rate=learning_rate,
                  weight_decay=weight_decay, expansion_seed=seed, extra_layer=extra_layer)
    return model, optimizer, config


def run(args):
    torch.set_num_threads(4)
    source_path = Path(args.source).resolve()
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    run_dir = Path(args.output).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    assert not (run_dir / "metrics.jsonl").exists(), "Choose a new output directory."
    data = dict(np.load(source_path.parent / "dataset.npz"))
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(np.asarray(data[key]).tobytes())
    assert digest.hexdigest() == source["dataset_sha256"]
    m, d = args.m or source["config"]["m"], args.d or source["config"]["d"]
    device = getattr(args, "device", None) or source["config"]["device"]
    model, optimizer, config = prepare(source, m, d, args.hidden_bias, args.expansion_seed,
                                       device, args.learning_rate, args.weight_decay, args.extra_layer)
    config["device"] = device
    start_step = source["step"]
    config.update(updates=start_step+args.updates, adaptation_updates=args.updates,
                  source_step=start_step, source_checkpoint=str(source_path))
    splits = {name: (torch.from_numpy(data["pairs"][data[name+"_indices"]]).to(device),
                     torch.from_numpy(data["labels"][data[name+"_indices"]]).to(device))
              for name in ["train", "validation"]}
    prior = AdaptedGroupMLP(m=source["config"]["m"], d=source["config"]["d"],
                            hidden_bias="hidden_bias" in source["model"],
                            extra_layer="hidden_matrix" in source["model"]).to(device)
    prior.load_state_dict(source["model"])
    with torch.inference_mode():
        for pairs, _ in splits.values():
            torch.testing.assert_close(model(pairs), prior(pairs), atol=2e-4, rtol=2e-4)
    del prior
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "initialization_verification.json", {
        "initial_logits_match_source_on_train_and_validation": True,
        "existing_optimizer_state_preserved_in_corresponding_blocks": True,
        "new_bias_optimizer_state": "initialized on its first update" if args.hidden_bias else None,
        "added_coordinates_have_zero_optimizer_moments": True,
        "test_evaluated": False, "dataset_sha256": digest.hexdigest(),
        "parameters": sum(p.numel() for p in model.parameters())})
    shutil.copy2(source_path.parent / "dataset.npz", run_dir / "dataset.npz")
    for filename in ["finetune.py", "train.py", "group_data.py", "requirements.lock"]:
        shutil.copy2(Path(__file__).parent / filename, run_dir / filename)

    def checkpoint(filename, step):
        path = run_dir / filename
        temporary = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "model_parameter_names": list(dict(model.named_parameters())),
                    "step": step, "config": config, "dataset_sha256": digest.hexdigest()}, temporary)
        temporary.replace(path)

    synchronize(device)
    started = time.perf_counter()
    status = {"state": "running", "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
              "initial_step": start_step, "target_updates": start_step+args.updates,
              "adaptation_target": args.updates, "step": start_step, "test_evaluated": False}
    best_key = (-1, -float("inf"))
    with (run_dir / "metrics.jsonl").open("a", buffering=1) as log:
        def evaluate(relative_step):
            nonlocal best_key
            row = {"step": start_step+relative_step, "adaptation_step": relative_step,
                   **{name: metrics(model, *values) for name, values in splits.items()}}
            synchronize(device)
            row["elapsed_seconds"] = time.perf_counter()-started
            assert all(np.isfinite(row[name]["loss"]) for name in splits)
            log.write(json.dumps(row)+"\n")
            key = (row["validation"]["accuracy"], -row["validation"]["loss"])
            if key > best_key:
                best_key = key
                status["best_validation"] = row
                checkpoint("checkpoint_best.pt", row["step"])
            status.update(step=row["step"], adaptation_step=relative_step,
                          elapsed_seconds=row["elapsed_seconds"], metrics=row)
            write_json(run_dir / "status.json", status)
            if relative_step % 1000 == 0 or relative_step == args.updates:
                print(json.dumps(row), flush=True)
            return row

        try:
            evaluate(0)
            checkpoint(f"checkpoint_{start_step:07d}.pt", start_step)
            for relative_step in range(1, args.updates+1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(splits["train"][0]), splits["train"][1])
                loss.backward()
                optimizer.step()
                if relative_step % 100 == 0 or relative_step == args.updates:
                    final = evaluate(relative_step)
                if relative_step % 1000 == 0 or relative_step == args.updates:
                    checkpoint(f"checkpoint_{start_step+relative_step:07d}.pt", start_step+relative_step)
            status.update(state="completed", completed_utc=datetime.now(timezone.utc).isoformat(),
                          elapsed_seconds=time.perf_counter()-started)
            write_json(run_dir / "status.json", status)
            write_json(run_dir / "summary.json", {**status, "final_metrics": final,
                       "parameters": sum(p.numel() for p in model.parameters())})
        except BaseException as exc:
            status.update(state="failed", error=repr(exc))
            write_json(run_dir / "status.json", status)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int, default=20000)
    parser.add_argument("--m", type=int)
    parser.add_argument("--d", type=int)
    parser.add_argument("--hidden-bias", action="store_true")
    parser.add_argument("--extra-layer", action="store_true")
    parser.add_argument("--expansion-seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    run(parser.parse_args())
