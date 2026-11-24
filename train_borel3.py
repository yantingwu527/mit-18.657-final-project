"""Full-batch group-law training for the Borel subgroup of PSL3(F3)."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from borel3_data import make_dataset


class GroupMLP(nn.Module):
    def __init__(self, n=108, m=128, d=256, seed=0, embedding="shared"):
        super().__init__()
        if embedding not in ("shared", "separate"):
            raise ValueError("Embedding mode must be shared or separate.")
        self.d = d
        self.embedding = embedding
        generator = torch.Generator().manual_seed(seed)
        left = torch.randn(n, d, generator=generator) / math.sqrt(d)
        right = torch.randn(n, d, generator=generator) / math.sqrt(d)
        if embedding == "shared":
            self.E = nn.Parameter(left)
        else:
            self.E_left = nn.Parameter(left)
            self.E_right = nn.Parameter(right)
        self.W = nn.Parameter(torch.randn(2 * d, m, generator=generator) / math.sqrt(2 * d))
        self.U = nn.Parameter(torch.randn(m, n, generator=generator) / math.sqrt(m))

    def embeddings(self):
        if self.embedding == "shared":
            return self.E, self.E
        return self.E_left, self.E_right

    def forward(self, pairs):
        left_embedding, right_embedding = self.embeddings()
        left = left_embedding @ self.W[:self.d]
        right = right_embedding @ self.W[self.d:]
        hidden = F.relu(F.embedding(pairs[:, 0], left) + F.embedding(pairs[:, 1], right))
        return hidden @ self.U

    def direct_forward(self, pairs):
        left, right = self.embeddings()
        embedded = torch.cat((left[pairs[:, 0]], right[pairs[:, 1]]), dim=1)
        return F.relu(embedded @ self.W) @ self.U


def make_optimizer(model, config):
    return torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], betas=tuple(config["betas"]),
        eps=config["eps"], weight_decay=config["weight_decay"], foreach=False,
    )


def synchronize(device):
    if str(device) == "mps":
        torch.mps.synchronize()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def dataset_digest(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(np.asarray(data[key]).tobytes())
    return digest.hexdigest()


def save_dataset(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **data)
    temporary.replace(path)


def save_checkpoint(path, model, optimizer, step, config, digest):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
         "model_parameter_names": list(dict(model.named_parameters())),
         "config": config, "dataset_sha256": digest},
        temporary,
    )
    temporary.replace(path)


def load_checkpoint(path):
    # Non-capturable AdamW uses CPU scalar step counters, including on MPS.
    return torch.load(path, map_location="cpu", weights_only=True)


def latest_checkpoint(directory):
    candidates = []
    for path in directory.glob("checkpoint_*.pt"):
        suffix = path.stem.removeprefix("checkpoint_")
        if suffix.isdigit():
            candidates.append((int(suffix), path))
    best = directory / "checkpoint_best.pt"
    if best.exists():
        candidates.append((load_checkpoint(best)["step"], best))
    if not candidates:
        raise FileNotFoundError(f"No complete checkpoint found in {directory}.")
    return max(candidates, key=lambda item: item[0])[1]


def compatible_config(first, second):
    ignored = {"updates", "device", "evaluation_interval", "checkpoint_interval", "source_checkpoint"}
    return {k: v for k, v in first.items() if k not in ignored} == {
        k: v for k, v in second.items() if k not in ignored
    }


def copy_blocks(target, source, name, new_d, old_d, old_m):
    if name in ("E", "E_left", "E_right"):
        target[:, :old_d].copy_(source)
    elif name == "W":
        target[:old_d, :old_m].copy_(source[:old_d])
        target[new_d:new_d + old_d, :old_m].copy_(source[old_d:])
    elif name == "U":
        target[:old_m].copy_(source)
    else:
        raise ValueError(f"Unsupported model parameter {name!r}.")


def expand_model(source, config):
    old = source["config"]
    if old["embedding"] != config["embedding"]:
        raise ValueError("Expansion must retain the operand-sharing architecture.")
    if config["d"] < old["d"] or config["m"] < old["m"]:
        raise ValueError("Expansion dimensions must include all original coordinates.")
    model = GroupMLP(
        n=config["n"], m=config["m"], d=config["d"], seed=config["expansion_seed"],
        embedding=config["embedding"],
    ).to(dtype=source["model"]["W"].dtype)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        model.W[:, :old["m"]].zero_()
        model.U.zero_()
        for name, value in source["model"].items():
            copy_blocks(parameters[name], value, name, config["d"], old["d"], old["m"])
    model.to(config["device"])
    parameters = dict(model.named_parameters())
    optimizer = make_optimizer(model, config)
    old_names = source.get("model_parameter_names", list(source["model"]))
    old_ids = [identifier for group in source["optimizer"]["param_groups"] for identifier in group["params"]]
    if old_names != list(parameters) or len(old_ids) != len(old_names):
        raise ValueError("Source optimizer does not match the model parameter order.")
    for name, identifier in zip(old_names, old_ids):
        old_state = source["optimizer"]["state"].get(identifier)
        if old_state is None:
            if source["step"]:
                raise ValueError(f"Missing source Adam state for {name}.")
            continue
        state = {"step": old_state["step"].cpu().clone()}
        for key in ("exp_avg", "exp_avg_sq"):
            target = torch.zeros_like(parameters[name])
            copy_blocks(target, old_state[key].to(config["device"]), name,
                        config["d"], old["d"], old["m"])
            state[key] = target
        optimizer.state[parameters[name]] = state
    return model, optimizer


@torch.no_grad()
def metrics(model, pairs, labels):
    logits = model(pairs)
    return {
        "loss": F.cross_entropy(logits, labels).item(),
        "accuracy": (logits.argmax(dim=1) == labels).float().mean().item(),
    }


def validation_key(row):
    return row["validation"]["accuracy"], -row["validation"]["loss"]


def verify(data, device="cpu"):
    """Check paired initialization, gradients, exact CPU resume, and expansion."""
    torch.set_num_threads(1)
    n = len(data["table"])
    pairs = torch.from_numpy(data["pairs"][data["train_indices"][:128]])
    labels = torch.from_numpy(data["labels"][data["train_indices"][:128]])
    d, m, seed = 4, 7, 3
    shared = GroupMLP(n=n, d=d, m=m, seed=seed, embedding="shared")
    separate = GroupMLP(n=n, d=d, m=m, seed=seed, embedding="separate")
    assert list(dict(shared.named_parameters())) == ["E", "W", "U"]
    assert torch.equal(shared.E, separate.E_left)
    assert torch.equal(shared.W, separate.W) and torch.equal(shared.U, separate.U)

    base = {"n": n, "d": d, "m": m, "learning_rate": 0.001, "betas": [0.9, 0.98],
            "eps": 1e-8, "weight_decay": 1.0, "device": "cpu"}
    for mode in ("shared", "separate"):
        model = GroupMLP(n=n, d=d, m=m, seed=seed, embedding=mode).double()
        direct = copy.deepcopy(model)
        actual, expected = model(pairs), direct.direct_forward(pairs)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
        F.cross_entropy(actual, labels).backward()
        F.cross_entropy(expected, labels).backward()
        for first, second in zip(model.parameters(), direct.parameters()):
            torch.testing.assert_close(first.grad, second.grad, atol=1e-12, rtol=1e-9)
        config = {**base, "embedding": mode}
        optimizer = make_optimizer(model, config)

        def update(network, optim):
            optim.zero_grad(set_to_none=True)
            F.cross_entropy(network(pairs), labels).backward()
            optim.step()

        for _ in range(3):
            update(model, optimizer)
        buffer = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": 3,
                    "config": config, "model_parameter_names": list(dict(model.named_parameters()))}, buffer)
        buffer.seek(0)
        source = torch.load(buffer, weights_only=True)
        restored = copy.deepcopy(model)
        restored_optimizer = make_optimizer(restored, config)
        restored_optimizer.load_state_dict(copy.deepcopy(source["optimizer"]))
        for _ in range(2):
            update(model, optimizer)
            update(restored, restored_optimizer)
        for first, second in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(first, second, atol=0, rtol=0)

        expanded_config = {**config, "d": 6, "m": 11, "expansion_seed": 17}
        expanded, expanded_optimizer = expand_model(source, expanded_config)
        original = GroupMLP(n=n, d=d, m=m, embedding=mode).double()
        original.load_state_dict(source["model"])
        torch.testing.assert_close(expanded(pairs), original(pairs), atol=1e-12, rtol=1e-10)
        names = source["model_parameter_names"]
        for name, parameter in expanded.named_parameters():
            state = expanded_optimizer.state[parameter]
            assert int(state["step"]) == 3 and state["step"].device.type == "cpu"
            for key in ("exp_avg", "exp_avg_sq"):
                expected = torch.zeros_like(parameter)
                copy_blocks(expected, source["optimizer"]["state"][names.index(name)][key], name, 6, d, m)
                torch.testing.assert_close(state[key], expected, atol=0, rtol=0)
        update(expanded, expanded_optimizer)
        assert expanded.U.grad[m:].abs().sum() > 0
        update(expanded, expanded_optimizer)
        assert all(parameter.grad[:, d:].abs().sum() > 0
                   for name, parameter in expanded.named_parameters() if name.startswith("E"))
        assert expanded.W.grad[:, m:].abs().sum() > 0

        if device == "mps":
            cpu = GroupMLP(n=n, d=d, m=m, seed=seed, embedding=mode)
            gpu = copy.deepcopy(cpu).to("mps")
            cpu_logits, gpu_logits = cpu(pairs), gpu(pairs.to("mps"))
            torch.testing.assert_close(cpu_logits, gpu_logits.cpu(), atol=2e-5, rtol=2e-4)
            F.cross_entropy(cpu_logits, labels).backward()
            F.cross_entropy(gpu_logits, labels.to("mps")).backward()
            for first, second in zip(cpu.parameters(), gpu.parameters()):
                torch.testing.assert_close(first.grad, second.grad.cpu(), atol=2e-5, rtol=2e-3)
    return {
        "paired_initial_E_left_W_U_match": True, "one_registered_shared_embedding": True,
        "optimized_forward_and_gradients_match_direct_float64": True, "cpu_resume_exact": True,
        "expanded_predictions_and_adam_state_preserved": True, "new_paths_receive_gradients": True,
        "mps_matches_cpu_forward_and_gradients": device == "mps", "test_evaluated": False,
    }


def snapshot_sources(output):
    directory = output / "source"
    directory.mkdir(exist_ok=True)
    hashes = {}
    for name in ("train_borel3.py", "borel3_data.py"):
        source = Path(__file__).with_name(name)
        destination = directory / name
        shutil.copy2(source, destination)
        hashes[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    write_json(directory / "sha256.json", hashes)


def run(args):
    if min(args.d, args.m, args.updates, args.log_every, args.checkpoint_every) <= 0:
        raise ValueError("Dimensions, updates, and logging intervals must be positive.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Select --device cpu explicitly.")
    if args.resume and args.expand_from:
        raise ValueError("Resume an existing expansion with --resume, using its saved source configuration.")
    config = {
        "group": "B_PSL3_F3", "n": 108, "embedding": args.embedding,
        "shared_embedding": args.embedding == "shared",
        "d": args.d, "m": args.m, "initialization_seed": args.seed,
        "learning_rate": 0.001, "betas": [0.9, 0.98], "eps": 1e-8, "weight_decay": 1.0,
        "train_fraction": 0.4, "validation_fraction": 0.1,
        "label_seed": 2, "split_seed": 1, "device": args.device, "dtype": "float32",
        "updates": args.updates, "source_step": 0,
        "evaluation_interval": args.log_every, "checkpoint_interval": args.checkpoint_every,
    }
    data, group_checks = make_dataset(config)
    if len(data["table"]) != config["n"]:
        raise ValueError("The Borel group must have 108 elements.")
    checks = {"group": group_checks, "model": verify(data, args.device if args.verify_only else "cpu")}
    if args.verify_only:
        print(json.dumps(checks, indent=2), flush=True)
        return
    if args.output is None:
        raise ValueError("--output is required for training.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if any(output.iterdir()) and not args.resume:
        raise FileExistsError("Choose an empty output directory or use --resume.")
    if args.resume and not config_path.exists():
        raise FileNotFoundError("No saved run configuration is available to resume.")
    digest = dataset_digest(data)
    model = GroupMLP(n=config["n"], d=args.d, m=args.m, seed=args.seed, embedding=args.embedding).to(args.device)
    optimizer = make_optimizer(model, config)
    start_step, rows = 0, []
    if args.resume:
        old = json.loads(config_path.read_text())
        for name in ("source_step", "source_checkpoint", "expansion_seed", "source_checkpoint_sha256"):
            if name in old:
                config[name] = old[name]
        if not compatible_config(old, config):
            raise ValueError("Resume configuration changes the architecture, dataset, or optimizer.")
        with np.load(output / "dataset.npz", allow_pickle=False) as archive:
            if dataset_digest({key: archive[key] for key in archive.files}) != digest:
                raise ValueError("The stored dataset differs from the regenerated data.")
        state = load_checkpoint(latest_checkpoint(output))
        if state["dataset_sha256"] != digest or not compatible_config(state["config"], config):
            raise ValueError("Checkpoint configuration or dataset mismatch.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines() if line.strip()]
        rows = [row for row in rows if row["step"] <= start_step]
        temporary = output / "metrics.jsonl.tmp"
        temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
        temporary.replace(output / "metrics.jsonl")
    elif args.expand_from:
        source = load_checkpoint(args.expand_from)
        if source["dataset_sha256"] != digest:
            raise ValueError("Expansion source uses a different dataset.")
        for name in ("n", "initialization_seed", "label_seed", "split_seed", "train_fraction",
                     "validation_fraction", "learning_rate", "betas", "eps", "weight_decay"):
            if source["config"][name] != config[name]:
                raise ValueError(f"Expansion source changes {name}.")
        config.update(
            source_step=source["step"], source_checkpoint=str(args.expand_from.resolve()),
            source_checkpoint_sha256=hashlib.sha256(args.expand_from.read_bytes()).hexdigest(),
            expansion_seed=args.expansion_seed,
        )
        model, optimizer = expand_model(source, config)
        start_step = source["step"]
        prior = GroupMLP(
            n=config["n"], d=source["config"]["d"], m=source["config"]["m"],
            seed=args.seed, embedding=args.embedding,
        ).to(args.device)
        prior.load_state_dict(source["model"])
        with torch.inference_mode():
            for split in ("train", "validation"):
                pairs = torch.from_numpy(data["pairs"][data[split + "_indices"]]).to(args.device)
                torch.testing.assert_close(model(pairs), prior(pairs), atol=2e-4, rtol=2e-4)
        del prior
    if args.updates < start_step:
        raise ValueError("The target update count precedes the checkpoint.")
    if start_step:
        assert all(int(state["step"]) == start_step for state in optimizer.state.values())
        assert all(state["step"].device.type == "cpu" for state in optimizer.state.values())
    torch.set_num_threads(4)
    if not args.resume:
        save_dataset(output / "dataset.npz", data)
        snapshot_sources(output)
    write_json(config_path, config)
    write_json(output / "verification.json", checks)
    write_json(output / "environment.json", {
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "platform": platform.platform(), "device": args.device, "dataset_sha256": digest,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    })
    splits = {
        name: (torch.from_numpy(data["pairs"][data[name + "_indices"]]).to(args.device),
               torch.from_numpy(data["labels"][data[name + "_indices"]]).to(args.device))
        for name in ("train", "validation")
    }
    best = max(rows, key=validation_key) if rows else None
    previous_elapsed = rows[-1]["elapsed_seconds"] if rows else 0.0
    synchronize(args.device)
    started = time.perf_counter()
    last_time, last_step = started, start_step
    status = {
        "state": "running", "pid": os.getpid(), "step": start_step,
        "initial_step": start_step, "target_updates": args.updates, "device": args.device,
        "started_utc": datetime.now(timezone.utc).isoformat(), "test_evaluated": False,
        "dataset_sha256": digest, "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    write_json(output / "status.json", status)
    current_step = start_step
    with (output / "metrics.jsonl").open("a", buffering=1) as log:
        def evaluate(step):
            nonlocal best, last_time, last_step
            row = {"step": step, **{name: metrics(model, *values) for name, values in splits.items()}}
            synchronize(args.device)
            now = time.perf_counter()
            row["elapsed_seconds"] = previous_elapsed + now - started
            row["seconds_per_update_since_previous_log"] = (
                (now - last_time) / (step - last_step) if step > last_step else None
            )
            last_time, last_step = now, step
            if not all(math.isfinite(row[name]["loss"]) for name in splits):
                raise FloatingPointError("Non-finite training or validation loss.")
            log.write(json.dumps(row) + "\n")
            if best is None or validation_key(row) > validation_key(best):
                best = row
                save_checkpoint(output / "checkpoint_best.pt", model, optimizer, step, config, digest)
            status.update(step=step, metrics=row, elapsed_seconds=row["elapsed_seconds"],
                          best_validation=best, best_checkpoint="checkpoint_best.pt")
            write_json(output / "status.json", status)
            if step % 10_000 == 0 or step == args.updates:
                print(json.dumps(row), flush=True)
            return row

        try:
            if not rows or rows[-1]["step"] != start_step:
                rows.append(evaluate(start_step))
            save_checkpoint(output / f"checkpoint_{start_step:07d}.pt",
                            model, optimizer, start_step, config, digest)
            train_pairs, train_labels = splits["train"]
            for step in range(start_step + 1, args.updates + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(train_pairs), train_labels)
                loss.backward()
                optimizer.step()
                current_step = step
                save = step % args.checkpoint_every == 0 or step == args.updates
                if step % args.log_every == 0 or save:
                    rows.append(evaluate(step))
                if save:
                    save_checkpoint(output / f"checkpoint_{step:07d}.pt",
                                    model, optimizer, step, config, digest)
            synchronize(args.device)
            status.update(
                state="completed", step=args.updates,
                elapsed_seconds=previous_elapsed + time.perf_counter() - started,
                completed_utc=datetime.now(timezone.utc).isoformat(),
            )
            write_json(output / "status.json", status)
            write_json(output / "summary.json", {
                **status, "final_metrics": rows[-1],
                "split_sizes": {name: len(data[name + "_indices"]) for name in ("train", "validation", "test")},
            })
        except BaseException as exc:
            status.update(state="failed", last_finished_update=current_step, error=repr(exc))
            write_json(output / "status.json", status)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--embedding", choices=("shared", "separate"), default="shared")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--updates", type=int, default=250_000)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--expand-from", type=Path)
    parser.add_argument("--expansion-seed", type=int, default=17)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
