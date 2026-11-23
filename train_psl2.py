"""Train a shared-embedding PSL2(F7) model, then expand it without changing its predictions."""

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

from psl2_data import make_dataset


class SharedGroupMLP(nn.Module):
    def __init__(self, n=168, m=64, d=32, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.d = d
        self.E = nn.Parameter(torch.randn(n, d, generator=generator) / math.sqrt(d))
        # Preserve the reference initializer's subsequent W and U draws.
        torch.randn(n, d, generator=generator)
        self.W = nn.Parameter(torch.randn(2 * d, m, generator=generator) / math.sqrt(2 * d))
        self.U = nn.Parameter(torch.randn(m, n, generator=generator) / math.sqrt(m))

    def forward(self, pairs):
        left = self.E @ self.W[:self.d]
        right = self.E @ self.W[self.d:]
        hidden = F.relu(F.embedding(pairs[:, 0], left) + F.embedding(pairs[:, 1], right))
        return hidden @ self.U

    def direct_forward(self, pairs):
        embedded = torch.cat((self.E[pairs[:, 0]], self.E[pairs[:, 1]]), dim=1)
        return F.relu(embedded @ self.W) @ self.U


def make_optimizer(model, config):
    return torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        betas=tuple(config["betas"]),
        eps=config["eps"],
        weight_decay=config["weight_decay"],
        foreach=False,
    )


def synchronize(device):
    if str(device) == "mps":
        torch.mps.synchronize()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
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
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_parameter_names": list(dict(model.named_parameters())),
            "step": step,
            "config": config,
            "dataset_sha256": digest,
        },
        temporary,
    )
    temporary.replace(path)


def copy_blocks(target, source, name, target_d, source_d, source_m):
    if name == "E":
        target[:, :source_d].copy_(source)
    elif name == "W":
        target[:source_d, :source_m].copy_(source[:source_d])
        target[target_d:target_d + source_d, :source_m].copy_(source[source_d:])
    elif name == "U":
        target[:source_m].copy_(source)
    else:
        raise ValueError(f"Unknown parameter {name!r}")


def expand_model(source, config, device):
    """Copy learned blocks and their Adam state, retaining the global optimizer step."""
    old = source["config"]
    old_d, old_m = old["d"], old["m"]
    if config["d"] < old_d or config["m"] < old_m:
        raise ValueError("Expansion dimensions must include every original coordinate.")
    old_dtype = source["model"]["E"].dtype
    model = SharedGroupMLP(
        n=source["model"]["E"].shape[0],
        m=config["m"],
        d=config["d"],
        seed=config["expansion_seed"],
    ).to(dtype=old_dtype)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        model.W[:, :old_m].zero_()
        model.U.zero_()
        for name, value in source["model"].items():
            copy_blocks(parameters[name], value, name, config["d"], old_d, old_m)
    model.to(device)
    parameters = dict(model.named_parameters())
    optimizer = make_optimizer(model, config)
    old_names = source.get("model_parameter_names", list(source["model"]))
    old_ids = [identifier for group in source["optimizer"]["param_groups"] for identifier in group["params"]]
    if old_names != ["E", "W", "U"] or len(old_ids) != len(old_names):
        raise ValueError("The source checkpoint must contain one shared embedding and its Adam state.")
    for name, identifier in zip(old_names, old_ids):
        old_state = source["optimizer"]["state"].get(identifier)
        if old_state is None:
            if source["step"]:
                raise ValueError(f"Missing trained optimizer state for {name}.")
            continue
        state = {"step": old_state["step"].cpu().clone()}
        for key in ("exp_avg", "exp_avg_sq"):
            moments = torch.zeros_like(parameters[name])
            copy_blocks(moments, old_state[key].to(device), name, config["d"], old_d, old_m)
            state[key] = moments
        optimizer.state[parameters[name]] = state
    return model, optimizer


@torch.no_grad()
def metrics(model, pairs, labels):
    logits = model(pairs)
    return {
        "loss": F.cross_entropy(logits, labels).item(),
        "accuracy": (logits.argmax(dim=1) == labels).float().mean().item(),
    }


def load_checkpoint(path):
    # CPU loading retains non-capturable AdamW's scalar step counters on CPU.
    return torch.load(path, map_location="cpu", weights_only=True)


def compatible_config(actual, expected):
    ignored = {"device", "evaluation_interval", "checkpoint_interval"}
    return {k: v for k, v in actual.items() if k not in ignored} == {
        k: v for k, v in expected.items() if k not in ignored
    }


def latest_checkpoint(directory):
    candidates = []
    for path in directory.glob("checkpoint_*.pt"):
        suffix = path.stem.removeprefix("checkpoint_")
        if suffix.isdigit():
            candidates.append((int(suffix), path))
    best = directory / "checkpoint_best.pt"
    if best.exists():
        state = load_checkpoint(best)
        candidates.append((state["step"], best))
    return max(candidates, key=lambda value: value[0])[1] if candidates else None


def previous_metrics(path, step):
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row for row in rows if row["step"] <= step]


def validation_key(row):
    return row["validation"]["accuracy"], -row["validation"]["loss"]


def stage_run(directory, config, data, digest, model, optimizer, resume=False):
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    metrics_path = directory / "metrics.jsonl"
    start_step = config["source_step"]
    rows = []
    if config_path.exists():
        if not resume:
            raise FileExistsError(f"{directory} already exists. Use --resume.")
        previous = json.loads(config_path.read_text())
        if not compatible_config(previous, config):
            raise ValueError(f"Resume configuration differs from {config_path}.")
        stored_data = dict(np.load(directory / "dataset.npz", allow_pickle=False))
        if dataset_digest(stored_data) != digest:
            raise ValueError("The saved dataset does not match the requested split.")
        path = latest_checkpoint(directory)
        if path:
            source = load_checkpoint(path)
            if source["dataset_sha256"] != digest or not compatible_config(source["config"], config):
                raise ValueError("Resume checkpoint does not match the dataset and configuration.")
            model.load_state_dict(source["model"])
            optimizer.load_state_dict(source["optimizer"])
            start_step = source["step"]
            rows = previous_metrics(metrics_path, start_step)
            # Drop measurements beyond the last complete optimizer checkpoint.
            temporary = metrics_path.with_suffix(".tmp")
            temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
            temporary.replace(metrics_path)
    else:
        if any(directory.iterdir()):
            raise FileExistsError(f"{directory} contains files without a stage configuration.")
        save_dataset(directory / "dataset.npz", data)
    if not config["source_step"] <= start_step <= config["updates"]:
        raise ValueError("Checkpoint step falls outside the requested stage.")
    if start_step > config["source_step"]:
        if not all(int(state["step"]) == start_step for state in optimizer.state.values()):
            raise ValueError("Adam step counters do not match the checkpoint.")
    write_json(config_path, config)

    splits = {}
    for name in ("train", "validation"):
        indices = data[name + "_indices"]
        splits[name] = (
            torch.from_numpy(data["pairs"][indices]).to(config["device"]),
            torch.from_numpy(data["labels"][indices]).to(config["device"]),
        )
    best = max(rows, key=validation_key) if rows else None
    previous_elapsed = rows[-1]["elapsed_seconds"] if rows else 0.0
    synchronize(config["device"])
    started = time.perf_counter()
    last_time, last_step = started, start_step
    status = {
        "state": "running",
        "stage": config["stage"],
        "pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "initial_step": start_step,
        "target_updates": config["updates"],
        "step": start_step,
        "stage_step": start_step - config["source_step"],
        "device": config["device"],
        "test_evaluated": False,
    }
    if best:
        status["best_validation"] = best
        status["best_checkpoint"] = "checkpoint_best.pt"
    write_json(directory / "status.json", status)
    current_step = start_step
    with metrics_path.open("a", buffering=1) as log:
        def evaluate(step):
            nonlocal best, last_time, last_step
            row = {
                "step": step,
                "stage_step": step - config["source_step"],
                **{name: metrics(model, *values) for name, values in splits.items()},
            }
            synchronize(config["device"])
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
                save_checkpoint(directory / "checkpoint_best.pt", model, optimizer, step, config, digest)
            status.update(
                step=step,
                stage_step=row["stage_step"],
                elapsed_seconds=row["elapsed_seconds"],
                metrics=row,
                best_validation=best,
                best_checkpoint="checkpoint_best.pt",
            )
            write_json(directory / "status.json", status)
            if step % 1000 == 0 or step == config["updates"]:
                print(json.dumps({"stage": config["stage"], **row}), flush=True)
            return row

        try:
            if not rows or rows[-1]["step"] != start_step:
                rows.append(evaluate(start_step))
            save_checkpoint(
                directory / f"checkpoint_{start_step:07d}.pt",
                model, optimizer, start_step, config, digest,
            )
            train_pairs, train_labels = splits["train"]
            for step in range(start_step + 1, config["updates"] + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(train_pairs), train_labels)
                loss.backward()
                optimizer.step()
                current_step = step
                must_save = (
                    step % config["checkpoint_interval"] == 0
                    or step == config["updates"]
                    or step == 1_020_000
                )
                if step % config["evaluation_interval"] == 0 or must_save:
                    rows.append(evaluate(step))
                if must_save:
                    save_checkpoint(
                        directory / f"checkpoint_{step:07d}.pt",
                        model, optimizer, step, config, digest,
                    )
            synchronize(config["device"])
            status.update(
                state="completed",
                step=config["updates"],
                stage_step=config["updates"] - config["source_step"],
                elapsed_seconds=previous_elapsed + time.perf_counter() - started,
                completed_utc=datetime.now(timezone.utc).isoformat(),
            )
            write_json(directory / "status.json", status)
            write_json(
                directory / "summary.json",
                {
                    **status,
                    "final_metrics": rows[-1],
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "split_sizes": {
                        name: len(data[name + "_indices"]) for name in ("train", "validation", "test")
                    },
                },
            )
        except BaseException as exc:
            status.update(
                state="failed",
                last_finished_update=current_step,
                error=repr(exc),
                elapsed_seconds=previous_elapsed + time.perf_counter() - started,
            )
            write_json(directory / "status.json", status)
            raise
    return directory / f"checkpoint_{config['updates']:07d}.pt"


def verify(data):
    """Check the mathematical forward pass, continuation, and expansion on CPU."""
    torch.set_num_threads(1)
    pairs = torch.from_numpy(data["pairs"][data["train_indices"][:128]])
    labels = torch.from_numpy(data["labels"][data["train_indices"][:128]])
    d, m, seed = 4, 7, 3
    model = SharedGroupMLP(d=d, m=m, seed=seed).double()
    direct = copy.deepcopy(model)
    output, expected = model(pairs), direct.direct_forward(pairs)
    torch.testing.assert_close(output, expected, atol=1e-12, rtol=1e-10)
    F.cross_entropy(output, labels).backward()
    F.cross_entropy(expected, labels).backward()
    for actual, wanted in zip(model.parameters(), direct.parameters()):
        torch.testing.assert_close(actual.grad, wanted.grad, atol=1e-12, rtol=1e-9)

    generator = torch.Generator().manual_seed(seed)
    left = torch.randn(168, d, generator=generator) / math.sqrt(d)
    torch.randn(168, d, generator=generator)
    weights = torch.randn(2 * d, m, generator=generator) / math.sqrt(2 * d)
    unembed = torch.randn(m, 168, generator=generator) / math.sqrt(m)
    for actual, wanted in zip(model.parameters(), (left, weights, unembed)):
        torch.testing.assert_close(actual, wanted.double(), atol=0, rtol=0)
    assert list(dict(model.named_parameters())) == ["E", "W", "U"]

    config = {
        "d": d, "m": m, "learning_rate": 0.001, "betas": [0.9, 0.98],
        "eps": 1e-8, "weight_decay": 1.0,
    }
    optimizer = make_optimizer(model, config)

    def update(network, optim):
        optim.zero_grad(set_to_none=True)
        F.cross_entropy(network(pairs), labels).backward()
        optim.step()

    for _ in range(3):
        update(model, optimizer)
    source = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "model_parameter_names": ["E", "W", "U"], "config": config, "step": 3,
    }
    buffer = io.BytesIO()
    torch.save(source, buffer)
    buffer.seek(0)
    source = torch.load(buffer, map_location="cpu", weights_only=True)
    restored = SharedGroupMLP(d=d, m=m, seed=0).double()
    restored.load_state_dict(source["model"])
    restored_optimizer = make_optimizer(restored, config)
    restored_optimizer.load_state_dict(copy.deepcopy(source["optimizer"]))
    for _ in range(2):
        update(model, optimizer)
        update(restored, restored_optimizer)
    for actual, wanted in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, wanted, atol=0, rtol=0)

    expanded_config = {**config, "d": 6, "m": 11, "expansion_seed": 17}
    expanded, expanded_optimizer = expand_model(source, expanded_config, "cpu")
    original = SharedGroupMLP(d=d, m=m).double()
    original.load_state_dict(source["model"])
    torch.testing.assert_close(expanded(pairs), original(pairs), atol=1e-12, rtol=1e-10)
    for name, parameter in expanded.named_parameters():
        old_identifier = source["model_parameter_names"].index(name)
        state = expanded_optimizer.state[parameter]
        assert int(state["step"]) == 3 and state["step"].device.type == "cpu"
        for key in ("exp_avg", "exp_avg_sq"):
            wanted = torch.zeros_like(parameter)
            copy_blocks(wanted, source["optimizer"]["state"][old_identifier][key],
                        name, expanded_config["d"], d, m)
            torch.testing.assert_close(state[key], wanted, atol=0, rtol=0)
    update(expanded, expanded_optimizer)
    assert expanded.U.grad[m:].abs().sum() > 0
    update(expanded, expanded_optimizer)
    assert expanded.E.grad[:, d:].abs().sum() > 0
    assert expanded.W.grad[:, m:].abs().sum() > 0
    return {
        "one_registered_embedding": True,
        "optimized_forward_and_gradients_match_direct_float64": True,
        "initial_E_W_U_match_reference_draws": True,
        "cpu_resume_exact": True,
        "expanded_predictions_preserved_float64": True,
        "old_adam_moments_and_steps_preserved": True,
        "new_adam_moments_zero_initially": True,
        "new_embedding_and_hidden_paths_receive_gradients": True,
        "test_evaluated": False,
    }


def run(args):
    if min(args.small_steps, args.adaptation_steps, args.log_every, args.checkpoint_every) <= 0:
        raise ValueError("Training steps and logging/checkpoint intervals must be positive.")
    if args.large_d < args.small_d or args.large_m < args.small_m:
        raise ValueError("The expanded model must retain all small-model coordinates.")
    if min(args.small_d, args.small_m) <= 0:
        raise ValueError("Model dimensions must be positive.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Select --device cpu.")
    config = {
        "group": "PSL2(F7)", "n": 168, "shared_embedding": True,
        "learning_rate": 0.001, "betas": [0.9, 0.98], "eps": 1e-8, "weight_decay": 1.0,
        "train_fraction": 0.4, "validation_fraction": 0.1,
        "initialization_seed": args.seed, "expansion_seed": args.expansion_seed,
        "label_seed": 2, "split_seed": 1, "device": args.device, "dtype": "float32",
        "evaluation_interval": args.log_every, "checkpoint_interval": args.checkpoint_every,
    }
    data, group_checks = make_dataset(config)
    digest = dataset_digest(data)
    verification = {"group": group_checks, "model": verify(data)}
    if args.verify_only:
        print(json.dumps(verification, indent=2), flush=True)
        return
    if args.output is None:
        raise ValueError("--output is required for a training run.")
    torch.set_num_threads(4)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    route_config = {
        **config,
        "small_d": args.small_d, "small_m": args.small_m,
        "large_d": args.large_d, "large_m": args.large_m,
        "small_steps": args.small_steps, "adaptation_steps": args.adaptation_steps,
    }
    route_path = root / "route_config.json"
    if route_path.exists():
        if not args.resume:
            raise FileExistsError(f"{root} already has a route. Use --resume.")
        if not compatible_config(json.loads(route_path.read_text()), route_config):
            raise ValueError("The saved route uses different scientific settings.")
    elif any(root.iterdir()):
        raise FileExistsError("The output directory contains files without a route configuration.")
    write_json(route_path, route_config)
    write_json(root / "verification.json", verification)
    write_json(root / "environment.json", {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "platform": platform.platform(),
        "device": args.device, "dataset_sha256": digest,
        "gather": "torch.nn.functional.embedding", "adamw_foreach": False,
    })
    if not args.resume:
        snapshot = root / "source"
        snapshot.mkdir()
        for filename in ("train_psl2.py", "psl2_data.py"):
            shutil.copy2(Path(__file__).with_name(filename), snapshot / filename)
        write_json(snapshot / "sha256.json", {
            filename: hashlib.sha256((snapshot / filename).read_bytes()).hexdigest()
            for filename in ("train_psl2.py", "psl2_data.py")
        })
    root_status = {
        "state": "running", "stage": "small", "pid": os.getpid(),
        "test_evaluated": False, "dataset_sha256": digest,
    }
    write_json(root / "status.json", root_status)
    try:
        small_config = {
            **config, "stage": "small", "d": args.small_d, "m": args.small_m,
            "source_step": 0, "updates": args.small_steps,
        }
        small = SharedGroupMLP(d=args.small_d, m=args.small_m, seed=args.seed).to(args.device)
        small_optimizer = make_optimizer(small, small_config)
        source_path = stage_run(
            root / "small", small_config, data, digest, small, small_optimizer, resume=args.resume
        )
        del small, small_optimizer
        source = load_checkpoint(source_path)
        expanded_config = {
            **config, "stage": "expanded", "d": args.large_d, "m": args.large_m,
            "source_step": args.small_steps,
            "updates": args.small_steps + args.adaptation_steps,
            "adaptation_updates": args.adaptation_steps,
            "source_checkpoint": str(source_path.resolve()),
        }
        expanded, expanded_optimizer = expand_model(source, expanded_config, args.device)
        prior = SharedGroupMLP(d=args.small_d, m=args.small_m).to(args.device)
        prior.load_state_dict(source["model"])
        with torch.inference_mode():
            for split in ("train", "validation"):
                pairs = torch.from_numpy(data["pairs"][data[split + "_indices"]]).to(args.device)
                torch.testing.assert_close(expanded(pairs), prior(pairs), atol=2e-4, rtol=2e-4)
        del prior
        root_status["stage"] = "expanded"
        write_json(root / "status.json", root_status)
        stage_run(
            root / "expanded", expanded_config, data, digest,
            expanded, expanded_optimizer, resume=args.resume,
        )
        root_status.update(
            state="completed", completed_utc=datetime.now(timezone.utc).isoformat(),
            small_final_step=args.small_steps, final_step=expanded_config["updates"],
        )
        write_json(root / "status.json", root_status)
    except BaseException as exc:
        root_status.update(state="failed", error=repr(exc))
        write_json(root / "status.json", root_status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--expansion-seed", type=int, default=17)
    parser.add_argument("--small-steps", type=int, default=1_000_000)
    parser.add_argument("--adaptation-steps", type=int, default=120_000)
    parser.add_argument("--small-d", type=int, default=32)
    parser.add_argument("--small-m", type=int, default=64)
    parser.add_argument("--large-d", type=int, default=64)
    parser.add_argument("--large-m", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
