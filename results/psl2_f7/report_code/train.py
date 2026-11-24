"""Full-batch multiplication learning; all logs and checkpoints remain local."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from group_data import make_dataset


class GroupMLP(nn.Module):
    def __init__(self, n=168, m=128, d=64, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.d = d
        # Scaling follows OneLayerMLP in the authors' public models.py.
        self.E_left = nn.Parameter(torch.randn(n, d, generator=generator) / math.sqrt(d))
        self.E_right = nn.Parameter(torch.randn(n, d, generator=generator) / math.sqrt(d))
        self.W = nn.Parameter(torch.randn(2*d, m, generator=generator) / math.sqrt(2*d))
        self.U = nn.Parameter(torch.randn(m, n, generator=generator) / math.sqrt(m))

    def forward(self, pairs):
        left = self.E_left @ self.W[:self.d]
        right = self.E_right @ self.W[self.d:]
        hidden = F.relu(left[pairs[:, 0]] + right[pairs[:, 1]])
        return hidden @ self.U

    def direct_forward(self, pairs):
        embedded = torch.cat((self.E_left[pairs[:, 0]], self.E_right[pairs[:, 1]]), dim=1)
        return F.relu(embedded @ self.W) @ self.U


def synchronize(device):
    if str(device) == "mps":
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def checkpoint(path, model, optimizer, step, config, dataset_hash):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "config": config, "dataset_sha256": dataset_hash}, temporary)
    temporary.replace(path)


@torch.no_grad()
def metrics(model, pairs, labels):
    logits = model(pairs)
    return {"loss": F.cross_entropy(logits, labels).item(),
            "accuracy": (logits.argmax(dim=1) == labels).float().mean().item()}


def verify(config, data):
    pairs = torch.from_numpy(data["pairs"][data["train_indices"][:512]])
    labels = torch.from_numpy(data["labels"][data["train_indices"][:512]])
    model = GroupMLP(m=config["m"], d=config["d"], seed=config["initialization_seed"]).double()
    direct = copy.deepcopy(model)
    actual, expected = model(pairs), direct.direct_forward(pairs)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    F.cross_entropy(actual, labels).backward()
    F.cross_entropy(expected, labels).backward()
    for p, q in zip(model.parameters(), direct.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-12, rtol=1e-9)
    result = {"optimized_forward_and_gradients_match_direct": True,
              "parameters": sum(p.numel() for p in model.parameters())}
    assert result["parameters"] == 336*config["d"] + 2*config["m"]*config["d"] + 168*config["m"]
    if config["device"] == "mps":
        assert torch.backends.mps.is_available()
        cpu = GroupMLP(m=config["m"], d=config["d"], seed=config["initialization_seed"])
        gpu = copy.deepcopy(cpu).to("mps")
        out_cpu, out_gpu = cpu(pairs), gpu(pairs.to("mps"))
        torch.testing.assert_close(out_cpu, out_gpu.cpu(), atol=2e-5, rtol=2e-4)
        F.cross_entropy(out_cpu, labels).backward()
        F.cross_entropy(out_gpu, labels.to("mps")).backward()
        for p, q in zip(cpu.parameters(), gpu.parameters()):
            torch.testing.assert_close(p.grad, q.grad.cpu(), atol=2e-5, rtol=2e-3)
        result["mps_matches_cpu_forward_and_gradients"] = True
    return result


def make_plot(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for split, color in [("train", "#2166ac"), ("validation", "#b35806")]:
        steps = [r["step"] for r in rows]
        axes[0].plot(steps, [r[split]["accuracy"] * 100 for r in rows], label=split.capitalize(), color=color)
        axes[1].plot(steps, [r[split]["loss"] for r in rows], label=split.capitalize(), color=color)
    axes[0].set(ylabel="Accuracy (%)", ylim=(0, 102))
    axes[1].set(ylabel="Cross-entropy", yscale="log")
    axes[0].axhline(100/168, color="gray", linestyle=":", linewidth=1)
    for ax in axes:
        ax.set_xlabel("Optimizer updates")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle(r"Learning multiplication in $\mathrm{PSL}_2(\mathbb{F}_7)$")
    fig.savefig(run_dir / "learning_curves.png", dpi=180)
    fig.savefig(run_dir / "learning_curves.pdf")
    plt.close(fig)


def run(args):
    config = json.loads(Path(args.config).read_text())
    if args.steps is not None:
        config["updates"] = args.steps
    if args.device:
        config["device"] = args.device
    torch.set_num_threads(4)
    data, group_checks = make_dataset(config)
    checks = dict(group=group_checks, model=verify(config, data))
    if args.verify_only:
        print(json.dumps(checks, indent=2), flush=True)
        return
    run_dir = Path(args.output)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "metrics.jsonl").exists() and not args.resume:
        raise FileExistsError("Choose a new output directory or resume its checkpoint.")
    device = config["device"]
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS is unavailable; choose CPU explicitly.")
    np.savez_compressed(run_dir / "dataset.npz", **data)
    # Hash the mathematical arrays, independent of archive metadata.
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(np.asarray(data[key]).tobytes())
    dataset_hash = digest.hexdigest()
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "verification.json", checks)
    write_json(run_dir / "environment.json", {"python": platform.python_version(),
               "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
               "device": device, "dataset_sha256": dataset_hash})
    for source in ["train.py", "group_data.py", "requirements.lock"]:
        shutil.copy2(Path(__file__).parent / source, run_dir / source)
    diagnostics = None
    if args.diagnostics_interval:
        from training_diagnostics import MultiplicationDiagnostics
        assert args.diagnostics_interval > 0
        assert args.diagnostics_interval % config["evaluation_interval"] == 0
        assert args.diagnostics_projectors
        shutil.copy2(Path(__file__).parent / "training_diagnostics.py", run_dir / "training_diagnostics.py")
        shutil.copy2(args.diagnostics_projectors, run_dir / "group_projectors.npz")
        write_json(run_dir / "diagnostics_config.json", {
            "interval": args.diagnostics_interval, "device": "cpu", "dtype": "float64",
            "additive_fit_split": "train", "test_evaluated": False,
            "projectors_source": str(Path(args.diagnostics_projectors).resolve()),
            "coefficient_space_dimensions": [18, 36, 49, 64]})
        diagnostics = MultiplicationDiagnostics(data, run_dir / "group_projectors.npz")
    model = GroupMLP(m=config["m"], d=config["d"], seed=config["initialization_seed"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
        betas=tuple(config["betas"]), eps=config["eps"], weight_decay=config["weight_decay"], foreach=False)
    start_step = 0
    if args.resume:
        # Load on CPU so Adam's scalar step counters remain on CPU. load_state_dict
        # moves model weights and optimizer moment arrays to parameter devices.
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        assert state["dataset_sha256"] == dataset_hash
        for key in config:
            if key not in {"updates", "device", "evaluation_interval", "checkpoint_interval"}:
                assert config[key] == state["config"][key], key
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        assert config["updates"] > start_step
        assert all(int(value["step"]) == start_step for value in optimizer.state.values())
        assert all(value["step"].device.type == "cpu" for value in optimizer.state.values())
        write_json(run_dir / "resume_verification.json", {
            "checkpoint_step": start_step, "optimizer_steps": [int(v["step"]) for v in optimizer.state.values()],
            "optimizer_step_devices": [str(v["step"].device) for v in optimizer.state.values()],
            "optimizer_moment_devices": [str(v["exp_avg"].device) for v in optimizer.state.values()],
            "dataset_sha256": dataset_hash, "scientific_configuration_matches": True})
    splits = {}
    for split in ["train", "validation"]:
        idx = data[split + "_indices"]
        splits[split] = (torch.from_numpy(data["pairs"][idx]).to(device),
                         torch.from_numpy(data["labels"][idx]).to(device))
    train_pairs, train_labels = splits["train"]
    synchronize(device)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    status = {"state": "running", "pid": os.getpid(), "started_utc": started_utc, "target_updates": config["updates"],
              "step": start_step, "initial_step": start_step,
              "resume_from": str(Path(args.resume).resolve()) if args.resume else None,
              "device": device, "test_evaluated": False}
    write_json(run_dir / "status.json", status)
    checkpoint(run_dir / f"checkpoint_{start_step:06d}.pt", model, optimizer, start_step, config, dataset_hash)
    last_time, last_step = started, start_step
    def evaluate_diagnostics(step):
        diagnostic_row = diagnostics.evaluate(model, step)
        with (run_dir / "diagnostics.jsonl").open("a") as diagnostic_log:
            diagnostic_log.write(json.dumps(diagnostic_row)+"\n")
        write_json(run_dir / "diagnostics_status.json", diagnostic_row)
        status["diagnostics_step"] = step

    with (run_dir / "metrics.jsonl").open("a", buffering=1) as log:
        def evaluate(step):
            nonlocal last_time, last_step
            row = {"step": step, **{name: metrics(model, *values) for name, values in splits.items()}}
            row["weight_norm"] = math.sqrt(sum(p.detach().square().sum().item() for p in model.parameters()))
            row["gradient_norm"] = math.sqrt(sum(p.grad.detach().square().sum().item() for p in model.parameters() if p.grad is not None))
            if diagnostics and (step % args.diagnostics_interval == 0 or step == config["updates"]):
                evaluate_diagnostics(step)
            synchronize(device)
            now = time.perf_counter()
            row["elapsed_seconds"] = now - started
            row["seconds_per_update_since_previous_log"] = (now-last_time)/(step-last_step) if step > last_step else None
            last_time, last_step = now, step
            if not all(math.isfinite(row[name]["loss"]) for name in splits):
                raise FloatingPointError("Non-finite loss")
            log.write(json.dumps(row) + "\n")
            status.update(step=step, elapsed_seconds=row["elapsed_seconds"], metrics=row)
            write_json(run_dir / "status.json", status)
            if step % 1000 == 0 or step == config["updates"]:
                print(json.dumps(row), flush=True)
            return row
        try:
            if diagnostics and start_step:
                evaluate_diagnostics(start_step)
            if start_step == 0:
                evaluate(0)
            for step in range(start_step+1, config["updates"]+1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(train_pairs), train_labels)
                loss.backward()
                optimizer.step()
                if step % config["evaluation_interval"] == 0 or step == config["updates"]:
                    final_metrics = evaluate(step)
                if step % config["checkpoint_interval"] == 0 or step == config["updates"]:
                    checkpoint(run_dir / f"checkpoint_{step:06d}.pt", model, optimizer, step, config, dataset_hash)
            synchronize(device)
            status.update(state="completed", elapsed_seconds=time.perf_counter()-started,
                          completed_utc=datetime.now(timezone.utc).isoformat())
            write_json(run_dir / "status.json", status)
            write_json(run_dir / "summary.json", {**status, "final_metrics": final_metrics,
                "parameters": sum(p.numel() for p in model.parameters()),
                "split_sizes": {k: len(data[k+"_indices"]) for k in ["train", "validation", "test"]}})
        except BaseException as exc:
            status.update(state="failed", error=repr(exc), elapsed_seconds=time.perf_counter()-started)
            write_json(run_dir / "status.json", status)
            raise
    make_plot(run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--output", default="runs/pilot_10k_seed0")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--resume")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--diagnostics-interval", type=int)
    parser.add_argument("--diagnostics-projectors")
    run(parser.parse_args())
