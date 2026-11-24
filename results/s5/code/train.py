"""Train a bias-free ReLU MLP on randomly relabeled group composition."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from groups import composition_table, relabel_table, split_pairs


SETTINGS = {
    "C5": (0.60, 500, 32, 32),
    "C113": (0.30, 250_000, 256, 128),
    "S5": (0.40, 250_000, 256, 128),
}


class CompositionMLP(nn.Module):
    def __init__(
        self, order: int, embedding_dim: int, hidden_dim: int, *, embedding: str = "separate"
    ):
        super().__init__()
        if embedding not in {"separate", "shared"}:
            raise ValueError(f"Invalid embedding mode {embedding!r}.")
        self.embed_left = nn.Embedding(order, embedding_dim)
        self.embed_right = nn.Embedding(order, embedding_dim)
        self.hidden = nn.Linear(2 * embedding_dim, hidden_dim, bias=False)
        self.unembed = nn.Linear(hidden_dim, order, bias=False)
        for layer in (self.embed_left, self.embed_right, self.hidden, self.unembed):
            # Match the published initialization scale, accounting for nn.Linear storage.
            fan_in = layer.weight.shape[1]
            nn.init.normal_(layer.weight, std=fan_in ** -0.5)

        # Give paired runs identical initial A, B, U and left embeddings.
        self.embedding = embedding
        if embedding == "shared":
            self.embed_shared = self.embed_left
            del self.embed_left, self.embed_right

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # The first maps are independent; compute each once per group element.
        left_weight, right_weight = self.hidden.weight.chunk(2, dim=1)
        if self.embedding == "shared":
            left_embeddings = right_embeddings = self.embed_shared.weight
        else:
            left_embeddings = self.embed_left.weight
            right_embeddings = self.embed_right.weight
        left = F.linear(left_embeddings, left_weight)
        right = F.linear(right_embeddings, right_weight)
        return self.unembed(torch.relu(F.embedding(a, left) + F.embedding(b, right)))


def data_for(table: np.ndarray, indices: np.ndarray, device: torch.device) -> tuple:
    a, b = np.divmod(indices, len(table))
    return tuple(torch.as_tensor(x, device=device) for x in (a, b, table[a, b]))


@torch.no_grad()
def evaluate(model: CompositionMLP, data: tuple) -> tuple[float, float]:
    a, b, target = data
    scores = model(a, b)
    return F.cross_entropy(scores, target).item(), (scores.argmax(dim=1) == target).float().mean().item()


def save_checkpoint(path: Path, step: int, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    # Write atomically so the analyzer only encounters complete checkpoints.
    partial = path.with_suffix(".tmp")
    torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, partial)
    partial.replace(path)


def run(args: argparse.Namespace) -> None:
    fraction, default_steps, embedding_dim, hidden_dim = SETTINGS[args.group]
    embedding_dim = embedding_dim if args.embedding_dim is None else args.embedding_dim
    hidden_dim = hidden_dim if args.hidden_dim is None else args.hidden_dim
    steps = default_steps if args.steps is None else args.steps
    if embedding_dim <= 0 or hidden_dim <= 0:
        raise ValueError("Embedding dimension and hidden width must be positive.")
    if steps <= 0 or args.log_every <= 0 or args.checkpoint_every <= 0:
        raise ValueError("Steps and logging/checkpoint intervals must be positive.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    table, label_to_canonical = relabel_table(composition_table(args.group), args.label_seed)
    train_indices, heldout_indices = split_pairs(len(table), fraction, args.split_seed)
    train_data = data_for(table, train_indices, device)
    heldout_data = data_for(table, heldout_indices, device)
    model = CompositionMLP(len(table), embedding_dim, hidden_dim, embedding=args.embedding).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    lr = 0.001
    betas = (0.9, 0.98)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=betas, weight_decay=args.weight_decay,
        fused=device.type == "cuda",
        foreach=device.type == "mps",
    )

    output = args.output
    check_dir = output / "checkpoints"
    check_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "metadata.json"
    metrics_path = output / "metrics.csv"
    metadata = {
        "group": args.group, "order": len(table), "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim, "embedding": args.embedding, "parameter_count": parameter_count,
        "train_fraction": fraction,
        "train_count": len(train_indices), "heldout_count": len(heldout_indices),
        "seed": args.seed, "label_seed": args.label_seed, "split_seed": args.split_seed,
        "weight_decay": args.weight_decay, "learning_rate": lr, "betas": list(betas),
        "steps": steps, "device": str(device), "torch_version": str(torch.__version__),
        "label_to_canonical": label_to_canonical.tolist(), "table": table.tolist(),
        "train_pair_indices": train_indices.tolist(),
    }
    if args.resume:
        previous = json.loads(metadata_path.read_text())
        previous.setdefault("embedding", "separate")
        if previous["embedding"] == "separate":
            old_order = previous["order"]
            old_dim = previous["embedding_dim"]
            old_width = previous["hidden_dim"]
            previous.setdefault(
                "parameter_count", 2 * old_order * old_dim + 2 * old_dim * old_width + old_order * old_width,
            )
        if metadata != previous:
            raise ValueError("Resume requires the same group, training settings, and device.")
        latest = sorted(check_dir.glob("step_*.pt"))[-1]
        checkpoint = torch.load(latest, map_location=device, weights_only=True)
        first_step = checkpoint["step"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        # Drop observations after the last saved model before restarting.
        with metrics_path.open(newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = reader.fieldnames
            rows = [row for row in reader if int(row["step"]) < first_step]
        with metrics_path.open("w", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        if metadata_path.exists():
            raise FileExistsError(f"{output} already has a run. Use --resume or a fresh --output.")
        first_step = 0
        metadata_path.write_text(json.dumps(metadata, separators=(",", ":")) + "\n")

    a, b, target = train_data
    fields = ("step", "train_loss", "train_accuracy", "heldout_loss", "heldout_accuracy")
    early_steps = {0, 1, 10, 50, 100, 250, 500}
    with metrics_path.open("a", newline="", buffering=1) as handle:
        writer = csv.writer(handle)
        if not args.resume:
            writer.writerow(fields)
        for step in range(first_step, steps + 1):
            save = step in early_steps or step == steps or step % args.checkpoint_every == 0
            if save:
                save_checkpoint(check_dir / f"step_{step:07d}.pt", step, model, optimizer)
            if save or step % args.log_every == 0:
                train_loss, train_accuracy = evaluate(model, train_data)
                heldout_loss, heldout_accuracy = evaluate(model, heldout_data)
                writer.writerow((step, train_loss, train_accuracy, heldout_loss, heldout_accuracy))
                if not np.isfinite(train_loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}.")
                if save:
                    print(
                        f"{args.group} step {step:>7,}/{steps:,} | "
                        f"train {train_accuracy:.2%} | held-out {heldout_accuracy:.2%}",
                        flush=True,
                    )
            if step < steps:
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(a, b), target)
                loss.backward()
                optimizer.step()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=SETTINGS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--embedding", choices=("separate", "shared"), default="separate")
    parser.add_argument("--embedding-dim", type=int)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--label-seed", type=int, default=4)
    parser.add_argument("--split-seed", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
