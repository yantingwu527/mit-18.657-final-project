"""Independently score a fixed shared-embedding checkpoint in CPU float64."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F


def select_expanded_checkpoint(root):
    """Freeze the validation-selected checkpoint before reading test predictions."""
    stage = root / "expanded"
    if json.loads((root / "status.json").read_text())["state"] != "completed":
        raise ValueError("Complete the training route before reserved-test checkpoint selection.")
    rows = [json.loads(line) for line in (stage / "metrics.jsonl").read_text().splitlines() if line.strip()]
    best = max(rows, key=lambda row: (row["validation"]["accuracy"], -row["validation"]["loss"]))
    source = stage / "checkpoint_best.pt"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint["step"] != best["step"]:
        raise ValueError("The saved best checkpoint disagrees with validation selection.")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    frozen = stage / "checkpoint_selected.pt"
    if frozen.exists():
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != digest:
            raise FileExistsError("A different test checkpoint was already frozen.")
    else:
        shutil.copy2(source, frozen)
    selection = {
        "rule": "Highest validation accuracy, then lowest validation loss over the completed expanded stage",
        "step": best["step"], "checkpoint_sha256": digest,
        "validation_at_selection": best["validation"],
        "test_used_for_selection": False,
    }
    (root / "test_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return frozen, selection


def evaluate_checkpoint(path, include_test=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    with np.load(path.parent / "dataset.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(np.asarray(data[key]).tobytes())
    assert digest.hexdigest() == checkpoint["dataset_sha256"]
    weights = checkpoint["model"]
    assert set(weights) == {"E", "W", "U"}, "Expected one shared embedding and two linear maps."
    embedding, hidden, output = (weights[key].double() for key in ("E", "W", "U"))
    assert hidden.shape == (2 * embedding.shape[1], output.shape[0])
    result = {
        "checkpoint": {"stage": path.parent.name, "file": path.name, "step": checkpoint["step"]},
        "dtype": "float64", "device": "cpu", "dataset_sha256": digest.hexdigest(),
        "forward": "Concatenate two lookups in the same E, multiply W, ReLU, multiply U",
        "parameter_count": sum(value.numel() for value in weights.values()),
    }
    for split in ("train", "validation", "test") if include_test else ("train", "validation"):
        indices = data[split + "_indices"]
        total_loss, correct = 0.0, 0
        with torch.inference_mode():
            for start in range(0, len(indices), 512):
                batch = indices[start:start + 512]
                pairs = torch.from_numpy(data["pairs"][batch])
                target = torch.from_numpy(data["labels"][batch])
                inputs = torch.cat((embedding[pairs[:, 0]], embedding[pairs[:, 1]]), dim=1)
                logits = torch.relu(inputs @ hidden) @ output
                total_loss += F.cross_entropy(logits, target, reduction="sum").item()
                correct += int((logits.argmax(dim=1) == target).sum())
        result[split] = {
            "loss": total_loss / len(indices), "correct": correct,
            "total": len(indices), "accuracy": correct / len(indices),
        }
    return result


def irrep_ablations(path):
    """Keep or remove each known coefficient block, scoring validation pairs only."""
    from analyze import build_actions, psl2_reference

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    with np.load(path.parent / "dataset.npz", allow_pickle=False) as data:
        table = data["table"]
        indices = data["validation_indices"]
        pairs = data["pairs"][indices]
        target = data["labels"][indices]
    actions = build_actions(table)
    reference = psl2_reference(table, actions.right_orbits)
    embedding, hidden, output = (checkpoint["model"][key].double().numpy() for key in ("E", "W", "U"))
    d = embedding.shape[1]
    features = (embedding @ hidden[:d], embedding @ hidden[d:], output.T)

    def correct(projector):
        left, right, unembed = (projector @ feature for feature in features)
        logits = np.maximum(left[pairs[:, 0]] + right[pairs[:, 1]], 0) @ unembed.T
        return int(np.count_nonzero(logits.argmax(axis=1) == target))

    identity = np.eye(len(table))
    return {
        "split": "validation", "total": len(target), "step": checkpoint["step"],
        "baseline_correct": correct(identity),
        "intervention": "Apply the same known label-space coefficient projector to both effective inputs and output",
        "components": [
            {"irrep": name, "real_irrep_dimension": int(dimension),
             "coefficient_space_rank": int(round(np.trace(projector))),
             "keep_only_correct": correct(projector), "remove_correct": correct(identity - projector)}
            for name, dimension, projector in zip(reference.names, reference.dimensions, reference.projectors)
            if name != "trivial"
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--select-expanded-best", type=Path, metavar="RUN_ROOT")
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--irrep-ablations", action="store_true", help="Intervene on known blocks and score validation only")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selection-rule", default="Fixed checkpoint specified by the caller")
    args = parser.parse_args()
    torch.set_num_threads(4)
    selection = None
    if args.select_expanded_best:
        if args.checkpoint:
            parser.error("Specify either a fixed checkpoint or --select-expanded-best.")
        args.checkpoint, selection = select_expanded_checkpoint(args.select_expanded_best)
        filename = "test_evaluation.json" if args.include_test else "validation_evaluation.json"
        args.output = args.output or args.select_expanded_best / filename
    elif args.checkpoint is None:
        parser.error("A checkpoint or --select-expanded-best is required.")
    result = evaluate_checkpoint(args.checkpoint, args.include_test)
    result["selection_rule"] = selection["rule"] if selection else args.selection_rule
    if selection:
        result["selection"] = selection
    if args.irrep_ablations:
        result["irrep_ablations"] = irrep_ablations(args.checkpoint)
    content = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    if args.select_expanded_best and args.include_test:
        status_path = args.select_expanded_best / "status.json"
        status = json.loads(status_path.read_text())
        status.update(test_evaluated=True, test_checkpoint_step=result["checkpoint"]["step"],
                      test_evaluation_file=str(args.output.name))
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(content, end="")


if __name__ == "__main__":
    main()
