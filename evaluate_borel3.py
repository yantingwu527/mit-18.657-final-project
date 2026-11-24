"""Independent CPU float64 scoring and validation-only checkpoint selection."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from analyze_borel3 import digest_data


def score(checkpoint, data, splits):
    weights = checkpoint["model"]
    if "E" in weights:
        left = right = weights["E"].double()
    else:
        left, right = (weights[key].double() for key in ("E_left", "E_right"))
    hidden, output = weights["W"].double(), weights["U"].double()
    scores = {}
    with torch.inference_mode():
        for split in splits:
            indices = data[split + "_indices"]
            total_loss, correct = 0.0, 0
            for start in range(0, len(indices), 512):
                selected = indices[start:start + 512]
                pairs = torch.from_numpy(data["pairs"][selected])
                target = torch.from_numpy(data["labels"][selected])
                encoded = torch.cat((left[pairs[:, 0]], right[pairs[:, 1]]), dim=1)
                logits = torch.relu(encoded @ hidden) @ output
                correct += int((logits.argmax(dim=1) == target).sum())
                total_loss += F.cross_entropy(logits, target, reduction="sum").item()
            scores[split] = {"correct": correct, "count": len(indices),
                             "accuracy": correct / len(indices), "loss": total_loss / len(indices)}
    return scores


def evaluate(directory, fixed_final=False, include_test=False):
    status = json.loads((directory / "status.json").read_text())
    if status["state"] != "completed":
        raise ValueError("Complete the fixed training budget before final checkpoint selection.")
    if fixed_final and include_test:
        raise ValueError("Use validation-selected evaluation for the reserved test split.")
    with np.load(directory / "dataset.npz", allow_pickle=False) as archive:
        data = dict(archive)
    digest = digest_data(data)
    if fixed_final:
        checkpoint_path = directory / f"checkpoint_{status['step']:07d}.pt"
        selection = {"rule": "Fixed final step", "step": status["step"], "test_used_for_selection": False}
    else:
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        best = max(rows, key=lambda row: (row["validation"]["accuracy"], -row["validation"]["loss"]))
        source = directory / "checkpoint_best.pt"
        state = torch.load(source, map_location="cpu", weights_only=True)
        if state["step"] != best["step"]:
            raise ValueError("Saved best checkpoint does not match the validation-only selection.")
        sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        checkpoint_path = directory / "checkpoint_selected.pt"
        if checkpoint_path.exists():
            if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != sha256:
                raise FileExistsError("A different checkpoint was already frozen for testing.")
        else:
            shutil.copy2(source, checkpoint_path)
        selection = {
            "rule": "Highest validation accuracy, then lowest validation cross entropy over the completed run",
            "step": best["step"], "checkpoint_sha256": sha256,
            "validation_at_selection": best["validation"], "test_used_for_selection": False,
        }
        (directory / "test_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["dataset_sha256"] == digest
    splits = ("train", "validation", "test") if include_test else ("train", "validation")
    result = {
        "checkpoint": {"file": checkpoint_path.name, "step": checkpoint["step"]},
        "selection": selection, "dataset_sha256": digest, "device": "cpu", "dtype": "float64",
        "forward": "Direct operand lookup, concatenation, W, ReLU, U",
        **score(checkpoint, data, splits),
    }
    filename = "independent_evaluation.json" if fixed_final else (
        "test_evaluation.json" if include_test else "selected_validation_evaluation.json"
    )
    (directory / filename).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if include_test:
        status.update(test_evaluated=True, test_checkpoint_step=checkpoint["step"], test_evaluation_file=filename)
        (directory / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--fixed-final", action="store_true")
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.run_directory, args.fixed_final, args.include_test)


if __name__ == "__main__":
    main()
