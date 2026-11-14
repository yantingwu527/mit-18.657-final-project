"""Export final weights, diagnostics, and plots from one completed run."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import torch


def first_observed_99(rows: list[dict[str, str]], column: str) -> int | None:
    return next((int(row["step"]) for row in rows if float(row[column]) >= 0.99), None)


def final_rows(path: Path, step: int) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["step"]) == step]
    if not rows:
        raise ValueError(f"{path} must include step {step}.")
    return rows


def export(run_dir: Path, output: Path) -> None:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    final_step = metadata["steps"]
    with (run_dir / "metrics.csv").open(newline="") as handle:
        metrics = list(csv.DictReader(handle))
    analysis = json.loads((run_dir / "analysis_summary.json").read_text())
    if int(metrics[-1]["step"]) != final_step or analysis["steps_analyzed"][-1] != final_step:
        raise ValueError("Training and checkpoint analysis must reach the configured final step.")

    final = metrics[-1]
    summary = {
        "group": metadata["group"],
        "steps": final_step,
        "train_count": metadata["train_count"],
        "heldout_count": metadata["heldout_count"],
        "train_accuracy": float(final["train_accuracy"]),
        "heldout_accuracy": float(final["heldout_accuracy"]),
        "train_loss": float(final["train_loss"]),
        "heldout_loss": float(final["heldout_loss"]),
        "first_observed_train_99_step": first_observed_99(metrics, "train_accuracy"),
        "first_observed_heldout_99_step": first_observed_99(metrics, "heldout_accuracy"),
        "analysis": {key: value for key, value in analysis.items() if key != "steps_analyzed"},
    }
    final_logits = final_rows(run_dir / "logits_characters.csv", final_step)
    final_energy = final_rows(run_dir / "irrep_energy.csv", final_step)
    summary["final_logit_fit"] = {
        name: float(final_logits[0][name])
        for name in ("relative_residual", "heldout_relative_residual", "centered_mae",
                     "centered_mse", "identity_margin")
    }
    summary["selected_logit_characters"] = [
        row["irrep"] for row in final_logits if row["selected"] == "True"
    ]

    checkpoint = torch.load(
        run_dir / "checkpoints" / f"step_{final_step:07d}.pt",
        map_location="cpu", weights_only=True,
    )
    if checkpoint["step"] != final_step:
        raise ValueError("The model weights must be from the configured final step.")

    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for name, rows in (("final_logit_characters.csv", final_logits),
                       ("final_irrep_energy.csv", final_energy)):
        with (output / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for name in ("metadata.json", "extracted_representations.npz", "accuracy.png",
                 "irrep_energy.png", "blind_extraction.png", "logit_characters.png"):
        shutil.copy2(run_dir / name, output / name)
    weights = {name: tensor.numpy() for name, tensor in checkpoint["model"].items()}
    np.savez_compressed(output / "model_weights.npz", step=final_step, **weights)
    print(f"Exported {metadata['group']} to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    export(args.run_directory, args.output_directory)


if __name__ == "__main__":
    main()
