"""Expose selected PSL2 checkpoints to the common representation analyzer."""

import argparse
import json
from pathlib import Path

import numpy as np


def prepare(stage, all_checkpoints=False):
    config = json.loads((stage / "config.json").read_text())
    with np.load(stage / "dataset.npz", allow_pickle=False) as data:
        elements = [tuple(row) for row in data["elements"].reshape(-1, 4)]
        canonical_index = {element: index for index, element in enumerate(sorted(elements))}
        metadata = {
            "group": "PSL2F7", "order": len(elements),
            "embedding_dim": config["d"], "hidden_dim": config["m"], "embedding": "shared",
            "seed": config["initialization_seed"], "label_seed": config["label_seed"],
            "split_seed": config["split_seed"], "train_fraction": config["train_fraction"],
            "train_count": len(data["train_indices"]),
            "heldout_count": len(data["validation_indices"]) + len(data["test_indices"]),
            "label_to_canonical": [canonical_index[element] for element in elements],
            "table": data["table"].tolist(), "train_pair_indices": data["train_indices"].tolist(),
            "validation_pair_indices": data["validation_indices"].tolist(),
            "test_pair_indices": data["test_indices"].tolist(),
            "logit_diagnostic": "Retrospective full-table analysis aligned by the known true product",
        }
    metadata_path = stage / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, separators=(",", ":")) + "\n")
    checkpoints = {
        int(path.stem.removeprefix("checkpoint_")): path
        for path in stage.glob("checkpoint_*.pt")
        if path.stem.removeprefix("checkpoint_").isdigit()
    }
    if not checkpoints:
        raise ValueError(f"No complete checkpoints in {stage}.")
    source = config["source_step"]
    milestones = {
        0, 5_000, 10_000, 20_000, 50_000, 100_000, 125_000, 150_000,
        200_000, 250_000, 500_000, 750_000, 1_000_000,
        source, source + 5_000, source + 20_000, source + 60_000, source + 120_000,
        max(checkpoints),
    }
    selected = checkpoints if all_checkpoints else {s: p for s, p in checkpoints.items() if s in milestones}
    aliases = stage / "checkpoints"
    aliases.mkdir(exist_ok=True)
    for step, path in selected.items():
        target = aliases / f"step_{step:07d}.pt"
        expected = Path("..") / path.name
        if target.is_symlink() and target.readlink() == expected:
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to replace {target}.")
        target.symlink_to(expected)
    print(f"Prepared {len(list(aliases.glob('step_*.pt')))} checkpoint aliases in {stage}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage_directory", type=Path)
    parser.add_argument("--all-checkpoints", action="store_true")
    args = parser.parse_args()
    prepare(args.stage_directory, args.all_checkpoints)


if __name__ == "__main__":
    main()
