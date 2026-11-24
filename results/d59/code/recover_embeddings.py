"""Extract real actions from the raw D59 lookup tables of a saved model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from reference import build_reference


def average_projector(projector, orbit_ids):
    """Average entries along simultaneous translations of their row and column."""
    means = np.bincount(orbit_ids.ravel(), weights=projector.ravel()) / len(projector)
    return means[orbit_ids]


def projection_energy(features, basis):
    return float(np.linalg.norm(basis.T @ features) ** 2 / np.linalg.norm(features) ** 2)


def identify_action(matrices, table, reference):
    rank = matrices.shape[1]
    if rank:
        law_error = max(
            np.linalg.norm(matrix @ matrices - matrices[products], axis=(1, 2)).max()
            for matrix, products in zip(matrices, table)
        ) / np.sqrt(rank)
        if law_error >= 1e-10:
            raise ValueError(f"Recovered action fails the multiplication check: {law_error}")
        distance = np.linalg.norm(matrices - np.eye(rank), axis=(1, 2)) / np.sqrt(rank)
        kernel = np.flatnonzero(distance < 1e-7).tolist()
    else:
        law_error = 0.0
        kernel = list(range(len(table)))
    traces = np.trace(matrices, axis1=1, axis2=2)
    multiplicities = reference["characters"].T @ traces / len(table)
    counts = np.rint(multiplicities).astype(int)
    np.testing.assert_allclose(multiplicities, counts, atol=1e-10)
    assert int(counts @ reference["dimensions"]) == rank and np.all(counts >= 0)
    return {
        "multiplicities": {name: int(count) for name, count in zip(reference["names"], counts) if count},
        "kernel_element_labels": kernel,
        "jointly_faithful": kernel == [reference["identity"]],
        "max_normalized_multiplication_defect": float(law_error),
    }


def recover(features, table, reference, corrections, output, feature_name):
    centered = features - features.mean(axis=0)
    size = len(table)
    vectors, values, _ = np.linalg.svd(centered, full_matrices=False)
    cumulative_energy = np.cumsum(values**2)
    rank = 0
    if cumulative_energy[-1] > 0:
        target_rank = int(np.searchsorted(cumulative_energy / cumulative_energy[-1], 0.99)) + 1
        rank = min(target_rank, size // 2, size - 2)
    initial_basis = vectors[:, :rank]
    projector = initial_basis @ initial_basis.T
    inverse = reference["inverse"]
    left_orbits = table[inverse, :]
    right_orbits = table[:, inverse]
    left_average = average_projector(projector, left_orbits)
    right_average = average_projector(projector, right_orbits)
    averages = {
        "left": left_average,
        "right": right_average,
        "both": average_projector(left_average, right_orbits),
    }
    permutations = {"left": table[inverse, :], "right": table.T}
    result = {
        "initial_rank": rank,
        "initial_retained_energy": projection_energy(centered, initial_basis) if rank else 0.0,
        "initial_translation_residual": {
            side: float(np.sqrt(np.clip(1 - np.sum(projector * averages[side]) / rank, 0, 1)))
            if rank else 0.0
            for side in permutations
        },
        "corrections": {},
    }
    for correction in corrections:
        values, vectors = np.linalg.eigh(averages[correction])
        basis = vectors[:, values >= 0.5 - 1e-12]
        corrected_rank = basis.shape[1]
        rank_sum = rank + corrected_rank
        entry = {
            "rank": corrected_rank,
            "retained_energy": projection_energy(centered, basis) if rank else 0.0,
            "normalized_projector_distance": float(
                np.linalg.norm(projector - basis @ basis.T) / np.sqrt(rank_sum)
            ) if rank_sum else 0.0,
            "threshold_gap": float(np.min(np.abs(values - 0.5))),
            "actions": {},
        }
        output[f"{feature_name}_{correction}_basis"] = basis
        for side in permutations if correction == "both" else (correction,):
            matrices = basis.T @ basis[permutations[side]]
            entry["actions"][side] = identify_action(matrices, table, reference)
            output[f"{feature_name}_{correction}_{side}_action"] = matrices
        result["corrections"][correction] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    metadata = json.loads((args.run / "metadata.json").read_text())
    step = metadata["steps"] if args.step is None else args.step
    path = args.run / "checkpoints" / f"step_{step:07d}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["step"] == step
    weights = {name: tensor.double().numpy() for name, tensor in checkpoint["model"].items()}
    shared = "W_shared" in weights
    left, right = (weights["W_shared"], weights["W_shared"]) if shared else (weights["W_x"], weights["W_y"])
    width = left.shape[1]
    table = np.asarray(metadata["table"])
    train_mask = np.zeros(table.size, dtype=bool)
    train_mask[metadata["train_pair_indices"]] = True
    assert train_mask.sum() == metadata["train_count"]
    logits = np.maximum((left @ weights["W"][:width])[:, None] + (right @ weights["W"][width:])[None, :], 0)
    correct = ((logits @ weights["W_U"]).argmax(axis=-1) == table).ravel()
    reference = build_reference(table, metadata["label_to_canonical"])
    source_features = {"shared": (left, ("both", "left", "right"))} if shared else {
        "left": (left, ("left", "both")),
        "right": (right, ("right", "both")),
    }
    matrices = {"step": np.array(step)}
    result = {
        "group": metadata["group"],
        "embedding": "shared" if shared else "separate",
        "step": step,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_correct": int(correct[train_mask].sum()),
        "train_count": int(train_mask.sum()),
        "heldout_correct": int(correct[~train_mask].sum()),
        "heldout_count": int((~train_mask).sum()),
        "svd_energy_target": 0.99,
        "averaged_projector_threshold": 0.5,
        "features": {
            name: recover(feature, table, reference, corrections, matrices, name)
            for name, (feature, corrections) in source_features.items()
        },
    }
    report = json.dumps(result, indent=2) + "\n"
    if args.save:
        target = args.run / f"embedding_extraction_{step:07d}"
        target.mkdir(exist_ok=True)
        np.savez_compressed(target / "actions.npz", **matrices)
        (target / "summary.json").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
