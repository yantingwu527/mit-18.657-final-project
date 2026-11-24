"""Apply left-only and two-sided corrections to one shared S5 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path, required=True, help="Directory containing the original analyze.py")
    parser.add_argument("--step", type=int)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive.resolve()))
    from analyze import (
        action_kernel,
        build_actions,
        build_reference,
        extract_feature,
        load_checkpoint,
        represented_actions,
        representation_error,
    )

    metadata = json.loads((args.run / "metadata.json").read_text())
    if metadata["group"] != "S5" or metadata["embedding"] != "shared":
        raise ValueError("Expected a shared S5 run")
    step = metadata["steps"] if args.step is None else args.step
    checkpoint = args.run / "checkpoints" / f"step_{step:07d}.pt"
    actual_step, weights = load_checkpoint(checkpoint)
    assert step == actual_step
    feature = weights["embed_shared.weight"].astype(np.float64)
    table = np.asarray(metadata["table"])
    size = len(table)
    actions = build_actions(table)
    reference = build_reference("S5", np.asarray(metadata["label_to_canonical"]), actions.right_orbits)
    rank_cap = min(size // 2, size - 2)
    metrics, both, one = extract_feature(
        feature, actions, np.random.default_rng(0).permutation(size), 0.99, rank_cap, "left"
    )
    rank = metrics["rank"]
    energy = metrics["retained_energy"]
    left_only, _ = represented_actions(one, actions)
    both_left, both_right = represented_actions(both, actions)
    bases = {"left_only": one, "two_sided": both}
    left_actions = {"left_only": left_only, "two_sided": both_left}
    corrections = {}
    for name, flag in (("left_only", "side_"), ("two_sided", "")):
        matrix = left_actions[name]
        multiplicities = reference.characters.T @ np.trace(matrix, axis1=1, axis2=2) / size
        counts = np.rint(multiplicities).astype(int)
        np.testing.assert_allclose(multiplicities, counts, atol=1e-10)
        corrected_rank = bases[name].shape[1]
        assert int(counts @ reference.dimensions) == corrected_rank
        assert np.all(counts >= 0)
        defect = representation_error(matrix, table)
        assert defect < 1e-10
        kernel = action_kernel(matrix).tolist()
        distance = metrics[flag + "projector_distance"]
        retained = metrics[flag + "corrected_energy"]
        corrections[name] = {
            "rank": corrected_rank,
            "normalized_projector_distance": distance,
            "frobenius_projector_distance": distance * np.sqrt(rank + corrected_rank),
            "retained_energy": retained,
            "energy_loss_percentage_points": 100 * (energy - retained),
            "threshold_gap": metrics[flag + "threshold_gap"],
            "left_multiplicities": {irrep: int(k) for irrep, k in zip(reference.names, counts) if k},
            "left_kernel_labels": kernel,
            "left_faithful": kernel == [actions.identity],
            "left_group_law_defect": defect,
        }

    b1, b2 = one, both
    result = {
        "step": step,
        "checkpoint_sha256": digest(checkpoint),
        "source_sha256": {name: digest(args.archive / name) for name in ("train.py", "groups.py", "analyze.py")},
        "svd_rank": rank,
        "svd_retained_energy": energy,
        "corrections": corrections,
        "left_only_basis_outside_two_sided_norm": float(np.linalg.norm(b1 - b2 @ (b2.T @ b1))),
        "two_sided_basis_outside_left_only_norm": float(np.linalg.norm(b2 - b1 @ (b1.T @ b2))),
    }
    report = json.dumps(result, indent=2) + "\n"
    if args.save:
        target = args.run / f"corrections_{step:07d}"
        target.mkdir(exist_ok=True)
        (target / "summary.json").write_text(report)
        np.savez_compressed(
            target / "actions.npz",
            left_only_basis=one,
            two_sided_basis=both,
            left_only_left_action=left_only,
            two_sided_left_action=both_left,
            two_sided_right_action=both_right,
        )
    print(report, end="")


if __name__ == "__main__":
    main()
