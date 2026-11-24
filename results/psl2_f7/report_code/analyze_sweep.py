"""Measure the completed seed-sweep checkpoints on the fixed validation split."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "mit-18.657-final-project-main"))

from analyze import average_projector, build_actions, corrected_basis, represented_actions, representation_error


def features(checkpoint):
    weights = {name: value.double().numpy() for name, value in checkpoint["model"].items()}
    left, right = weights["E_left"], weights["E_right"]
    width = left.shape[1]
    return {
        "left_embedding": left,
        "right_embedding": right,
        "effective_left": left @ weights["W"][:width],
        "effective_right": right @ weights["W"][width:],
        "output": weights["U"].T,
    }


def correct(L, R, U, g, h, labels):
    scores = np.maximum(L[g] + R[h], 0) @ U.T
    return int(np.count_nonzero(scores.argmax(axis=1) == labels))


def recover(feature, side, actions, characters, energy):
    vectors, values, _ = np.linalg.svd(feature - feature.mean(axis=0), full_matrices=False)
    cumulative = np.cumsum(values**2) / np.sum(values**2)
    rank = int(np.searchsorted(cumulative, energy) + 1)
    subspace = vectors[:, :rank]
    projector = subspace @ subspace.T
    averaged = projector
    if side in ("left", "both"):
        averaged = average_projector(averaged, actions.left_orbits)
    if side in ("right", "both"):
        averaged = average_projector(averaged, actions.right_orbits)
    basis, threshold_gap = corrected_basis(averaged)
    residual = float(np.sqrt(max(0, 1 - np.sum(projector * averaged) / rank)))
    left, right = represented_actions(basis, actions)
    reps = {"left": left, "right": right}
    if side != "both":
        reps = {side: reps[side]}
    multiplicities, errors = {}, {}
    for name, rep in reps.items():
        traces = np.trace(rep, axis1=1, axis2=2)
        counts = characters.conj() @ traces / len(traces)
        np.testing.assert_allclose(counts, counts.real.round(), atol=1e-10)
        multiplicities[name] = counts.real.round().astype(int).tolist()
        errors[name] = representation_error(rep, actions.table)
        assert errors[name] < 1e-10
    return {
        "svd_rank": rank,
        "retained_energy": float(cumulative[rank - 1]),
        "recovered_rank": basis.shape[1],
        "raw_subspace_translation_residual": residual,
        "averaged_projector_threshold_gap": threshold_gap,
        "multiplicities": multiplicities,
        "maximum_normalized_group_law_error": errors,
    }


def main():
    with np.load(ROOT / "original_base" / "dataset.npz") as source:
        data = dict(source)
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(data[key].tobytes())
    dataset_sha256 = digest.hexdigest()
    actions = build_actions(data["table"])
    with np.load(ROOT / "character_basis.npz") as ref:
        characters = ref["characters"]
        dimensions = ref["dimensions"].tolist()
        np.testing.assert_array_equal(actions.inverse, ref["inverse"])
    with np.load(ROOT / "group_projectors.npz") as ref:
        projectors = dict(zip((6, 7), ref["projectors"][1:3]))
    g, h = data["pairs"][data["validation_indices"]].T
    labels = data["table"][g, h]
    sides = {
        "left_embedding": "left", "right_embedding": "right",
        "effective_left": "left", "effective_right": "right", "output": "both",
    }

    def measure(name, checkpoint_path, source):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        assert checkpoint["dataset_sha256"] == dataset_sha256
        step = checkpoint["step"]
        assert all(int(v["step"]) == step for v in checkpoint["optimizer"]["state"].values())
        config = checkpoint["config"]
        F = features(checkpoint)
        tensors = tuple(F[key] for key in ("effective_left", "effective_right", "output"))
        n_correct = correct(*tensors, g, h, labels)
        row = {
            "run": name, "source": source, "step": step,
            "initialization_seed": config["initialization_seed"],
            "expansion_seed": config.get("expansion_seed"),
            "validation_correct": n_correct, "validation_count": len(labels),
        }
        if n_correct / len(labels) >= 0.99:
            row["multiplicity_extraction"] = {
                str(energy): {key: recover(F[key], sides[key], actions, characters, energy) for key in F}
                for energy in (0.99, 0.999)
            }
            for dimension, projector in projectors.items():
                row[f"only_{dimension}_validation_correct"] = correct(
                    *(projector @ x for x in tensors), g, h, labels
                )
                row[f"remove_{dimension}_validation_correct"] = correct(
                    *(x - projector @ x for x in tensors), g, h, labels
                )
        return row

    runs = []
    with ZipFile(PROJECT / "psl2_f7_reproducible_2026-11-15.zip") as archive:
        historical = (
            "m64_d32_1m_seed0", "goal_expand_m128_d64_20k_seed17",
            "expanded_m128_d64_continue_100k_seed17",
        )
        for name in historical:
            source = f"psl2_f7_reproducible/checkpoints/{name}.pt"
            runs.append(measure(name, io.BytesIO(archive.read(source)), source))
    for file in sorted(ROOT.glob("*/status.json")):
        status = json.loads(file.read_text())
        if status["state"] != "completed":
            continue
        path = file.parent / f"checkpoint_{status['step']:07d}.pt"
        if not path.exists():
            path = file.parent / f"checkpoint_{status['step']:06d}.pt"
        row = measure(file.parent.name, path, str(path.relative_to(ROOT)))
        assert row["step"] == status["step"]
        runs.append(row)

    result = {
        "dataset_sha256": dataset_sha256, "device": "cpu", "dtype": "float64",
        "character_dimensions_in_order": dimensions,
        "minimum_accuracy_for_multiplicity_extraction": 0.99,
        "reserved_test_evaluated": False, "runs": runs,
    }
    output = ROOT / "representation_summary.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output)
    for row in runs:
        count, n = row["validation_correct"], row["validation_count"]
        print(f"{row['run']}: {count}/{n} ({count/n:.2%})")
        if "multiplicity_extraction" in row:
            for key, values in row["multiplicity_extraction"]["0.99"].items():
                print(f"    {key}: {values['multiplicities']}")
            for dimension in projectors:
                for condition in ("only", "remove"):
                    key = f"{condition}_{dimension}_validation_correct"
                    print(f"    {key}: {row[key]}/{n}")


if __name__ == "__main__":
    main()
