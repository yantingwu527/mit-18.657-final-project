"""Recompute report checks from frozen repository weights without changing data."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_data(repo, directory, weight_name):
    sys.path.insert(0, str(repo))
    from analyze import build_actions, model_features

    root = repo / directory
    metadata = json.loads((root / "metadata.json").read_text())
    with np.load(root / weight_name, allow_pickle=False) as archive:
        weights = {name: archive[name].astype(float) for name in archive.files if name != "step"}
    actions = build_actions(np.array(metadata["table"]))
    features = model_features(weights)
    size = metadata["order"]
    left, right = np.divmod(np.arange(size * size), size)
    logits = np.maximum(features["effective_left"][left] + features["effective_right"][right], 0)
    logits = logits @ features["unembed"].T
    logits -= logits.mean(axis=1, keepdims=True)
    products = actions.table[left, right]
    aligned = np.take_along_axis(
        logits, actions.table[actions.inverse[None, :], products[:, None]], axis=1
    )
    train = np.zeros(size * size, dtype=bool)
    train[metadata["train_pair_indices"]] = True
    evaluation = ~train
    if metadata["group"] == "PSL2F7":
        evaluation[:] = False
        evaluation[metadata["validation_pair_indices"]] = True
    return metadata, actions, features, aligned, train, evaluation


def measure(repo, directory, weight_name):
    from analyze import build_reference

    metadata, actions, features, aligned, train, evaluation = model_data(repo, directory, weight_name)
    size = metadata["order"]
    group = metadata["group"]
    scale = np.sqrt(np.mean(aligned[train] ** 2))
    mean_function = aligned[train].mean(axis=0)
    if group.startswith("C"):
        nonclass = 0.0
        class_error = np.linalg.norm(aligned[evaluation] - mean_function) / np.linalg.norm(aligned[evaluation])
        coefficients = np.fft.rfft(mean_function[np.argsort(metadata["label_to_canonical"])]) / size
        scores = np.sqrt(2) * coefficients.real / scale
        scores[0] = coefficients[0].real / scale
        names = ["trivial"] + [f"k={k}" for k in range(1, len(scores))]
    else:
        reference = build_reference(
            group, np.array(metadata["label_to_canonical"]), actions.right_orbits, actions.table
        )
        coefficients = aligned @ reference.characters.conj() / size
        mean_coefficients = coefficients[train].mean(axis=0)
        nonclass = np.sqrt(max(
            0.0, 1 - size * np.linalg.norm(coefficients[evaluation]) ** 2 / np.linalg.norm(aligned[evaluation]) ** 2
        ))
        class_error = np.linalg.norm(coefficients[evaluation] - mean_coefficients) / np.linalg.norm(coefficients[evaluation])
        scores = mean_coefficients.real / scale
        names = reference.logit_names or reference.names
    return {
        "nonclass_percent": float(100 * nonclass),
        "class_percent": float(100 * class_error),
        "train_normalized_signed_scores": {name: float(score) for name, score in zip(names, scores)},
        "selected_at_0.05": [name for name, score in zip(names, scores) if score >= 0.05],
    }, (actions, features)


def interval(scores, constituents):
    return {
        "lower_open": max([0.0] + [value for name, value in scores.items() if name not in constituents]),
        "upper_closed": min(scores[name] for name in constituents),
    }


def raw_shared_corrections(actions, features):
    from analyze import average_projector

    centered = features["embed_shared"] - features["embed_shared"].mean(axis=0, keepdims=True)
    vectors, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    cumulative = np.cumsum(singular_values ** 2) / (singular_values @ singular_values)
    rank = min(int(np.searchsorted(cumulative, 0.99)) + 1, len(centered) // 2)
    basis = vectors[:, :rank]
    projector = basis @ basis.T
    result = {}
    for side, orbits in (("left", actions.left_orbits), ("right", actions.right_orbits)):
        values, corrected = np.linalg.eigh(average_projector(projector, orbits))
        corrected = corrected[:, values >= 0.5 - 1e-12]
        corrected_energy = np.linalg.norm(corrected.T @ centered) ** 2 / np.linalg.norm(centered) ** 2
        distance = np.linalg.norm(projector - corrected @ corrected.T) / np.sqrt(rank + corrected.shape[1])
        result[side] = {
            "initial_rank": rank, "corrected_rank": corrected.shape[1],
            "initial_energy_percent": float(100 * cumulative[rank - 1]),
            "corrected_energy_percent": float(100 * corrected_energy),
            "energy_loss_pp": float(100 * (cumulative[rank - 1] - corrected_energy)),
            "projector_distance": float(distance),
        }
    return result


def audit(repo, pdf):
    sys.path.insert(0, str(repo))
    configurations = {
        "C113 separate": ("results/c113", "model_weights.npz"),
        "S5 separate": ("results/s5", "model_weights.npz"),
        "PSL2(F7) shared 0/17": ("results/psl2_f7_shared/expanded", "final_mlp_weights.npz"),
    }
    measured, fingerprints = {}, {}
    raw_corrections = None
    for name, (directory, weights) in configurations.items():
        measured[name], (actions, features) = measure(repo, directory, weights)
        for filename in ("metadata.json", weights):
            relative = str(Path(directory) / filename)
            fingerprints[relative] = sha256(repo / relative)
        if name == "PSL2(F7) shared 0/17":
            raw_corrections = raw_shared_corrections(actions, features)
    circular_left = {f"k={k}" for k in (2, 3, 8, 12, 25, 40, 44)}
    intervals = {
        "C113 separate raw left": interval(measured["C113 separate"]["train_normalized_signed_scores"], circular_left),
        "C113 separate raw right": interval(measured["C113 separate"]["train_normalized_signed_scores"], circular_left - {"k=8"}),
        "S5 separate raw left/right": interval(measured["S5 separate"]["train_normalized_signed_scores"], {"sign", "standard"}),
        "PSL2(F7) shared effective/output": interval(measured["PSL2(F7) shared 0/17"]["train_normalized_signed_scores"], {"7d"}),
    }
    return {
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "source_pdf": {"filename": pdf.name, "sha256": sha256(pdf)},
        "measurements": measured, "cutoff_intervals": intervals,
        "shared_raw_one_sided_corrections": raw_corrections,
        "artifact_sha256": fingerprints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    pdf = args.pdf or args.repo.parent / "repsnn-experimental-report(1).pdf"
    print(json.dumps(audit(args.repo, pdf), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
