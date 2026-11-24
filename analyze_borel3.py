"""Recompute the report's coefficient and representation diagnostics on Borel runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze import load_checkpoint, model_features
from borel3_metrics import analyze_features, logit_diagnostics, projection_interventions
from borel3_reference import build_reference_data


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest_data(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(np.asarray(data[key]).tobytes())
    return digest.hexdigest()


def analyze_run(directory, latest=False, stride=1):
    config = json.loads((directory / "config.json").read_text())
    with np.load(directory / "dataset.npz", allow_pickle=False) as archive:
        data = dict(archive)
    digest = digest_data(data)
    reference = build_reference_data(data["table"])
    settings = {
        "dataset_sha256": digest, "evaluation_split": "validation", "cutoff": 0.05,
        "energy_target": 0.99, "rank_cap": len(data["table"]) // 2,
        "model_settings": {key: config[key] for key in ("embedding", "d", "m", "initialization_seed", "source_step")},
        "code_sha256": {
            filename: hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
            for filename in ("analyze_borel3.py", "borel3_metrics.py", "borel3_reference.py", "analyze.py")
        },
    }
    settings_path = directory / "report_analysis_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Cached diagnostics use different settings or analysis code.")
    atomic_json(settings_path, settings)
    paths = {
        int(path.stem.removeprefix("checkpoint_")): path
        for path in directory.glob("checkpoint_*.pt")
        if path.stem.removeprefix("checkpoint_").isdigit()
    }
    if not paths:
        raise ValueError(f"No saved checkpoints in {directory}")
    steps = sorted(paths)
    steps = steps[-1:] if latest else sorted(set(steps[::stride] + steps[-1:]))
    curve_path = directory / "report_curve.jsonl"
    rows = {}
    if curve_path.exists():
        rows = {row["step"]: row for row in map(json.loads, curve_path.read_text().splitlines())}
    final_features = None
    for index, step in enumerate(steps):
        if step not in rows or step == steps[-1]:
            loaded_step, weights = load_checkpoint(paths[step])
            assert loaded_step == step
            features = model_features(weights)
            diag = logit_diagnostics(features, data["table"], data["train_indices"],
                                     data["validation_indices"], reference)
            rows[step] = {"step": step, **diag}
            if step == steps[-1]:
                final_features = features
        if index % 25 == 0 or step == steps[-1]:
            print(f"{directory.name}: analyzed {index + 1}/{len(steps)} checkpoints, step {step}", flush=True)
    temporary = curve_path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(rows[step], allow_nan=False) + "\n" for step in sorted(rows)))
    temporary.replace(curve_path)
    diag = rows[steps[-1]]
    corrections = analyze_features(final_features, data, reference, signed_scores=diag["signed_scores"])
    interventions = {}
    for index, name in enumerate(reference["names"]):
        if name == "trivial":
            continue
        interventions[name] = projection_interventions(
            final_features, data["table"], data["validation_indices"], reference["projectors"][index]
        )
    selected = [reference["names"].index(name) for name in diag["key_irreps"]]
    selected_projector = reference["projectors"][selected].sum(axis=0)
    interventions["selected_union"] = projection_interventions(
        final_features, data["table"], data["validation_indices"], selected_projector
    )
    report_reference = {
        key: reference[key].tolist() if isinstance(reference[key], np.ndarray) else reference[key]
        for key in ("names", "dimensions", "kernel_sizes", "frobenius_schur",
                    "class_representatives", "class_sizes", "verification")
    }
    report_reference["characters_by_class"] = reference["characters"][reference["class_representatives"]].T.tolist()
    safe_config = dict(config)
    if safe_config.get("source_checkpoint"):
        safe_config["source_checkpoint"] = Path(safe_config["source_checkpoint"]).name
    output = {
        "run_name": directory.name, "step": steps[-1], "config": safe_config,
        "dataset_sha256": digest,
        "split_sizes": {name: len(data[name + "_indices"]) for name in ("train", "validation", "test")},
        "reference": report_reference, "logits": diag, "features": corrections,
        "interventions": interventions, "steps_analyzed": sorted(rows),
        "test_used_in_diagnostics": False,
        "logit_alignment": "Known true product; retrospective score analysis, distinct from predictive accuracy",
    }
    atomic_json(directory / "final_report.json", output)
    with (directory / "final_coefficients.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["step", "irrep", "dimension", "train_mean", "eval_mean", "eval_std", "signed_score", "selected"])
        for index, name in enumerate(reference["names"]):
            writer.writerow([steps[-1], name, reference["dimensions"][index],
                             diag["mean_coefficients_train"][index], diag["mean_coefficients_eval"][index],
                             diag["coefficient_std_eval"][index], diag["signed_scores"][index],
                             name in diag["key_irreps"]])
    print(f"Wrote {directory / 'final_report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    analyze_run(args.run_directory, args.latest, args.stride)


if __name__ == "__main__":
    main()
