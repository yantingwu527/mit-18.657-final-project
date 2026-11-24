"""Export compact final Borel experiment evidence, leaving raw runs untouched."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from analyze import load_checkpoint
from analyze_borel3 import digest_data
from borel3_reference import build_reference_data


RUN_NAMES = [f"{mode}_seed{seed}" for seed in (0, 1) for mode in ("shared", "separate")]


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def export(root, output):
    output.mkdir(parents=True, exist_ok=True)
    common_hash = None
    for name in RUN_NAMES:
        source = root / name
        status = json.loads((source / "status.json").read_text())
        report = json.loads((source / "final_report.json").read_text())
        config = json.loads((source / "config.json").read_text())
        if status["state"] != "completed" or report["step"] != config["updates"]:
            raise ValueError(f"Finish training and final analysis for {name} before export.")
        with np.load(source / "dataset.npz", allow_pickle=False) as archive:
            data = dict(archive)
        digest = digest_data(data)
        if common_hash is None:
            common_hash = digest
            metadata = {
                "group": "Borel subgroup of PSL3(F3)", "order": len(data["table"]),
                "definition": "Determinant-one upper triangular matrices over F3; SL3(F3) has trivial center.",
                "dataset_sha256": digest, "label_seed": config["label_seed"], "split_seed": config["split_seed"],
                "pair_convention": "Flat row-major index 108*g+h; target table[g,h].",
                **{key: data[key].tolist() for key in ("label_to_canonical", "table")},
                "matrices_by_label": data["elements"].tolist(), "identity": int(data["identity"]),
                **{f"{split}_pair_indices": data[f"{split}_indices"].tolist()
                   for split in ("train", "validation", "test")},
            }
            write_json(output / "group_metadata.json", metadata)
            reference = build_reference_data(data["table"])
            ref = {
                key: reference[key].tolist() if isinstance(reference[key], np.ndarray) else reference[key]
                for key in ("names", "dimensions", "kernel_sizes", "frobenius_schur", "class_representatives",
                            "class_sizes", "class_membership", "verification")
            }
            ref["character_values_by_class"] = reference["characters"][reference["class_representatives"]].T.tolist()
            ref["dataset_sha256"] = digest
            write_json(output / "character_table.json", ref)
            with (output / "character_table.csv").open("w", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["irrep", "dimension", "kernel_size", "FS"] +
                                [f"class_{i}_size_{n}" for i, n in enumerate(reference["class_sizes"])])
                for i, irrep in enumerate(reference["names"]):
                    writer.writerow([irrep, reference["dimensions"][i], reference["kernel_sizes"][i],
                                     reference["frobenius_schur"][i], *ref["character_values_by_class"][i]])
        if digest != common_hash or digest != report["dataset_sha256"]:
            raise ValueError("The four runs must use exactly the same group labels and data split.")
        target = output / name
        target.mkdir(exist_ok=True)
        for filename in ("final_report.json", "final_coefficients.csv", "independent_evaluation.json",
                         "test_selection.json", "test_evaluation.json", "verification.json", "environment.json",
                         "report_analysis_settings.json", "postprocessing_verification.json"):
            if (source / filename).exists():
                shutil.copy2(source / filename, target / filename)
        paths = [(source / f"checkpoint_{report['step']:07d}.pt", "final_mlp_weights.npz")]
        if (source / "test_evaluation.json").exists():
            paths.append((source / "checkpoint_selected.pt", "selected_test_weights.npz"))
        fingerprints = {}
        for path, filename in paths:
            step, weights = load_checkpoint(path)
            np.savez_compressed(target / filename, step=np.asarray(step), **weights)
            saved_step, saved = load_checkpoint(target / filename)
            assert step == saved_step
            for key in weights:
                np.testing.assert_array_equal(weights[key], saved[key])
            fingerprints[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance = {
            "dataset_sha256": digest, "final_training_step": report["step"],
            "native_checkpoint_sha256": fingerprints,
            "raw_run_location": f"runs/borel3/{name}",
            "export": "Final/validation-selected weights and report diagnostics; raw logs and Adam checkpoints excluded.",
        }
        write_json(target / "provenance.json", provenance)
    if (root / "experiment_plan.json").exists():
        shutil.copy2(root / "experiment_plan.json", output / "experiment_plan.json")
    print(f"Exported four completed experiment snapshots to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/borel3"))
    parser.add_argument("--output", type=Path, default=Path("results/borel3"))
    args = parser.parse_args()
    export(args.run_root, args.output)


if __name__ == "__main__":
    main()
