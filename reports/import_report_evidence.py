"""Import compact evidence from the published D59/alternate-S5 report archive."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch


ARCHIVE_SHA256 = "5e62162548adec88761af526569c990dc3cad671bfe73d0b669447080ecc1ad1"
RELEASE_URL = (
    "https://github.com/yantingwu527/mit-18.657-final-project/releases/tag/"
    "repsnn-d59-s5-evidence-2026-11-24"
)
RUNS = ("d59/separate-seed2", "d59/shared-seed2", "s5/shared-seed2-crossing-116700")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def import_archive(archive, repo):
    if sha256(archive.read_bytes()) != ARCHIVE_SHA256:
        raise ValueError("The source archive checksum does not match the published release.")
    copied = {}
    with zipfile.ZipFile(archive) as source:
        for line in source.read("SHA256SUMS").decode().splitlines():
            expected, name = line.split(maxsplit=1)
            name = name.lstrip("*")
            if sha256(source.read(name)) != expected:
                raise ValueError(f"Archive member checksum mismatch: {name}")
        for item in source.infolist():
            name = item.filename
            if item.is_dir() or name.endswith(".pt") or name in ("README.md", "SHA256SUMS"):
                continue
            if name.startswith("report/"):
                relative = Path("reports/source_evidence") / name.removeprefix("report/")
            elif name.startswith(("d59/", "s5/")):
                relative = Path("results") / name
                if relative.name == "metrics.csv":
                    relative = relative.with_name("learning_measurements.csv")
            else:
                raise ValueError(f"Unexpected archive member: {name}")
            if ".." in relative.parts or relative.is_absolute():
                raise ValueError(f"Unsafe member: {name}")
            destination = repo / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            data = source.read(name)
            destination.write_bytes(data)
            copied[str(relative)] = {"archive_member": name, "sha256": sha256(data)}
        for run in RUNS:
            name = f"{run}/checkpoints/step_0250000.pt"
            raw = source.read(name)
            checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            if checkpoint["step"] != 250000:
                raise ValueError(f"Unexpected final checkpoint: {run}")
            weights = {key: tensor.detach().cpu().numpy() for key, tensor in checkpoint["model"].items()}
            destination = repo / "results" / run / "final_native_weights.npz"
            np.savez_compressed(destination, **weights)
            copied[str(destination.relative_to(repo))] = {
                "archive_member": name, "native_checkpoint_sha256": sha256(raw),
                "sha256": sha256(destination.read_bytes()),
                "conversion": "Native model tensors only; optimizer state remains in the release.",
            }
        evidence = repo / "reports/source_evidence"
        (evidence / "SOURCE_README.md").write_bytes(source.read("README.md"))
        (evidence / "archive_SHA256SUMS").write_bytes(source.read("SHA256SUMS"))
    manifest = {
        "source_release": RELEASE_URL, "archive_sha256": ARCHIVE_SHA256,
        "all_273_payload_checksums_verified": True,
        "source_checkpoint_count": 171, "all_three_final_steps": 250000,
        "omitted_from_main_tree": "Original optimizer checkpoints; unchanged originals remain in the release.",
        "files": copied,
    }
    (repo / "reports/source_evidence/import_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"Imported {len(copied)} report evidence artifacts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    import_archive(args.archive, args.repo)


if __name__ == "__main__":
    main()
