"""Measure the 0/19 expansion at each archived checkpoint without updating weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--sweep', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    experiments = args.workspace / 'experiments'
    sys.path.insert(0, str(experiments / 'section-4-3-audit'))
    from check import character_data, load_module, model_arrays
    from report_analysis import logit_statistics

    reference = experiments / 'psl2_f7_reproducible'
    config = json.loads((reference / 'configs/dataset.json').read_text())
    group_data = load_module('figure_group_data', reference / 'code/group_data.py')
    dataset, _ = group_data.make_dataset(config)
    digest = hashlib.sha256()
    for key in sorted(dataset):
        digest.update(key.encode())
        digest.update(np.asarray(dataset[key]).tobytes())
    archive = load_module('figure_archive', args.baseline / 'analyze.py')
    psl = load_module('figure_psl', experiments / 'psl2-7-character-validation/reference.py')
    actions = archive.build_actions(dataset['table'])
    blocks, chars, _ = character_data('PSL2F7', dataset['table'], None, actions, archive, None, psl)
    train, validation = (dataset[k] for k in ('train_indices', 'validation_indices'))

    records = {}
    logs = {}
    for stage in ('base0_exp19_expanded', 'base0_exp19_continued'):
        directory = args.sweep / stage
        for path in sorted(directory.glob('checkpoint_*.pt')):
            label = path.stem.removeprefix('checkpoint_')
            if label.isdigit():
                records[int(label)] = path
        for line in (directory / 'metrics.jsonl').read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                logs[row['step']] = row['validation']['accuracy']
    assert list(sorted(records)) == list(range(1_000_000, 1_120_001, 1000))
    assert [step for step in sorted(logs) if logs[step] >= .99][0] == 1_011_500
    fields = [
        'total_updates', 'updates_after_expansion', 'validation_correct', 'validation_count',
        'class_error', 'variation_error', 'shift_error', 'checkpoint_sha256',
    ]
    with args.output.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for step, path in sorted(records.items()):
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            assert checkpoint['dataset_sha256'] == digest.hexdigest()
            assert checkpoint['step'] == step
            config = checkpoint['config']
            assert (config['d'],config['m'],config['initialization_seed'],config['expansion_seed']) == (64,128,0,19)
            model = model_arrays(checkpoint['model'])
            metrics, *_ = logit_statistics(model, 0.0, actions, blocks, chars, train, validation, None, None)
            np.testing.assert_allclose(metrics['eval_correct']/len(validation),logs[step],atol=1e-7)
            writer.writerow(dict(zip(fields, [
                step, step-1_000_000, metrics['eval_correct'], len(validation),
                metrics['shared_relative_class'], metrics['variation_relative_class'],
                metrics['mean_shift_relative_class'], hashlib.sha256(path.read_bytes()).hexdigest(),
            ])))


if __name__ == '__main__':
    main()
