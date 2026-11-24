"""Post-hoc complete-character diagnostics, recomputed from checkpoints in float64."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from reference import build_reference, metrics, self_checks


def error(aligned, chars, coefficients):
    difference = aligned-coefficients@chars.T
    return {'mse': float(np.mean(difference**2)),
            'relative_rmse': float(np.linalg.norm(difference)/np.linalg.norm(aligned))}


def analyze_checkpoint(path, run, reference, metadata, save_coefficients=False):
    table = np.asarray(metadata['table']); n = len(table)
    chars = reference['characters']; inverse = reference['inverse']
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    weights = {k: v.numpy().astype(np.float64) for k, v in checkpoint['model'].items()}
    d = metadata['embedding_dim']
    left = weights['W_x']@weights['W'][:d]
    right = weights['W_y']@weights['W'][d:]
    logits = np.maximum(left[:, None]+right[None, :], 0)@weights['W_U']
    correct = logits.argmax(axis=2).ravel() == table.ravel()
    train_mask = np.zeros(n*n, dtype=bool); train_mask[metadata['train_pair_indices']] = True
    logits -= logits.mean(axis=2, keepdims=True)
    # z = gh x^-1, hence x = z^-1 gh (order matters).
    candidates = table[inverse[None, :], table.ravel()[:, None]]
    assert np.all(table[table.ravel()[:, None], inverse[candidates]] == np.arange(n))
    aligned = np.take_along_axis(logits.reshape(-1, n), candidates, axis=1)
    coefficients, all_metrics = metrics(aligned, chars)
    _, train_metrics = metrics(aligned[train_mask], chars)
    _, test_metrics = metrics(aligned[~train_mask], chars)
    class_average = np.empty_like(aligned)
    for class_id in range(31):
        keep = reference['class_ids'] == class_id
        class_average[:, keep] = aligned[:, keep].mean(axis=1, keepdims=True)
    assert np.allclose(class_average, coefficients@chars.T, atol=1e-10)
    mean = coefficients.mean(axis=0)
    fit_mean = coefficients[train_mask].mean(axis=0)
    # Unit character norm: cosine similarity is the mean coefficient / global RMS.
    similarity = mean/np.sqrt(all_metrics['logit_mean_square'])
    train_similarity = fit_mean/np.sqrt(train_metrics['logit_mean_square'])
    support = train_similarity > .005; support[0] = False
    models = {'all_characters': fit_mean,
              'nonnegative_coefficients': np.maximum(fit_mean, 0),
              'paper_similarity_support': np.where(support, fit_mean, 0)}
    fits = {name: {'coefficients': values.tolist(),
                   'train': error(aligned[train_mask], chars, values),
                   'heldout': error(aligned[~train_mask], chars, values)}
            for name, values in models.items()}
    stats = []
    for i, name in enumerate(reference['names']):
        values = coefficients[:, i]
        deviation = values-mean[i]
        sd = float(np.sqrt(np.mean(deviation**2)))
        stats.append({'name': name, 'dimension': int(reference['dimensions'][i]),
                      'mean': float(mean[i]), 'std': sd,
                      'std_over_abs_mean': sd/abs(mean[i]) if abs(mean[i]) > 1e-10 else None,
                      'min': float(values.min()), 'max': float(values.max()),
                      'max_absolute_deviation': float(np.abs(deviation).max()),
                      'mean_train': float(fit_mean[i]), 'mean_heldout': float(values[~train_mask].mean()),
                      'logit_similarity': float(similarity[i]),
                      'selected_from_training_similarity': bool(support[i])})
    pair_norm = np.sqrt(np.mean(aligned**2, axis=1))
    normalized = aligned/pair_norm[:, None]
    norm_coefficients, normalized_metrics = metrics(normalized, chars)
    normalized_metrics['train_fitted_heldout_error'] = error(
        normalized[~train_mask], chars, norm_coefficients[train_mask].mean(axis=0))
    # On this group every class is inversion invariant; inversion tests only part of centrality.
    inversion_defect = float(np.linalg.norm(aligned[:, inverse]-aligned)/np.linalg.norm(aligned))
    # Independent G^3 invariance check: (g,h,x) -> (a g k^-1, k h b^-1, a x b^-1).
    rng = np.random.default_rng(20261115)
    a, b, k, g, h, x = rng.integers(n, size=(6, 100000))
    transformed = logits[table[table[a, g], inverse[k]], table[table[k, h], inverse[b]], table[table[a, x], inverse[b]]]
    joint_defect = float(np.sqrt(np.mean((transformed-logits[g, h, x])**2)/np.mean(logits**2)))
    exact_joint = float(np.sqrt(2)*all_metrics['shared_character_relative_rmse'])
    assert abs(joint_defect-exact_joint) < .04
    identity = reference['identity']
    profile = mean@chars.T
    margin = float(profile[identity]-np.max(np.delete(profile, identity)))
    kernel = np.flatnonzero(np.all(np.abs(chars[:, support]-reference['dimensions'][support]) < 1e-8, axis=1))
    # Largest deviation from the unified coefficients, with labels for reproducibility.
    peak_pair, peak_irrep = np.unravel_index(np.argmax(np.abs(coefficients-mean)), coefficients.shape)
    pg, ph = divmod(int(peak_pair), n)
    peak = {'g_label': pg, 'h_label': ph, 'g_canonical': metadata['label_to_canonical'][pg],
            'h_canonical': metadata['label_to_canonical'][ph],
            'irrep': reference['names'][peak_irrep], 'pair_is_training': bool(train_mask[peak_pair]),
            'coefficient': float(coefficients[peak_pair, peak_irrep]), 'unified_coefficient': float(mean[peak_irrep])}
    # A concrete same-class spread witnesses the separate non-class-function residual.
    worst = {'difference': -1.}
    for class_id in range(31):
        indices = np.flatnonzero(reference['class_ids'] == class_id)
        values = aligned[:, indices]; spread = np.ptp(values, axis=1); pair = int(spread.argmax())
        if spread[pair] > worst['difference']:
            z1 = int(indices[values[pair].argmax()]); z2 = int(indices[values[pair].argmin()])
            worst = {'difference': float(spread[pair]), 'g_label': pair//n, 'h_label': pair % n,
                     'z1_label': z1, 'z2_label': z2, 'class_id': class_id,
                     'logit1': float(aligned[pair, z1]), 'logit2': float(aligned[pair, z2]),
                     'x1_label': int(candidates[pair, z1]), 'x2_label': int(candidates[pair, z2]),
                     'pair_is_training': bool(train_mask[pair])}
    step = int(checkpoint['step'])
    output = run/'analysis'; output.mkdir(exist_ok=True)
    summary = {'group': 'D59', 'order': n, 'step': step, 'seed': metadata['seed'],
               'train_accuracy': float(correct[train_mask].mean()), 'heldout_accuracy': float(correct[~train_mask].mean()),
               'train_count': int(train_mask.sum()), 'heldout_count': int((~train_mask).sum()),
               'all_pairs': all_metrics, 'training_pairs': train_metrics, 'heldout_pairs': test_metrics,
               'train_fitted_models': fits, 'coefficient_statistics': stats,
               'paper_similarity_support_from_training': [name for name, keep in zip(reference['names'], support) if keep],
               'paper_similarity_support_from_all_pairs': [s['name'] for s in stats if s['logit_similarity'] > .005],
               'selected_joint_kernel_size': len(kernel), 'selected_support_jointly_faithful': len(kernel) == 1,
               'shared_profile_identity_margin': margin,
               'all_pair_nonnegative_fit': error(aligned, chars, np.maximum(mean, 0)),
               'per_pair_normalized': normalized_metrics, 'inversion_relative_rmse': inversion_defect,
               'joint_g3_relative_rmse_from_projection': exact_joint,
               'joint_g3_monte_carlo_relative_rmse': joint_defect,
               'largest_coefficient_deviation_example': peak, 'worst_same_class_example': worst,
               'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
               'metadata_sha256': hashlib.sha256((run/'metadata.json').read_bytes()).hexdigest(),
               'analysis_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'reference_sha256': hashlib.sha256(Path(__file__).with_name('reference.py').read_bytes()).hexdigest(),
               'scope': 'One seed; float64 known-character retrospective diagnosis, not representation discovery.'}
    (output/f'step_{step:07d}.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    if save_coefficients:
        with (output/f'coefficients_{step:07d}.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(stats[0])); writer.writeheader(); writer.writerows(stats)
        np.savez_compressed(output/f'coefficients_{step:07d}.npz', coefficients=coefficients,
                            train_mask=train_mask, names=np.array(reference['names']),
                            label_to_canonical=np.array(metadata['label_to_canonical']), step=np.array(step))
        np.savez_compressed(run/'model_weights.npz', step=np.array(step), **weights)
    print(json.dumps({'step': step, 'train_accuracy': summary['train_accuracy'],
                      'heldout_accuracy': summary['heldout_accuracy'],
                      'class_error': all_metrics['class_projection_relative_rmse'],
                      'coefficient_error': all_metrics['coefficient_variation_relative_rmse'],
                      'shared_error': all_metrics['shared_character_relative_rmse']}), flush=True)
    return summary


def write_trajectory(run):
    rows = []
    for path in sorted((run/'analysis').glob('step_*.json')):
        s = json.loads(path.read_text()); m = s['all_pairs']
        rows.append({'step': s['step'], 'train_accuracy': s['train_accuracy'], 'heldout_accuracy': s['heldout_accuracy'],
                     'class_error': m['class_projection_relative_rmse'],
                     'coefficient_error': m['coefficient_variation_relative_rmse'],
                     'shared_error': m['shared_character_relative_rmse'],
                     'train_fitted_heldout_error': s['train_fitted_models']['all_characters']['heldout']['relative_rmse'],
                     **{f'mean_{r["name"]}': r['mean'] for r in s['coefficient_statistics']},
                     **{f'std_{r["name"]}': r['std'] for r in s['coefficient_statistics']}})
    if rows:
        with (run/'analysis'/'trajectory.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path(__file__).parent/'run-seed2')
    parser.add_argument('--steps', nargs='*', type=int)
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--latest', action='store_true')
    parser.add_argument('--save-coefficients', action='store_true')
    parser.add_argument('--self-checks', action='store_true')
    args = parser.parse_args(); torch.set_num_threads(1)
    if args.self_checks: self_checks()
    metadata = json.loads((args.run/'metadata.json').read_text())
    reference = build_reference(np.asarray(metadata['table']), metadata['label_to_canonical'])
    paths = sorted((args.run/'checkpoints').glob('step_*.pt'))
    if args.latest: paths = paths[-1:]
    if args.steps is not None: paths = [p for p in paths if int(p.stem[5:]) in args.steps]
    for path in paths:
        if args.skip_existing and (args.run/'analysis'/(path.stem+'.json')).exists(): continue
        analyze_checkpoint(path, args.run, reference, metadata, args.save_coefficients)
    write_trajectory(args.run)


if __name__ == '__main__': main()
