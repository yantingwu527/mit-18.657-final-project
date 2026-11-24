"""Shared-table variant of the D59 baseline. Full-batch AdamW and atomic checkpoints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from group import build_group, relabel_table, split_pairs


class CompositionMLP(nn.Module):
    """One shared lookup table with separate first-layer maps for the operands."""
    def __init__(self, n, d=256, h=128):
        super().__init__()
        self.W_shared = nn.Parameter(torch.randn(n, d)/np.sqrt(d))
        # Match the baseline's hidden and output initialization for the same seed.
        torch.randn(n, d)
        self.W = nn.Parameter(torch.randn(2*d, h)/np.sqrt(2*d))
        self.W_U = nn.Parameter(torch.randn(h, n)/np.sqrt(h))

    def forward(self, a, b):
        d = self.W_shared.shape[1]
        left = self.W_shared @ self.W[:d]
        right = self.W_shared @ self.W[d:]
        return F.relu(left[a]+right[b]) @ self.W_U


def data_for(table, indices, device):
    a, b = np.divmod(indices, len(table))
    return tuple(torch.as_tensor(x, device=device) for x in (a, b, table[a, b]))


@torch.no_grad()
def evaluate(model, data):
    logits = model(*data[:2])
    return (F.cross_entropy(logits, data[2]).item(),
            (logits.argmax(dim=1) == data[2]).float().mean().item())


def save_checkpoint(path, step, model, optimizer, elapsed):
    partial = path.with_suffix('.tmp')
    torch.save({'step': step, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'elapsed_seconds': elapsed}, partial)
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    parser.add_argument('--steps', type=int, default=250000)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--label-seed', type=int, default=4)
    parser.add_argument('--split-seed', type=int, default=5)
    parser.add_argument('--train-fraction', type=float, default=.3)
    parser.add_argument('--log-every', type=int, default=1000)
    parser.add_argument('--checkpoint-every', type=int, default=5000)
    parser.add_argument('--benchmark', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    assert 0 < args.train_fraction < 1 and args.steps > 0
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    canonical, _ = build_group()
    table, labels = relabel_table(canonical, args.label_seed)
    train, heldout = split_pairs(len(table), args.train_fraction, args.split_seed)
    device = torch.device(args.device)
    train_data, test_data = data_for(table, train, device), data_for(table, heldout, device)
    model = CompositionMLP(len(table)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .98),
                                 eps=1e-8, weight_decay=1., foreach=args.device == 'mps')

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(*train_data[:2]), train_data[2])
        loss.backward()
        optimizer.step()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.benchmark:
        for _ in range(10): update()
        if args.device == 'mps': torch.mps.synchronize()
        start = time.monotonic()
        for _ in range(args.benchmark): update()
        if args.device == 'mps': torch.mps.synchronize()
        elapsed = time.monotonic()-start
        result = {'updates': args.benchmark, 'device': args.device,
                  'seconds_per_update': elapsed/args.benchmark,
                  'estimated_full_run_minutes': elapsed/args.benchmark*args.steps/60,
                  'train_metrics_after_pilot': evaluate(model, train_data)}
        (args.output/f'benchmark-{args.device}.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2), flush=True)
        return

    sources = [Path(__file__), Path(__file__).with_name('group.py')]
    metadata = {'group': 'D59', 'order': len(table), 'embedding_dim': 256, 'hidden_dim': 128,
                'embedding': 'shared',
                'parameter_count': sum(x.numel() for x in model.parameters()),
                'seed': args.seed, 'label_seed': args.label_seed, 'split_seed': args.split_seed,
                'train_fraction': args.train_fraction, 'train_count': len(train), 'heldout_count': len(heldout),
                'learning_rate': .001, 'betas': [.9, .98], 'epsilon': 1e-8, 'weight_decay': 1.,
                'steps': args.steps, 'device': str(device), 'torch_version': str(torch.__version__),
                'python_version': platform.python_version(), 'numpy_version': np.__version__,
                'dtype': 'float32', 'known_characters_in_training': False,
                'label_to_canonical': labels.tolist(), 'table': table.tolist(),
                'train_pair_indices': train.tolist(),
                'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                'paper_repository_commit': '01b20634fa26dd878d121700497c4607cd945551',
                'differences_from_authors_code': ['one shared lookup table for both operands',
                    'randomly relabeled elements and independent NumPy split seed',
                    'MPS float32 cross entropy rather than CUDA float64 log-softmax',
                    'algebraically equivalent precomputed effective embeddings; different floating-point summation']}
    meta_path = args.output/'metadata.json'
    check_dir = args.output/'checkpoints'
    check_dir.mkdir(exist_ok=True)
    elapsed_before = 0.
    first_step = 0
    metrics_path = args.output/'metrics.csv'
    fields = ['step', 'train_loss', 'train_accuracy', 'heldout_loss', 'heldout_accuracy', 'elapsed_seconds']
    if args.resume:
        assert json.loads(meta_path.read_text()) == metadata, 'Resume metadata/source mismatch'
        latest = sorted(check_dir.glob('step_*.pt'))[-1]
        checkpoint = torch.load(latest, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        first_step, elapsed_before = checkpoint['step'], checkpoint['elapsed_seconds']
        with metrics_path.open() as file:
            rows = [row for row in csv.DictReader(file) if int(row['step']) < first_step]
        with metrics_path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
    else:
        if meta_path.exists(): raise FileExistsError('Run exists; choose fresh output or --resume')
        meta_path.write_text(json.dumps(metadata, separators=(',', ':'))+'\n')
    started = time.monotonic()
    early_steps = {0, 1, 10, 50, 100, 250, 500}
    with metrics_path.open('a', newline='', buffering=1) as file:
        writer = csv.writer(file)
        if not args.resume: writer.writerow(fields)
        for step in range(first_step, args.steps+1):
            elapsed = elapsed_before + time.monotonic()-started
            save = step in early_steps or step % args.checkpoint_every == 0 or step == args.steps
            if save:
                save_checkpoint(check_dir/f'step_{step:07d}.pt', step, model, optimizer, elapsed)
            if save or step % args.log_every == 0:
                train_loss, train_acc = evaluate(model, train_data)
                test_loss, test_acc = evaluate(model, test_data)
                assert np.isfinite(train_loss+test_loss)
                writer.writerow([step, train_loss, train_acc, test_loss, test_acc, elapsed])
                if save:
                    print(f'D59 shared step {step:,}/{args.steps:,} | train {train_acc:.4%} | heldout {test_acc:.4%} | elapsed {elapsed:.1f}s', flush=True)
            if step < args.steps: update()
    (args.output/'training_complete.json').write_text(json.dumps(
        {'completed_steps': args.steps, 'elapsed_seconds': elapsed_before+time.monotonic()-started}, indent=2)+'\n')


if __name__ == '__main__': main()
