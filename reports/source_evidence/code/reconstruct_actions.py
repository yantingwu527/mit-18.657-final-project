"""Rebuild one recovered left or right representation from a bundled basis."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('basis_file', type=Path)
    parser.add_argument('feature', help='Basis key without the _basis suffix')
    parser.add_argument('side', choices=('left', 'right'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('The output path already exists.')
    with np.load(args.basis_file, allow_pickle=False) as data:
        table = data['table']
        basis = data[args.feature + '_basis']
        identity = int(data['identity'])
    if args.side == 'left':
        inverse = np.argmax(table == identity, axis=1)
        permutation = table[inverse]
    else:
        permutation = table.T
    translated = basis[permutation]
    matrices = basis.T @ translated
    if np.max(np.abs(translated - basis @ matrices), initial=0) > 1e-9:
        parser.error(f'{args.feature} does not define an invariant {args.side} action.')
    with args.output.open('xb') as handle:
        np.save(handle, matrices, allow_pickle=False)


if __name__ == '__main__':
    main()
