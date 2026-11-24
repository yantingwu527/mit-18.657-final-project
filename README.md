# MIT 18.657 Final Project

A bias-free ReLU network learns multiplication of randomly labeled group elements.
We measure prediction on unseen ordered pairs, aligned-logit character coefficients,
and representations recovered from the network's frozen weights.

## Report evidence

This main branch contains the experiments used in the November 23 experimental
supplement, plus the Borel experiments explicitly retained on November 24.
The [report-to-data checklist](reports/report_reconciliation_2026-11-24.md) maps
every table and figure to its evidence. Its JSON companion records the source PDF
checksum and the numerical verification results.

| Report experiment | Evidence |
| --- | --- |
| C113, separate, seed 2 | [Results and frozen weights](results/c113/) |
| D59, separate/shared, seed 2 | [Report runs](results/d59/README.md) |
| S5, separate, seed 2 | [Results and frozen weights](results/s5/) |
| S5, shared, seed 2, crossing 116,700 | [Matching report run](results/s5/shared-seed2-crossing-116700/README.md) |
| PSL2(F7), separate base seeds 0/1, expansions and fresh large seed 17 | [Curated report runs](results/psl2_f7/README.md) |
| PSL2(F7), shared small and expanded 0/17 | [Shared route](results/psl2_f7_shared/README.md) |
| Borel subgroup of PSL3(F3), two seeds, shared/separate | [Retained additional experiment](results/borel3/README.md) |

**PDF Table 2 has an unresolved architecture label.** Only the shared 0/17 route
is supplied. The additional 0/18, 0/19 and 1/17 routes in the available source data
are separate models. Their numerical results are present; they must not be
presented as additional shared runs. See the checklist's proposed row correction.
The original PDF has not been edited.

## Model and measurements

The shared model is `U ReLU(A e(g) + B e(h))`; the separate model uses two
independent lookup tables. A and B remain independent in both architectures.
Training uses full-batch AdamW with learning rate 0.001, betas (0.9, 0.98), and
weight decay 1. The five baseline report models use d=256, m=128, initialization
seed 2, relabeling seed 4 and split seed 5, for 250,000 updates.

The report aligns candidate scores by `z = ghx^-1`, subtracts the per-pair mean,
and distinguishes error outside the class-function space from coefficient
variation inside it. Signed logit scores use training RMS normalization and
cutoff 0.05. These conventions differ from the older analyzer's
relative-to-maximum coefficient threshold. Projector correction uses the group
table without characters; characters name the recovered constituents afterward.

## Reproduce and verify

```sh
python -m pip install -r requirements.txt
python train.py C113 --device mps --output runs/c113
python train.py S5 --device mps --output runs/s5
python train_psl2.py --device mps --output runs/psl2_f7_shared/seed0
```

CPU and CUDA are also supported. Exact publisher sources and configurations for
the imported D59/S5 and separate PSL2 runs are stored beside their evidence.
The [source index](reports/source_evidence/README.md) documents verified full
release archives and independent checks. Native model-only NPZ files, split
metadata, figure measurements and report diagnostics are in the Git tree;
complete original optimizer checkpoints remain in the linked repository releases.
Raw local training directories stay ignored.

The Borel group has 108 elements. Its four fixed-width runs use d=256, m=128,
initialization seeds 0/1 and a common 4,666/1,166/5,832 train/validation/test split.
Each runs for 250,000 updates; all validation-selected models get 5,832/5,832 on
the reserved test. Reproduction commands are in its results directory.

## Archived experiments

C5, the older S5 embedding comparison, and the unrelated pilot/ablation/structured
PSL2 experiments have been removed from the active evidence collection.
The complete pre-cleanup tree is retained in the
[archive branch](https://github.com/yantingwu527/mit-18.657-final-project/tree/archive/pre-report-cleanup-2026-11-24)
and a local archive outside this repository. Git history is preserved.
