# Separate PSL2(F7) experiments used in the report

The group has order 168. All routes use the same 11,290 training, 2,822 validation
and 14,112 reserved-test pairs, with relabeling/split seeds 2/1. Models use separate
operand embeddings and independent linear operand maps. The small architecture
has d=32, m=64; expanded and fresh-large architectures have d=64, m=128.

| Architecture and route | Total updates | Validation correct |
| --- | ---: | ---: |
| Separate small, base seed 0 | 1,000,000 | 1,977/2,822 |
| Separate small, base seed 1 | 1,000,000 | 2,817/2,822 |
| Separate expanded, 0/17, 0/18, 0/19 | 1,020,000 | 2,821/2,822 each |
| Separate expanded, 1/17 | 1,020,000 | 2,822/2,822 |
| Separate expanded, 0/17, 0/18, 0/19, 1/17 | 1,120,000 | 2,822/2,822 each |
| Separate fresh large, seed 17 | 1,200,000 | 8/2,822 |

The base-seed-1 trajectory first crosses 99% training and validation accuracy at
43,000 and 112,400 updates. The 0/19 expansion crosses 99% validation 11,500
updates after expansion. The validation-selected separate 0/17 checkpoint at
1,020,000 scores 14,105/14,112 on the reserved test, with cross-entropy
approximately 0.002127.

The PDF's Table 2 calls all four 1,120,000-step routes shared. The available
sources establish the separate routes listed here; shared 0/17 is documented
[separately](../psl2_f7_shared/README.md). No additional shared seed-sweep
experiments have been supplied. See the [report checklist](../../reports/report_reconciliation_2026-11-24.md).

## Curated evidence

[report_runs/README.md](report_runs/README.md) indexes fourteen retained stages,
including the parent stages needed to reproduce the reported trajectories.
Each has native model-only weights, scientific configuration, measurements and
independent prediction evaluation. The common labeled table and split are stored
once. Final report diagnostics and source checkpoint fingerprints are included.
The selected test model is frozen separately from the final 1,120,000-step model.

[report_code/README.md](report_code/README.md) describes exact publisher code
snapshots and the portable independent verifier. Complete original checkpoint
collections and checksum manifests remain in the verified
[seed-sweep release](https://github.com/yantingwu527/mit-18.657-final-project/releases/tag/psl2-f7-seed-sweep-2026-11-23).
The original mixed archive is preserved in the
[pre-cleanup branch](https://github.com/yantingwu527/mit-18.657-final-project/tree/archive/pre-report-cleanup-2026-11-24/results/psl2_f7).

Bias, weight-decay and dimension-only ablations, unrelated pilots and the
structured matrix-product model are archived rather than included in the active
report evidence. No optimizer checkpoints or raw log files are added to main.
