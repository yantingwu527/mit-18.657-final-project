# Separate PSL2(F7) evidence used by the experimental report

This package retains the separate-embedding routes used in the supplied report,
plus the 100,000-update parent stages needed to identify their training ancestry.
The shared 0/17 route is retained separately in
[results/psl2_f7_shared](../../psl2_f7_shared/README.md).

| Native run ID | Step | Validation correct | Role |
| --- | ---: | ---: | --- |
| m64_d32_100k_seed0 | 100,000 | 13/2,822 | Parent of base seed 0 |
| m64_d32_1m_seed0 | 1,000,000 | 1,977/2,822 | Reported small base seed 0 |
| goal_expand_m128_d64_20k_seed17 | 1,020,000 | 2,821/2,822 | Reported 0/17 expansion and selected test model |
| expanded_m128_d64_continue_100k_seed17 | 1,120,000 | 2,822/2,822 | Reported final 0/17 diagnostics |
| fresh_m128_d64_100k_seed17 | 100,000 | 6/2,822 | Parent of the fresh large comparison |
| fresh_m128_d64_1200k_seed17 | 1,200,000 | 8/2,822 | Reported fresh large comparison |
| base0_exp18_expanded | 1,020,000 | 2,821/2,822 | Reported 0/18 expansion |
| base0_exp18_continued | 1,120,000 | 2,822/2,822 | Reported final 0/18 diagnostics |
| base0_exp19_expanded | 1,020,000 | 2,821/2,822 | Reported 0/19 expansion |
| base0_exp19_continued | 1,120,000 | 2,822/2,822 | Reported final 0/19 diagnostics |
| base1_first100k | 100,000 | 2,770/2,822 | Parent of base seed 1 |
| base1_full | 1,000,000 | 2,817/2,822 | Reported small base seed 1 |
| base1_exp17_expanded | 1,020,000 | 2,822/2,822 | Reported 1/17 expansion |
| base1_exp17_continued | 1,120,000 | 2,822/2,822 | Reported final 1/17 diagnostics |

The four seed-sweep expansion routes are **separate** models, as their native
configurations and two independent embedding tensors show. The final expanded
row of the PDF calls all four routes shared. These artifacts do not establish
the existence of additional shared runs for seed pairs 0/18, 0/19 or 1/17.

## Files and definitions

- `dataset.npz` contains the exact common native arrays: the labeled group table,
  element matrices, ordered input pairs, targets and all three split indices.
  The dataset digest is recorded in [dataset_metadata.json](dataset_metadata.json).
- Each run's `final_model_weights.npz` contains native float32 arrays
  `E_left`, `E_right`, `W`, `U` and the scalar step. No tensor values are rounded.
  The forward map is `ReLU(concat(E_left[g], E_right[h]) @ W) @ U`.
- `config.json` records the source training settings and the explicit parent run.
  Machine-specific source paths are reduced to their run/file suffixes.
- `summary.json` records source hashes, endpoint scores and threshold crossings.
  A continuation's crossing is local to its exported trajectory; consult the
  parent for crossings that happened before continuation.
- `prediction_measurements.csv` preserves the recorded train/validation accuracy
  and cross-entropy points required to redraw curves and verify first crossings.
  Timing, gradient telemetry, optimizer states and raw JSONL logs are excluded.
- `diagnostic_measurements.csv`, where present, exports the supplied report's
  frozen-checkpoint class/nonclass measurements and source SHA-256 values.
  `report_endpoint_diagnostics.json` retains its full endpoint coefficient,
  extraction, cutoff and faithfulness measurements. Every referenced checkpoint
  hash was checked against its downloaded source bytes.
- `independent_evaluation.json` records independent NumPy CPU float64 evaluations
  of the exported final weights. Only the original validation-selected 0/17
  checkpoint is evaluated on the reserved test here: 14,105/14,112, with CE
  0.0021267920381181724. Its selected weights and original selection/test records
  are included. No new test selection is performed.
- `character_basis.npz` and `group_projectors.npz` preserve the released reference
  characters and post-training coefficient-space projectors.

The report's final 0/17 class and representation diagnostics use the later
1,120,000-update checkpoint. Its cited reserved-test result uses the distinct
1,020,000-update selected checkpoint. Both are retained with separate run IDs.

## Sources and checks

The [original 2026-11-15 ZIP](https://github.com/yantingwu527/mit-18.657-final-project/blob/56caa754b90a37993bbaa99bbd4199aff904613d/results/psl2_f7/psl2_f7_reproducible_2026-11-15.zip)
supplied the base-0/fresh-large routes; its permanent archived Git revision
retains the complete source package. The
[2026-11-23 seed-sweep release](https://github.com/yantingwu527/mit-18.657-final-project/releases/tag/psl2-f7-seed-sweep-2026-11-23)
supplied the other routes and all saved intermediate checkpoints. The downloaded
release archive has SHA-256
`73ef7b546fe0ae7cfc439f84f86253a15dca1ebb3979a93506ac2f4e5f2dc2a7`.
All 1,477 entries in its `SHA256SUMS` manifest passed verification before curation.
[verification.json](verification.json) records native source hashes and per-run
checks. [class_diagnostic_verification.json](class_diagnostic_verification.json)
independently checks the supplied endpoint class/nonclass errors using direct
conjugacy-class averaging, without characters or archive analysis code. All five
separate Table 3 endpoints and the other available endpoint records agree to
within 2.7e-15 in absolute error. Full optimizer checkpoints remain in that
release and the local archive.

Original training/analysis source snapshots and a portable verifier are in
[report_code](../report_code/README.md). From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python results/psl2_f7/report_code/verify_weights.py
```
