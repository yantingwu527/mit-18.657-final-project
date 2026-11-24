# Experimental report reconciliation and curation

The previously missing D59 separate/shared and alternate shared S5 source runs
have now been supplied and independently verified. The numerical experimental
evidence used in Tables 1–7 and Figures 1–4 is retained in this repository's Git
tree and linked original releases. **The PDF is not fully correct as written:
Table 2 has an unresolved shared/separate architecture label.** Data were not
relabeled to conceal that discrepancy, and the original PDF was not edited.

The audited source is `repsnn-experimental-report(1).pdf`, eight pages, SHA-256
`253da01ace41c20867f160d6042ee19a19b2d9eb7db4ff1d18797a0ce9d0a410`.
This update follows the source additions in commit `56caa75` and the November 24
evidence release. The earlier provisional audit is preserved in the
[pre-cleanup branch](https://github.com/yantingwu527/mit-18.657-final-project/tree/archive/pre-report-cleanup-2026-11-24/reports).
The [JSON checklist](report_reconciliation_2026-11-24.json) contains the 33 claim
groups, current evidence paths and the cleanup record.

## Source verification

- The D59/alternate S5 archive SHA-256 is
  `5e62162548adec88761af526569c990dc3cad671bfe73d0b669447080ecc1ad1`.
  All 273 payload checksums match. Independent NumPy float64 evaluation and
  direct conjugacy-class averaging reproduce all 171 saved-checkpoint diagnostics
  to about 1.7e-14. Final projector corrections, ranks, energies, constituents,
  kernels and cutoff intervals were independently recomputed.
- The PSL seed-sweep archive SHA-256 is
  `73ef7b546fe0ae7cfc439f84f86253a15dca1ebb3979a93506ac2f4e5f2dc2a7`.
  All 1,477 manifest entries match. The retained fourteen stages have independently
  evaluated final weights, a verified common dataset and source checkpoint hashes.
- Existing C113, separate S5 and shared PSL final weights reproduce the report's
  class/nonclass metrics and signed coefficient selections. These source models
  have not changed during cleanup.

See the [source index](source_evidence/README.md),
[D59/S5 independent verification](source_evidence/independent_verification.json),
[PSL verification](../results/psl2_f7/report_runs/verification.json), and
[displayed-value verification](report_value_verification.json).

## Table and figure coverage

| Report item | Evidence in the active tree |
| --- | --- |
| Table 1: C113 separate | [Summary](../results/c113/summary.json), frozen weights, metadata and [curve measurements](../results/c113/curve_measurements.csv) |
| Table 1: D59 separate/shared | [Exact report runs](../results/d59/README.md), including final native weights, metadata and prediction curves |
| Table 1: S5 separate | [Summary](../results/s5/summary.json), frozen weights, metadata and [curve measurements](../results/s5/curve_measurements.csv) |
| Table 1: S5 shared 116,700 | [Exact alternate report run](../results/s5/shared-seed2-crossing-116700/README.md); the old 75,200-step comparison is archived |
| Table 2: shared small/expanded 0/17 and selected test | [Shared results](../results/psl2_f7_shared/README.md), native final/selected weights, numeric curves and independent test evaluation |
| Table 2: separate base0/base1, expansions, fresh large17 | [Curated separate runs](../results/psl2_f7/report_runs/README.md), final weights and prediction measurements; see architecture issue below |
| Tables 3–4: C113, S5 separate and PSL models | [Publisher checkpoint diagnostics](repsnn_experimental_diagnostics.json), [complex coefficients](repsnn_complex_coefficients.csv), original-weight fingerprints and frozen models |
| Tables 3–4: D59 and alternate S5 shared | [171 checkpoint diagnostics](source_evidence/measurements.json), [pair coefficients](source_evidence/pair_coefficients/), [independent verification](source_evidence/independent_verification.json) |
| Table 5: all eleven raw correction rows | The two diagnostic collections above, existing extraction files and the three new runs' final action/basis exports |
| Table 6: all eight PSL feature rows | [Shared extraction](../results/psl2_f7_shared/expanded/analysis_summary.json), [separate extraction](../results/psl2_f7_shared/reference/analysis_summary.json), plus independently recomputed shared raw one-sided corrections in the report diagnostics |
| Table 6: V7 intervention | [Independent frozen-model evaluation](../results/psl2_f7_shared/expanded/independent_evaluation.json): keep 2,822 correct; remove 21 |
| Table 7: all cutoff/faithfulness rows | `cutoff_comparison` and `embeddings` in the diagnostic collections; raw separate 1/17 retains the reported no-cutoff result |
| Figure 1 | D59 separate/shared and S5 separate/shared `learning_measurements.csv` or `curve_measurements.csv` under their exact run directories |
| Figure 2 | [Shared numeric curve](../results/psl2_f7_shared/curve_measurements.csv) and stitched separate 0/17 parent/expanded stage measurements in `report_runs/` |
| Figure 3, upper panels | 57 saved-weight measurements per D59/S5 shared/separate run in [measurements.json](source_evidence/measurements.json) |
| Figure 3, expansion 0/19 | [1,000-update measurements](source_evidence/psl2-expansion-0-19.csv), matching checkpoint fingerprints and final weights |
| Figure 3, base seed1 | The `PSL base1_full` records in [checkpoint diagnostics](repsnn_experimental_diagnostics.json), source hashes and [curated base1 run](../results/psl2_f7/report_runs/base1_full/) |
| Figure 4 | [226-point plateau](source_evidence/d59-separate-heldout-accuracy.csv) and D59 separate saved-weight class errors: 21.43% at 25k, 12.38% at 50k, 12.42% at 250k |

The report's three newly located final class/nonclass pairs are 70.59%/12.42%
(D59 separate), 64.58%/14.49% (D59 shared), and 21.49%/2.69% (S5 shared).
The alternate S5 raw correction is rank 31→17, corrected energy 98.53%, distance
0.540, exactly the numerical identity missing from the provisional audit.

## Remaining PDF corrections

Table 2's final expanded row names shared routes 0/17, 1/17, 0/18 and 0/19 at
1,120,000 updates. The available data contain shared 0/17 and separate versions
of all four seed pairs. The release explicitly provides no additional shared
PSL runs. Therefore matching accuracy alone cannot validate those shared labels.

If the row intends the supplied experiments, split it into:

| Architecture | Seed pairs | Total updates | Validation correct |
| --- | --- | ---: | --- |
| Shared | 0/17 | 1,120,000 | 2,822/2,822 |
| Separate | 0/17, 0/18, 0/19, 1/17 | 1,120,000 | 2,822/2,822 each |

If additional shared runs were intended, their original source models are still
needed. This checklist does not fabricate or substitute them.

Other wording should distinguish independent learned lookup tables in separate
models from a common labeled multiplication table; qualify fresh-training failure
by seed (base seed1 reaches 99.82%); and allow the cyclic exception to the claim
that nonclass residuals are always large. These prose issues do not change the
stored numeric observations.

## Cleanup performed

The user explicitly retained Borel and requested removal of other experiments
outside the PDF. The active tree keeps C113, D59, the exact S5 report runs, the
reported shared/separate PSL routes and Borel, plus their supporting code.

C5, the old S5 embedding sweep, and unrelated PSL pilots, bias/weight-decay/d-only
ablations and the structured matrix-product experiment are archived. The original
mixed PSL zip and explanatory documents are replaced by the selected report
stages and current documentation. Required parent stages remain for reproduction.

The complete pre-cleanup Git tree is preserved at branch
`archive/pre-report-cleanup-2026-11-24` (commit `56caa754b90a37993bbaa99bbd4199aff904613d`).
A verified tracked-tree archive and both original releases also remain outside
this repository in `final_project_archives/2026-11-24/`. Existing ignored local
`runs/` directories were not deleted. No Git history was rewritten.
