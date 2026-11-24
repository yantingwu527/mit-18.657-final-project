# Experimental report reconciliation

The cleanup decision is **not_performed_all_match_condition_unmet**. Several report claims have matching committed evidence, but the D59 experiments and the S5 shared run crossing 99% at 116,700 updates have no identified matching artifacts. The all-match condition for removing old data is unmet. All old data should be preserved.

The audited PDF is `repsnn-experimental-report(1).pdf`, eight pages, SHA-256 `253da01ace41c20867f160d6042ee19a19b2d9eb7db4ff1d18797a0ce9d0a410`. The Git revision is `06a9998`. This audit inspected the current repository, local run directories and the committed November 15 PSL2(F7) archive. It inspected the November 23 seed-sweep release reference without downloading its large archive. The user clarified that unlocated material may come from a group member's friend's external experiment. The unresolved items remain absent from the current repository; no further source-location search is required for this request.

The [machine-readable map](report_reconciliation_2026-11-24.json) contains 33 claim groups, measured values, artifact fingerprints and cleanup conditions. [audit_report.py](audit_report.py) recomputes the checks below from frozen weights without changing training data or running training.

## Corrections and unresolved identities

1. **Table 2's architecture identities need clarification.** Its last expanded row calls seed pairs 0/17, 1/17, 0/18 and 0/19 shared. The located shared experiment is 0/17. Published separate expansion routes use the same four seed pairs and also finish at 100% validation. Matching seeds and accuracy alone do not establish that the PDF refers to those published runs. If the row intends the published separate routes, its architecture labels need correction. If it refers to additional shared experiments, their source code, configurations, frozen weights and histories need to be supplied. The published separate identities are recorded in the [PSL results](../results/psl2_f7/RESULTS.md).
2. **The reported S5 shared experiment has a different numerical identity from the local seed-2 run.** Table 1 gives a 116,700-step crossing. The committed comparison and local history give 75,200 for seed 2 at d=256, m=128, with the same stated relabeling and split seeds. Its raw embedding correction is rank 30→17, corrected energy 98.5593% and distance 0.525924. Table 5 gives 31→17, 98.53% and 0.540. The other five recorded shared comparisons also fail to match that combination. Preserve the reported numbers until the intended run's code, configuration, weights and history are found. [Current comparison](../results/s5_embedding_comparison/comparison_summary.json)
3. **D59 source evidence is unresolved.** No D59 group implementation, run configuration, frozen weights or metrics was found in the audited tree, local run inventory or original PSL archive. The counts 4,177+9,747 imply a group of order 118, consistent with the convention that D59 has 59 rotations and 59 reflections. Counts alone do not identify a training run.

The opening sentence says the same learned lookup table is used for both separate and shared models. Separate models use independent operand tables. The broad fresh-training failure statement also needs seed-specific wording, given the separate base-seed-1 model's 99.82% validation result. The sentence describing nonclass residuals as always large needs the cyclic exception, whose residual is zero.

## Claim-to-artifact map

“In repo” means matching source or frozen weights are committed. “In zip” means evidence is inside the committed original archive. “Release linked” means a repository document references a release, whose actual archive contents were not checked here. “Missing” means the specific matching experiment has not been identified in the audited locations. New diagnostics are marked as recomputed where this audit executed their definitions.

| Report item | Status | Evidence and result |
| --- | --- | --- |
| Table 1, C113 separate | In repo, matched | [Summary](../results/c113/summary.json) gives 3,830/3,830 train, 8,939/8,939 held-out, crossings 300/27,100 and delay 26,800. |
| Table 1, D59 separate/shared | Missing | Both runs need their group code, configurations, weights and numeric histories. |
| Table 1, S5 separate | In repo, matched | [Summary](../results/s5/summary.json) gives 5,760/5,760 train, 8,640/8,640 held-out and crossings 400/68,800. |
| Table 1, S5 shared | Missing matching run | Current seed-2 comparison crosses at 75,200. The report's 116,700 run remains unidentified. |
| Table 2, shared small and expanded 0/17 | In repo, matched | [Shared summary](../results/psl2_f7_shared/summary.json), independent final evaluations and reserved-test evaluation support the counts, parameter sizes and selected checkpoint. |
| Table 2, separate small seed 0, expansion 0/17 and fresh large seed 17 | In zip | The [original archive](../results/psl2_f7/psl2_f7_reproducible_2026-11-15.zip) contains configurations, final checkpoints and complete numeric histories. Independent verification records support the final correct counts. |
| Table 2, separate base seed 1 and expansions 0/18, 0/19, 1/17 | Release linked | [Repository results](../results/psl2_f7/RESULTS.md) reports these runs and links their full release. The 43,000/112,400 crossings need the actual source history for independent verification. |
| Table 2, final expanded row | Architecture identity unresolved | Possible mislabel or missing shared experiments. Correct the labels if these are the published separate runs, or provide artifacts for additional shared runs. |
| Table 3, C113 separate, S5 separate and PSL shared 0/17 | In repo, recomputed | Frozen weights reproduce the three reported nonclass/class pairs to displayed precision. See the numeric checks below. |
| Table 3, D59 and S5 shared | Missing matching runs | The corresponding evaluation functions cannot be regenerated until the intended frozen models are found. |
| Table 3, PSL separate 0/17 | In zip | Final weights and dataset are available. The newly defined validation-normalized pair was not independently recomputed in this audit. |
| Table 3, other PSL separate routes | Release linked | Their actual checkpoints and the diagnostic measurement pipeline are needed to verify the new rows. |
| Table 4, C113 separate, S5 separate and PSL shared 0/17 | In repo, recomputed | Signed training-normalized scores at cutoff 0.05 select the listed constituent sets. The existing analyzer's older relative-to-maximum cutoff uses a different convention. |
| Table 4, D59 and S5 shared | Missing matching runs | No matching weight source identified. |
| Table 4, PSL separate 0/17 | In zip | Its original final weights are available. The report's normalized cutoff was not independently recomputed here. |
| Table 4, other PSL separate routes | Release linked | Requires the corresponding release weights. |
| Table 5, C113 and S5 separate | In repo, matched | Raw-side rank, energy and distance values match the side-specific fields in their committed final summaries. |
| Table 5, PSL shared and separate 0/17 | In repo, matched | Shared raw 26→0 and separate raw 33→20 / 32→20 match the [shared](../results/psl2_f7_shared/expanded/analysis_summary.json) and [reference](../results/psl2_f7_shared/reference/analysis_summary.json) diagnostics. |
| Table 5, D59 | Missing | No matching extraction inputs located. |
| Table 5, S5 shared | Missing matching run | Its rank/energy/distance differ from the identified seed-2 run as described above. |
| Table 6, all eight extraction rows | In repo, matched/recomputed | Existing summaries support the joint, effective-input and output rows. The new shared-raw one-sided rows were independently recomputed and match. |
| Table 6, V7 intervention | In repo, matched | [Independent evaluation](../results/psl2_f7_shared/expanded/independent_evaluation.json) records 2,822 correct when keeping V7 and 21 after removing V7. |
| Table 7, C113 L/R, S5 separate and PSL shared | In repo, recomputed | The displayed cutoff bounds match independent score calculations. Existing extraction summaries support the constituent sets and faithfulness. |
| Table 7, D59 and S5 shared | Missing matching runs | Both the feature and logit measurements require the intended models. |
| Table 7, PSL separate 0/17 | In zip / in repo | Raw/effective constituent sets match the reference extraction. Exact score bounds were not independently recomputed here. |
| Table 7, PSL separate 1/17 | Release linked | Reported constituent types are documented. The no-interval claim and score ordering require the actual release weights. |
| Figure 1 | Partially located | S5 separate history is local and final results are committed. D59 and the alternate S5 shared trajectories are unresolved. |
| Figure 2 | In repo plus local numeric history | Shared/separate 0/17 curves are committed. Shared numeric histories remain local. Separate histories are preserved inside the original zip. |
| Figure 3, upper panels | Missing matching runs | D59 and alternate S5 shared checkpoint measurements/weights are unresolved. |
| Figure 3, lower panels | Release linked | Separate 0/19 and base-seed-1 intermediate checkpoints are advertised by the release. They were not inspected here. |
| Figure 4 | Missing | The D59 separate run's 226 logged perfect-accuracy points and saved-checkpoint class errors need their original history and weights. |

The November 23 [seed-sweep release](https://github.com/yantingwu527/mit-18.657-final-project/releases/tag/psl2-f7-seed-sweep-2026-11-23) is described as containing 1,375 checkpoints and its analysis code. That description is linked evidence. It does not substitute for checking the archive and manifest.

## Independently recomputed measurements

The calculations use CPU NumPy float64 and committed final weight NPZ files. They align candidate scores by z=ghx⁻¹, subtract the per-pair mean, fit shared coefficients on training pairs and evaluate on held-out pairs or PSL validation pairs. The class-error denominator is the norm of the evaluation class projection. It differs from the denominator in the older `relative_residual` CSV metric.

| Model | Nonclass error (%) | Class error (%) |
| --- | ---: | ---: |
| C113 separate | 0.000000 | 18.899046 |
| S5 separate | 41.088402 | 2.805376 |
| PSL2(F7) shared 0/17 | 79.002776 | 7.502510 |

| Table 7 constituent set | Lower bound, open | Upper bound, closed |
| --- | ---: | ---: |
| C113 raw left | 0.03216618 | 0.05611140 |
| C113 raw right | 0.05611140 | 0.28234700 |
| S5 separate sign/standard | 0.00214556 | 0.49322931 |
| PSL shared effective/output V7 | 0.00391214 | 0.61484512 |

At cutoff 0.05, the selected C113 frequencies are ±{2,3,8,12,25,40,44}. The selected S5 separate components are sign and standard. The PSL shared selection is V7.

For Table 6, the shared raw table has initial rank 26. Its one-sided left correction has rank 7, retains 54.17450% centered energy, loses 44.86950 percentage points and has distance 0.75878900. The right correction has rank 7, retains 54.29798%, loses 44.74601 points and has distance 0.75878858. The joint correction remains empty under the specified threshold.

The source PDF is not bundled in this repository. Run the read-only checks from
the repository root with your copy of the audited PDF:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    python reports/audit_report.py --pdf /path/to/repsnn-experimental-report.pdf
```

The JSON map stores the source PDF hash, Git revision and hashes of the metadata and frozen weight files used for these measurements.

## Retention and conditional cleanup

**Preserve all old data for this request.** The following local directories contain information beyond the committed final summaries.

| Local material | Why preserve it |
| --- | --- |
| `runs/c113` and `runs/s5` | Numeric histories and intermediate optimizer checkpoints support temporal analysis and reproducibility. |
| `runs/s5_embedding_comparison` | Full shared model checkpoints and numeric histories are local. The committed comparison contains aggregate summaries and figures. The report's alternate shared run is unresolved. |
| `runs/psl2_f7_shared/seed0` | Full trajectories, source snapshots, 1.02M milestone weights and resumable Adam states are local. Committed NPZ files preserve final and selected-test models. |
| Newly located D59 or alternate S5 artifacts | These are required to resolve multiple tables and figures. |
| Source PDF and original archives | They identify the audited report and original experiments. |

The exact extraction of the committed original zip under `runs/psl2_f7_reference` is a possible future duplicate-cleanup candidate after manifest comparison and separation of any added analyses. PDF renderings, generated temporary plots and interpreter caches can also be regenerated after confirming they contain no unique research content. None is authorized for removal through this reconciliation's all-match condition, because that condition remains unmet.

No old file was deleted, moved, staged or committed during this audit.
