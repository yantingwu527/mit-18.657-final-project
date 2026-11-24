# Group laws in the Borel subgroup of PSL3(F3)

A bias-free ReLU MLP predicts products of randomly labeled group elements. Shared models use one lookup table for both operands, while separate models learn two tables. Both architectures retain independent operand maps into the hidden layer.

The group has 108 elements and 11,664 ordered pairs. The common split uses 4,666 training, 1,166 validation and 5,832 reserved-test pairs, with label seed 2 and split seed 1. Each baseline has embedding dimension 256 and hidden width 128, and trains for 250,000 full-batch AdamW updates. Learning rate is 0.001, betas are (0.9, 0.98), epsilon is 1e-8, and weight decay is 1. The shared and separate parameter counts are 107,008 and 134,656. Within a seed, both architectures use matching initial left embeddings and operand/output weight draws.

## Table 1 · Prediction results

| Run | Parameters | Last step | Train | Validation | Train ≥99% | Validation ≥99% | Delay | Selected test step | Reserved test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shared_seed0 | 107,008 | 250,000 | 4,666/4,666 | 1,166/1,166 | 400 | 53,100 | 52,700 | 245,700 | 5,832/5,832 |
| separate_seed0 | 134,656 | 250,000 | 4,666/4,666 | 1,166/1,166 | 300 | 104,700 | 104,400 | 249,400 | 5,832/5,832 |
| shared_seed1 | 107,008 | 250,000 | 4,666/4,666 | 1,166/1,166 | 400 | 122,600 | 122,200 | 242,400 | 5,832/5,832 |
| separate_seed1 | 134,656 | 250,000 | 4,666/4,666 | 1,166/1,166 | 300 | 87,400 | 87,100 | 199,700 | 5,832/5,832 |

| Run | Final training CE | Final validation CE | Selected-test CE |
| --- | --- | --- | --- |
| shared_seed0 | 1.4634e-06 | 9.6941e-06 | 1.383e-05 |
| separate_seed0 | 1.7034e-06 | 1.0682e-05 | 1.1029e-05 |
| shared_seed1 | 1.652e-06 | 6.2561e-05 | 5.6394e-05 |
| separate_seed1 | 1.5082e-06 | 5.8535e-06 | 6.0396e-06 |

Thresholds are first recorded crossings. Final prediction columns use the last logged optimizer step, and correct counts are reconstructed from logged accuracy if integer counts are absent. The test column is populated only from a supplied reserved-test evaluation. Validation-based checkpoint selection can choose a step different from the fixed final model.

## Table 3 · Class-function diagnostics

Tables 3–7 and the interventions refer to the checkpoint shown here. During a partial run, analysis can trail the latest training measurement in Table 1.

| Run | Checkpoint step | Validation | Nonclass error | Class error |
| --- | --- | --- | --- | --- |
| shared_seed0 | 250,000 | 1,166/1,166 | 57.75% | 7.26% |
| separate_seed0 | 250,000 | 1,166/1,166 | 69.46% | 12.55% |
| shared_seed1 | 250,000 | 1,166/1,166 | 65.60% | 13.01% |
| separate_seed1 | 250,000 | 1,166/1,166 | 63.64% | 11.22% |

Candidate logits are aligned by z=ghx⁻¹ and centered over candidate outputs. Nonclass error is the norm outside the class-function subspace divided by the centered-logit norm. Class error compares the evaluation character projection with the shared coefficient mean fitted on training pairs, divided by the evaluation class-projection norm. These errors can exceed 100% and measure score reconstruction separately from prediction accuracy.

## Table 4 · Key logit representations

| Run | Signed cutoff | Selected irreducible types |
| --- | --- | --- |
| shared_seed0 | 0.05 | 1d_2, 1d_3, 2d_1, 2d_2, 6d_1 |
| separate_seed0 | 0.05 | 1d_1, 1d_2, 2d_1, 2d_2, 2d_4, 6d_2 |
| shared_seed1 | 0.05 | 1d_1, 1d_2, 2d_1, 2d_2, 2d_3, 6d_2 |
| separate_seed1 | 0.05 | 1d_1, 1d_2, 2d_1, 2d_3, 6d_1 |

Signed scores are training coefficient means divided by the training centered-logit RMS. A type is selected when its score is at least 0.05. Characters enter the analysis after training.

## Table 5 · Raw embedding corrections

| Run | Feature | Action | Rank | Initial energy | Corrected energy | Loss (pp) | Distance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shared_seed0 | Raw E | both | 22 → 10 | 99.02% | 41.98% | 57.039 | 0.66012 |
| separate_seed0 | Raw E_L | left | 13 → 13 | 99.07% | 93.01% | 6.0595 | 0.29523 |
| separate_seed0 | Raw E_R | right | 14 → 14 | 99.04% | 98.88% | 0.15889 | 0.27064 |
| shared_seed1 | Raw E | both | 34 → 15 | 99.01% | 46.53% | 52.481 | 0.63932 |
| separate_seed1 | Raw E_L | left | 13 → 13 | 99.07% | 99.06% | 0.016826 | 0.10561 |
| separate_seed1 | Raw E_R | right | 13 → 13 | 99.08% | 99.07% | 0.011784 | 0.071713 |

Separate raw tables use their corresponding one-sided action. The shared raw table uses both commuting actions. Centered SVD directions retain 99% energy subject to rank cap 54. Averaged projectors are thresholded at 1/2. Energy loss is signed, in percentage points, and can be negative if the corrected space adds directions.

## Table 6 · All feature corrections

| Run | Feature | Action | Rank | Initial energy | Corrected energy | Loss (pp) | Distance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shared_seed0 | Effective left | left | 16 → 14 | 99.04% | 97.84% | 1.1979 | 0.36135 |
| shared_seed0 | Effective left | right | 16 → 16 | 99.04% | 51.97% | 47.077 | 0.55901 |
| shared_seed0 | Effective left | both | 16 → 10 | 99.04% | 38.19% | 60.855 | 0.67697 |
| shared_seed0 | Effective right | left | 15 → 8 | 99.07% | 30.74% | 68.328 | 0.69152 |
| shared_seed0 | Effective right | right | 15 → 14 | 99.07% | 97.97% | 1.1011 | 0.32166 |
| shared_seed0 | Effective right | both | 15 → 10 | 99.07% | 38.10% | 60.971 | 0.66329 |
| shared_seed0 | Output | left | 45 → 46 | 99.24% | 98.75% | 0.49517 | 0.1359 |
| shared_seed0 | Output | right | 45 → 46 | 99.24% | 98.75% | 0.49517 | 0.1359 |
| shared_seed0 | Output | both | 45 → 46 | 99.24% | 98.75% | 0.49517 | 0.1359 |
| shared_seed0 | Raw E | left | 22 → 16 | 99.02% | 74.00% | 25.024 | 0.45724 |
| shared_seed0 | Raw E | right | 22 → 16 | 99.02% | 74.39% | 24.632 | 0.45723 |
| shared_seed0 | Raw E | both | 22 → 10 | 99.02% | 41.98% | 57.039 | 0.66012 |
| separate_seed0 | Effective left | left | 12 → 12 | 99.99% | 94.85% | 5.1473 | 0.28889 |
| separate_seed0 | Effective left | right | 12 → 6 | 99.99% | 32.94% | 67.057 | 0.74546 |
| separate_seed0 | Effective left | both | 12 → 6 | 99.99% | 31.31% | 68.682 | 0.74547 |
| separate_seed0 | Effective right | left | 13 → 6 | 100.00% | 37.10% | 62.895 | 0.76088 |
| separate_seed0 | Effective right | right | 13 → 14 | 100.00% | 99.94% | 0.059425 | 0.19738 |
| separate_seed0 | Effective right | both | 13 → 6 | 100.00% | 25.16% | 74.84 | 0.76089 |
| separate_seed0 | Output | left | 44 → 46 | 99.48% | 94.95% | 4.5323 | 0.22533 |
| separate_seed0 | Output | right | 44 → 46 | 99.48% | 98.99% | 0.49007 | 0.16964 |
| separate_seed0 | Output | both | 44 → 46 | 99.48% | 91.97% | 7.5069 | 0.26996 |
| separate_seed0 | Raw E_L | left | 13 → 13 | 99.07% | 93.01% | 6.0595 | 0.29523 |
| separate_seed0 | Raw E_L | right | 13 → 9 | 99.07% | 43.31% | 55.758 | 0.68302 |
| separate_seed0 | Raw E_L | both | 13 → 7 | 99.07% | 34.26% | 64.805 | 0.71637 |
| separate_seed0 | Raw E_R | left | 14 → 8 | 99.04% | 41.38% | 57.659 | 0.73852 |
| separate_seed0 | Raw E_R | right | 14 → 14 | 99.04% | 98.88% | 0.15889 | 0.27064 |
| separate_seed0 | Raw E_R | both | 14 → 6 | 99.04% | 28.88% | 70.157 | 0.77457 |
| shared_seed1 | Effective left | left | 19 → 18 | 99.33% | 96.29% | 3.0344 | 0.43709 |
| shared_seed1 | Effective left | right | 19 → 18 | 99.33% | 56.80% | 42.533 | 0.49515 |
| shared_seed1 | Effective left | both | 19 → 10 | 99.33% | 34.92% | 64.411 | 0.67112 |
| shared_seed1 | Effective right | left | 21 → 18 | 99.47% | 55.80% | 43.671 | 0.48159 |
| shared_seed1 | Effective right | right | 21 → 16 | 99.47% | 95.33% | 4.141 | 0.37061 |
| shared_seed1 | Effective right | both | 21 → 14 | 99.47% | 43.37% | 56.102 | 0.61103 |
| shared_seed1 | Output | left | 47 → 48 | 99.03% | 95.82% | 3.2147 | 0.20653 |
| shared_seed1 | Output | right | 47 → 46 | 99.03% | 96.58% | 2.4545 | 0.14941 |
| shared_seed1 | Output | both | 47 → 50 | 99.03% | 98.29% | 0.74448 | 0.20446 |
| shared_seed1 | Raw E | left | 34 → 21 | 99.01% | 75.99% | 23.013 | 0.50516 |
| shared_seed1 | Raw E | right | 34 → 21 | 99.01% | 75.82% | 23.187 | 0.50517 |
| shared_seed1 | Raw E | both | 34 → 15 | 99.01% | 46.53% | 52.481 | 0.63932 |
| separate_seed1 | Effective left | left | 12 → 12 | 100.00% | 99.99% | 0.0064116 | 0.009402 |
| separate_seed1 | Effective left | right | 12 → 4 | 100.00% | 16.73% | 83.271 | 0.79057 |
| separate_seed1 | Effective left | both | 12 → 6 | 100.00% | 20.08% | 79.917 | 0.74536 |
| separate_seed1 | Effective right | left | 12 → 4 | 100.00% | 15.65% | 84.351 | 0.79057 |
| separate_seed1 | Effective right | right | 12 → 12 | 100.00% | 100.00% | 0.0010606 | 0.0037862 |
| separate_seed1 | Effective right | both | 12 → 6 | 100.00% | 20.31% | 79.683 | 0.74536 |
| separate_seed1 | Output | left | 46 → 46 | 99.20% | 98.56% | 0.63621 | 0.084775 |
| separate_seed1 | Output | right | 46 → 46 | 99.20% | 98.56% | 0.63621 | 0.084775 |
| separate_seed1 | Output | both | 46 → 46 | 99.20% | 98.56% | 0.63621 | 0.084775 |
| separate_seed1 | Raw E_L | left | 13 → 13 | 99.07% | 99.06% | 0.016826 | 0.10561 |
| separate_seed1 | Raw E_L | right | 13 → 9 | 99.07% | 34.66% | 64.413 | 0.68284 |
| separate_seed1 | Raw E_L | both | 13 → 11 | 99.07% | 41.93% | 57.147 | 0.65378 |
| separate_seed1 | Raw E_R | left | 13 → 7 | 99.08% | 28.73% | 70.355 | 0.71174 |
| separate_seed1 | Raw E_R | right | 13 → 13 | 99.08% | 99.07% | 0.011784 | 0.071713 |
| separate_seed1 | Raw E_R | both | 13 → 11 | 99.08% | 42.45% | 56.638 | 0.64973 |

The left, right and joint corrections are reported for every raw, effective-input and output feature. A zero-rank result is empty. Its exact invariance follows from the correction procedure and should be read together with retained energy, projector distance and the original residuals stored in the [final feature CSV](final_features.csv).

## Table 7 · Constituents, cutoff agreement and faithfulness

| Run | Feature | Action | Constituents | Positive cutoff interval | Faithful | Kernel size |
| --- | --- | --- | --- | --- | --- | --- |
| shared_seed0 | Effective left | left | 1d_2, 1d_3, 2d_1, 2d_2, 6d_1 | (0.0043326, 0.27681] | Yes | 1 |
| shared_seed0 | Effective right | right | 1d_2, 1d_3, 2d_1, 2d_2, 6d_1 | (0.0043326, 0.27681] | Yes | 1 |
| shared_seed0 | Output | both | 1d_2, 1d_3, 2d_1, 2d_2, 6d_1 | (0.0043326, 0.27681] | Yes | 1 |
| shared_seed0 | Raw E | both | 1d_2, 1d_3, 2d_1, 2d_2 | (0.27681, 0.28461] | No | 3 |
| separate_seed0 | Effective left | left | 1d_1, 1d_2, 2d_1, 2d_2, 6d_2 | (0.10538, 0.20312] | Yes | 1 |
| separate_seed0 | Effective right | right | 1d_1, 1d_2, 2d_1, 2d_2, 2d_4, 6d_2 | (0.0035473, 0.10538] | Yes | 1 |
| separate_seed0 | Output | both | 1d_1, 1d_2, 2d_1, 2d_2, 6d_2 | (0.10538, 0.20312] | Yes | 1 |
| separate_seed0 | Raw E_L | left | 1d_1, 1d_2, 1d_3, 2d_1, 2d_2, 6d_2 | None | Yes | 1 |
| separate_seed0 | Raw E_R | right | 1d_1, 1d_2, 2d_1, 2d_2, 2d_4, 6d_2 | (0.0035473, 0.10538] | Yes | 1 |
| shared_seed1 | Effective left | left | 1d_1, 1d_2, 2d_1, 2d_2, 2d_3, 6d_2 | (0.006517, 0.14036] | Yes | 1 |
| shared_seed1 | Effective right | right | 1d_1, 1d_2, 2d_1, 2d_2, 2d_3, 6d_2 | (0.006517, 0.14036] | Yes | 1 |
| shared_seed1 | Output | both | 1d_1, 1d_2, 2d_1, 2d_2, 2d_3, 6d_2 | (0.006517, 0.14036] | Yes | 1 |
| shared_seed1 | Raw E | both | 1d_1, 1d_2, 1d_3, 2d_1, 2d_2, 2d_3 | None | No | 3 |
| separate_seed1 | Effective left | left | 1d_1, 1d_2, 2d_1, 2d_3, 6d_1 | (0.009122, 0.31039] | Yes | 1 |
| separate_seed1 | Effective right | right | 1d_1, 1d_2, 2d_1, 2d_3, 6d_1 | (0.009122, 0.31039] | Yes | 1 |
| separate_seed1 | Output | both | 1d_1, 1d_2, 2d_1, 2d_3, 6d_1 | (0.009122, 0.31039] | Yes | 1 |
| separate_seed1 | Raw E_L | left | 1d_1, 1d_2, 1d_3, 2d_1, 2d_3, 6d_1 | None | Yes | 1 |
| separate_seed1 | Raw E_R | right | 1d_1, 1d_2, 1d_3, 2d_1, 2d_3, 6d_1 | None | Yes | 1 |

Multiplicities are discarded when comparing the constituent set with logit scores. The lower cutoff bound is open and the upper bound is closed. An empty or incompatible set has no positive interval. Faithfulness means the direct sum's kernel contains only the identity.

## Projection interventions

| Run | Component | Original validation | Keep only | Remove |
| --- | --- | --- | --- | --- |
| shared_seed0 | 1d_1 | 1,166/1,166 | 18/1,166 | 1,166/1,166 |
| shared_seed0 | 1d_2 | 1,166/1,166 | 18/1,166 | 1,166/1,166 |
| shared_seed0 | 1d_3 | 1,166/1,166 | 18/1,166 | 1,166/1,166 |
| shared_seed0 | 2d_1 | 1,166/1,166 | 53/1,166 | 1,166/1,166 |
| shared_seed0 | 2d_2 | 1,166/1,166 | 57/1,166 | 1,166/1,166 |
| shared_seed0 | 2d_3 | 1,166/1,166 | 9/1,166 | 1,166/1,166 |
| shared_seed0 | 2d_4 | 1,166/1,166 | 18/1,166 | 1,166/1,166 |
| shared_seed0 | 4d_1 | 1,166/1,166 | 7/1,166 | 1,166/1,166 |
| shared_seed0 | 6d_1 | 1,166/1,166 | 669/1,166 | 339/1,166 |
| shared_seed0 | 6d_2 | 1,166/1,166 | 6/1,166 | 1,166/1,166 |
| shared_seed0 | selected_union | 1,166/1,166 | 1,166/1,166 | 14/1,166 |
| separate_seed0 | 1d_1 | 1,166/1,166 | 23/1,166 | 1,166/1,166 |
| separate_seed0 | 1d_2 | 1,166/1,166 | 18/1,166 | 1,166/1,166 |
| separate_seed0 | 1d_3 | 1,166/1,166 | 0/1,166 | 1,166/1,166 |
| separate_seed0 | 2d_1 | 1,166/1,166 | 31/1,166 | 1,166/1,166 |
| separate_seed0 | 2d_2 | 1,166/1,166 | 23/1,166 | 1,166/1,166 |
| separate_seed0 | 2d_3 | 1,166/1,166 | 13/1,166 | 1,166/1,166 |
| separate_seed0 | 2d_4 | 1,166/1,166 | 27/1,166 | 1,166/1,166 |
| separate_seed0 | 4d_1 | 1,166/1,166 | 5/1,166 | 1,166/1,166 |
| separate_seed0 | 6d_1 | 1,166/1,166 | 6/1,166 | 1,166/1,166 |
| separate_seed0 | 6d_2 | 1,166/1,166 | 367/1,166 | 341/1,166 |
| separate_seed0 | selected_union | 1,166/1,166 | 1,166/1,166 | 1/1,166 |
| shared_seed1 | 1d_1 | 1,166/1,166 | 23/1,166 | 1,166/1,166 |
| shared_seed1 | 1d_2 | 1,166/1,166 | 18/1,166 | 1,165/1,166 |
| shared_seed1 | 1d_3 | 1,166/1,166 | 5/1,166 | 1,166/1,166 |
| shared_seed1 | 2d_1 | 1,166/1,166 | 31/1,166 | 1,166/1,166 |
| shared_seed1 | 2d_2 | 1,166/1,166 | 27/1,166 | 1,166/1,166 |
| shared_seed1 | 2d_3 | 1,166/1,166 | 20/1,166 | 1,166/1,166 |
| shared_seed1 | 2d_4 | 1,166/1,166 | 16/1,166 | 1,166/1,166 |
| shared_seed1 | 4d_1 | 1,166/1,166 | 7/1,166 | 1,166/1,166 |
| shared_seed1 | 6d_1 | 1,166/1,166 | 4/1,166 | 1,166/1,166 |
| shared_seed1 | 6d_2 | 1,166/1,166 | 503/1,166 | 358/1,166 |
| shared_seed1 | selected_union | 1,166/1,166 | 1,166/1,166 | 10/1,166 |
| separate_seed1 | 1d_1 | 1,166/1,166 | 23/1,166 | 1,166/1,166 |
| separate_seed1 | 1d_2 | 1,166/1,166 | 16/1,166 | 1,166/1,166 |
| separate_seed1 | 1d_3 | 1,166/1,166 | 4/1,166 | 1,166/1,166 |
| separate_seed1 | 2d_1 | 1,166/1,166 | 52/1,166 | 1,166/1,166 |
| separate_seed1 | 2d_2 | 1,166/1,166 | 12/1,166 | 1,166/1,166 |
| separate_seed1 | 2d_3 | 1,166/1,166 | 81/1,166 | 1,166/1,166 |
| separate_seed1 | 2d_4 | 1,166/1,166 | 8/1,166 | 1,166/1,166 |
| separate_seed1 | 4d_1 | 1,166/1,166 | 16/1,166 | 1,166/1,166 |
| separate_seed1 | 6d_1 | 1,166/1,166 | 992/1,166 | 325/1,166 |
| separate_seed1 | 6d_2 | 1,166/1,166 | 6/1,166 | 1,166/1,166 |
| separate_seed1 | selected_union | 1,166/1,166 | 1,166/1,166 | 16/1,166 |

The same known coefficient-space projector is applied to both effective inputs and output without retraining. These interventions concern the frozen final model.

## Figures and scope

[Prediction curves](learning_curves.png) · [Loss curves](loss_curves.png) · [Summary](summary.json)

[Coefficient curves](coefficient_curves.png) overlay validation accuracy with the two errors.

[Post-ceiling curves](after_accuracy_ceiling.png) begin at the start of the last recorded suffix with 100% validation accuracy. This definition concerns the observed log interval.

Two initialization seeds and one fixed split limit architecture-level conclusions. Sharing changes parameter count and how weight decay acts on the factorization. Post-training character projection and prediction evaluation answer different questions. A faithful corrected representation alone does not establish that the original feature space already obeyed those transformations.

Only final tables, checkpoint-level figure measurements and figures are exported here. Full training histories and optimizer checkpoints remain in the ignored local run directories.
