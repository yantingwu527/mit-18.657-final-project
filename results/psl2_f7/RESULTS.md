# Recorded results

[Seed sweep and recovered representations](#seed-sweep-and-recovered-representations)

The full numeric histories are under `logs/`; configurations and their parent relationships are in `configs/experiments.json`. Unless explicitly stated, scores below refer to the 2,822-pair validation split. These are observations from the recorded seeds and split, not averages over independent repetitions.

## Generic ReLU experiments

| Configuration or training history | Final total updates | Validation correct | Accuracy |
|---|---:|---:|---:|
| m=128,d=64, seed 0 | 100,000 | 3 | 0.1063% |
| m=128,d=32, seed 0 | 100,000 | 4 | 0.1417% |
| m=64,d=32, seed 0 | 100,000 | 13 | 0.4607% |
| m=64,d=32, seed 0 | 1,000,000 | 1,977 | 70.0567% |
| m=64,d=64, seed 0 | 1,000,000 | 6 | 0.2126% |
| m=128,d=32, seed 0 | 1,000,000 | 3 | 0.1063% |
| Smaller model → m=128,d=64, +20k | 1,020,000 | 2,821 | 99.9646% |
| Same expanded model, +100k more | 1,120,000 | 2,822 | 100% |
| Fresh m=128,d=64, seed 17 | 100,000 | 6 | 0.2126% |
| Same fresh trajectory continued | 1,200,000 | 8 | 0.2835% |

The smaller m=64,d=32 model undergoes a sharp generalization transition around 115k–125k updates and approaches a 70% plateau. Expanding this learned model substantially improves validation predictions. The fresh large seed-17 model fits every training pair but shows no grokking transition through 1.2M updates. At the matched 1.12M count, it has 7/2,822 correct validation predictions. Initialization seeds and per-update compute differ between these histories.

Twenty-thousand-update adaptations from the one-million-update smaller model also include adding a hidden bias, expanding only d to 64, and changing weight decay to 0.3 or 3. Their final validation accuracies are approximately 69.6315%, 69.7378%, 74.8760%, and 39.2984%, respectively. Exact logged metrics and all settings are included. The optional second hidden layer is implemented but was not used in a recorded experiment.

## Continuing the successful expanded model

| Measurement | After 20k expanded updates | After 120k expanded updates |
|---|---:|---:|
| Validation accuracy | 99.9646% | 100% |
| Validation cross-entropy | 0.001628089 | 0.000212584 |
| Non-class-function relative RMS | 0.880217 | 0.851355 |
| Input-dependent-coefficient relative RMS | 0.064124 | 0.053711 |
| Total shared-character relative RMS | 0.882550 | 0.853048 |
| Shared-character logit energy | 22.1106% | 27.2309% |

Most continuation gains stabilize after roughly 60k–70k additional updates. The shared 7-dimensional character coefficient rises from 3.3102 to 3.4724, while its relative variation falls from 0.09177 to 0.07329. The remaining non-class-function residual is substantial despite perfect validation accuracy. Ratios for the 3/conjugate-3 and 8 components increase because their shared means approach zero.

## Test evaluation and the separate structured model

The generic expanded model's validation-selected checkpoint at 1,020,000 updates scored **14,105/14,112 = 99.9504%** on the reserved test split. This checkpoint is also that run's final checkpoint and is included. The later 1,120,000 checkpoint and the fresh 1.2M model were not evaluated on the reserved test split. Their 100% and 0.2835% figures are validation scores.

The separately named `goal_matrix7_20k_seed0` experiment learns 7×7 matrices and supplies an explicit matrix-product operation, a composition objective, and an orthogonality penalty. Its results are excluded from the generic ReLU comparison. A validation-selected checkpoint at step 1,600 scored 100% test accuracy; the package includes the run's **final 20,000-update checkpoint**, not that earlier selected checkpoint. The original selection/test records remain in the logs. No structured-model weights or outputs were used to initialize or supervise the generic ReLU models.

## Included evidence

Every delivered run has its complete training/validation metric history, final scientific configuration, final model/Adam checkpoint, and recorded summaries. Diagnostic histories and the figures' measurement tables are included where computed. Intermediate checkpoints and large activation arrays are omitted. Figures can be regenerated from their logged numeric measurements; additional intermediate checkpoint analyses require rerunning the corresponding training configuration.


## Seed sweep and recovered representations

The generic ReLU model reached perfect validation accuracy using either the six-dimensional or the seven-dimensional irrep of the group. The three expansions of the original base checkpoint relied on the seven-dimensional irrep. The independently initialized model relied on the six-dimensional irrep before and after expansion.

### Training and validation

All runs used the same labeled multiplication table and the same 2,822-pair validation split. Base seed 0 is the original one-million-update checkpoint. Expansion seeds 18 and 19 start from that checkpoint and vary the initialization of the added parameters. Base seed 1 starts from scratch with the same smaller architecture and uses the original expansion seed, 17. Each expansion runs for 20,000 updates followed by a 100,000-update continuation. A second from-scratch seed was canceled before training.

| Base seed | Expansion seed | Total updates | Validation correct | Accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 0 | — | 1,000,000 | 1,977 | 70.06% |
| 0 | 17 | 1,020,000 | 2,821 | 99.96% |
| 0 | 17 | 1,120,000 | 2,822 | 100% |
| 0 | 18 | 1,020,000 | 2,821 | 99.96% |
| 0 | 18 | 1,120,000 | 2,822 | 100% |
| 0 | 19 | 1,020,000 | 2,821 | 99.96% |
| 0 | 19 | 1,120,000 | 2,822 | 100% |
| 1 | — | 100,000 | 2,770 | 98.16% |
| 1 | — | 1,000,000 | 2,817 | 99.82% |
| 1 | 17 | 1,020,000 | 2,822 | 100% |
| 1 | 17 | 1,120,000 | 2,822 | 100% |

### Recovered multiplicities

We center each feature matrix over the group labels and retain principal directions accounting for 99% of its squared singular-value energy. We average the resulting projector over the corresponding translation action for an input and over both actions for the output, then keep eigenspaces with eigenvalues at least one half. Character inner products give the multiplicities of the recovered subspaces. The effective inputs are the embeddings after their respective linear maps into the hidden layer. Output counts are the same under either regular action.

| Base seed | Expansion seed | Effective left input | Effective right input | Output |
| ---: | ---: | --- | --- | --- |
| 0 | 17 | two seven-dimensional copies | two seven-dimensional copies | seven seven-dimensional copies |
| 0 | 18 | one six-dimensional and two seven-dimensional copies | two seven-dimensional copies | seven seven-dimensional copies |
| 0 | 19 | one seven-dimensional copy | one seven-dimensional copy | seven seven-dimensional copies |
| 1 | 17 | one six-dimensional copy | one six-dimensional copy | six six-dimensional copies |

These are the final expanded checkpoints. The two raw embeddings each recover one six-dimensional and two seven-dimensional copies for seed pairs 0/17 and 0/18, while seed pair 0/19 recovers one seven-dimensional copy on the left and two on the right. Both raw embeddings for seed pair 1/17 recover one copy of each irrep. Raising the energy cutoff to 99.9% adds six copies of the six-dimensional irrep in the output for seed pairs 0/17 and 0/18. The final effective input and output counts for seed pair 1/17 agree at both cutoffs.

### Projection ablations

We apply the irrep’s orthogonal matrix-coefficient projector to each effective input and the output before scoring. Keeping only the indicated irrep preserves all 2,822 correct validation predictions for each final checkpoint. Removing it gives the following counts.

| Base seed | Expansion seed | Projected irrep | Keeping only this irrep | Removing this irrep |
| ---: | ---: | --- | ---: | ---: |
| 0 | 17 | seven-dimensional | 2,822 | 74 |
| 0 | 18 | seven-dimensional | 2,822 | 146 |
| 0 | 19 | seven-dimensional | 2,822 | 14 |
| 1 | 17 | six-dimensional | 2,822 | 14 |

The unexpanded seed-1 checkpoint already recovered one copy of the six-dimensional irrep per effective input and six copies in the output. Its unmodified predictions got 2,817 validation pairs correct. Keeping only the six-dimensional coefficient space gave 2,822 correct, and removing it left 19 correct. The seed sweep therefore shows a change in the representation used for prediction when the base initialization changes, even though all four expanded models reach the same validation accuracy. The new runs were scored on validation pairs. The earlier reserved-test results are recorded above.

### Data and reproducibility

The release archive contains all 1,375 saved checkpoint files, full training and validation histories, configurations, figures, analysis code, and a checksum manifest. Inside the archive, `psl2-f7-seed-sweep/representation_summary.json` records the checkpoint-level multiplicities at both cutoffs, validation scores, and ablations for both irreps. [Seed sweep release](https://github.com/yantingwu527/mit-18.657-final-project/releases/tag/psl2-f7-seed-sweep-2026-11-23) · [Download full results archive](https://github.com/yantingwu527/mit-18.657-final-project/releases/download/psl2-f7-seed-sweep-2026-11-23/psl2-f7-seed-sweep-results.tar.gz)
