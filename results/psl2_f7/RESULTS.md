# Recorded results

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
