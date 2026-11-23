# Shared embeddings for PSL2(F7)

A bias-free ReLU network learns multiplication from randomly labeled group elements. Both operands use the same learned table E, with independent maps A and B into the hidden layer. We train a small model and then enlarge its learned state.

| Architecture and stage | Embedding d | Hidden m | Parameters | Last recorded total step | Train correct | Validation correct | Validation accuracy | Validation cross-entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared, small | 32 | 64 | 20,224 | 1,000,000 | 11,125/11,290 | 1,243/2,822 | 44.0468% | 2.187344 |
| Separate reference, small | 32 | 64 | 25,600 | 1,000,000 | 11,290/11,290 | 1,977/2,822 | 70.0567% | 1.0839 |
| Shared, expanded | 64 | 128 | 48,640 | 1,120,000 | 11,290/11,290 | 2,822/2,822 | 100.0000% | 1.871697e-05 |
| Separate reference, expanded | 64 | 128 | 59,392 | 1,120,000 | 11,290/11,290 | 2,822/2,822 | 100.0000% | 0.0002125663 |

| Complete trajectory | First recorded train ≥99% | First recorded validation ≥99% | Difference in steps |
| --- | ---: | ---: | ---: |
| Shared | 1,000,100 | 1,012,800 | 12,700 |
| Separate | 123,000 | 1,010,300 | 887,300 |

| Expanded model | Updates after expansion | Validation correct | Validation accuracy |
| --- | ---: | ---: | ---: |
| Shared | 20,000 | 2,822/2,822 | 100.0000% |
| Shared | 120,000 | 2,822/2,822 | 100.0000% |
| Separate | 20,000 | 2,821/2,822 | 99.9646% |
| Separate | 120,000 | 2,822/2,822 | 100.0000% |

Threshold steps are the first logged measurements at or above 99%. A missing crossing is recorded as null in the machine-readable summary. Correct counts in the training-history table are reconstructed by rounding logged accuracy times split size.

The data comprise 168 group elements and 28,224 ordered pairs, split into 11,290 training, 2,822 validation, and 14,112 reserved test examples. Label seed is 2 and split seed is 1. The shared dataset SHA-256 is `cf29e6c4e897a4e78209e7014e69aa11b36d1f8d217f9b8770d3a98cd63fb5b2`.

Training uses full-batch AdamW with learning rate 0.001, betas (0.9, 0.98), epsilon 1e-08, and weight decay 1. The initial shared run uses seed 0, device mps, and dtype float32.

Initialization uses Gaussian E, W, and U entries with standard deviations 1/√d, 1/√(2d), and 1/√m. W contains the independent operand maps. For a matching seed and size, shared E equals the reference left table initially, and W and U use the same random draws as the separate model. The shared table replaces the two separate lookup tables.

Expansion starts at total step 1,000,000 and uses expansion seed 17. Old parameter blocks and Adam moments are copied, including their step counters. Added embedding coordinates and incoming hidden weights are random. Connections from new coordinates into old hidden units and outgoing weights of new hidden units start at zero. The expanded network initially preserves the smaller model's predictions. Added coordinates have zero Adam moments and inherit their enlarged tensors' counters.

The mathematical dataset matches the archived reference byte for byte.

This is one initialization and one data split for each architecture. Sharing changes parameter count and the factorization affected by weight decay. Expansion changes capacity while retaining training and optimizer history. The observations do not isolate a causal effect of embedding dimension or establish a seed-averaged architecture advantage.

The shared runner uses functional embedding gathers; the archived separate runner uses advanced indexing. Their mathematical forward and gradient calculations are equivalent, but float32 GPU reduction order can differ. These are independently trained trajectories, and the comparison does not establish a bitwise-controlled numerical ablation.

Final small checkpoint features use an SVD energy target of 0.99 and rank cap 84. The residuals below measure the feature space before projector correction.

| Feature | SVD rank | Retained centered energy | Left residual | Right residual |
| --- | ---: | ---: | ---: | ---: |
| Effective left | 18 | 99.0327% | 0.80578 | 0.81137 |
| Effective right | 21 | 99.1509% | 0.82705 | 0.78299 |
| Output | 37 | 99.0050% | 0.78945 | 0.77745 |
| Raw shared E | 31 | 99.3913% | 0.78483 | 0.77573 |

The raw shared table is tested under both actions. Effective inputs are also reported separately because their learned linear maps can emphasize different directions.

Final expanded checkpoint features use an SVD energy target of 0.99 and rank cap 84. The residuals below measure the feature space before projector correction.

| Feature | SVD rank | Retained centered energy | Left residual | Right residual |
| --- | ---: | ---: | ---: | ---: |
| Effective left | 12 | 99.3518% | 0.59763 | 0.70717 |
| Effective right | 12 | 99.3272% | 0.70716 | 0.59762 |
| Output | 50 | 99.2214% | 0.1731 | 0.1731 |
| Raw shared E | 26 | 99.0440% | 0.78157 | 0.78353 |

The raw shared table is tested under both actions. Effective inputs are also reported separately because their learned linear maps can emphasize different directions.

The selected shared checkpoint at total step 1,087,000 scored 14,112/14,112 on the reserved test set (100.0000%), with cross-entropy 1.668623e-05. Selection rule: Highest validation accuracy, then lowest validation loss over the completed expanded stage.

The archived separate model's validation-selected checkpoint at 1,020,000 steps was reported to achieve 14,105/14,112 reserved-test correct (99.9504%). Its 1,120,000-step checkpoint was evaluated on validation only.

[Accuracy curves](learning_curves.png) · [Loss curves](loss_curves.png) · [Machine-readable summary](summary.json)

The separate reference histories come from the [original reproducibility archive](../psl2_f7/README.md). The report stores aggregate measurements and figures. Full training histories and checkpoints remain in the local run directories.
