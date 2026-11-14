# MIT 18.657 Final Project

A small ReLU MLP learns group composition from a fixed subset of the multiplication
table. We track held-out accuracy and compare known representation features with
representations recovered from the network's weights.

## Baselines

| Stage | Group | Ordered pairs | Train / held out | Full-batch updates |
| --- | --- | ---: | ---: | ---: |
| 0 | C5 (addition modulo 5) | 25 | 15 / 10 | 500 |
| 1 | C113 (addition modulo 113) | 12,769 | 3,830 / 8,939 | 250,000 |
| 2 | S5 (permutations of five items) | 14,400 | 5,760 / 8,640 | 250,000 |

C5 verifies the training and checkpoint pipeline. The C113 and S5 models have
separate 256-dimensional operand embeddings, a bias-free ReLU layer of width 128,
and a bias-free classifier with one score per group element. We use full-batch
AdamW (learning rate 0.001, betas 0.9 and 0.98, weight decay 1) and cross-entropy.
The runs use initialization seed 2, relabeling seed 4, and split seed 5.
Both operands and the target are mapped through the same randomly chosen
bijection. Example `(a,b)` predicts the table entry at row `a`, column `b`; S5
composition applies `b` before `a`.

The baseline model and optimizer settings follow
[Chughtai, Chan, and Nanda, Appendix C](https://proceedings.mlr.press/v202/chughtai23a/chughtai23a.pdf#page=13)
and the authors' released
[C113](https://github.com/bilal-chughtai/rep-theory-mech-interp/blob/master/rep_theory/batch_experiments/C113_MLP_seed2/cfg.json)
and
[S5](https://github.com/bilal-chughtai/rep-theory-mech-interp/blob/master/rep_theory/paper/mainline-S5/cfg.json)
configurations. The results here are independent runs with random relabeling,
a separate split, and float32 loss on Apple MPS (CPU for C5).

## Results

| Group | Final training accuracy | Final held-out accuracy | First recorded train ≥99% | First recorded held-out ≥99% |
| --- | ---: | ---: | ---: | ---: |
| [C5](results/c5/summary.json) | 100% | 0% | 100 | — |
| [C113](results/c113/summary.json) | 100% | 100% | 300 | 27,100 |
| [S5](results/s5/summary.json) | 100% | 100% | 400 | 68,800 |

- In [C113](results/c113/irrep_energy.png), both effective input embeddings
  converged to the same six recovered Fourier pairs: 2, 3, 12, 25, 40, and 44.
  The corrected spaces capture 98.6% and 98.3% of the final centered input
  energy, respectively.
- In [S5](results/s5/blind_extraction.png), side-matched recovery found sign
  and two copies of the 4-dimensional standard representation in each effective
  input space (rank 9, essentially all centered energy). The joint left/right
  correction of the inputs retained only sign. The output retained sign and four
  copies of standard (rank 17), capturing 99.25% of its centered energy.
- The shared character fit selected sign and standard for the final S5 logits
  with relative held-out reconstruction error 0.412. Its coefficients were fit
  on training pairs for this diagnostic. Each formal baseline used one seed.

## Reproduce

Use Python 3.10+ with the dependencies below. `--device cpu` and
`--device cuda` are also supported.

```sh
python -m pip install -r requirements.txt
python train.py C5 --output runs/c5
python train.py C113 --device mps --output runs/c113
python train.py S5 --device mps --output runs/s5

for run in c5 c113 s5; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze.py "runs/$run"
    python plot_results.py "runs/$run"
    python export_results.py "runs/$run" "results/$run"
done
```

Each run stores split metadata, metrics, and resumable model/optimizer checkpoints.
Repeat the training command with `--resume` to continue from the latest saved
checkpoint. Training evaluates accuracy before any optimizer update and at
regular intervals throughout the run.

`results/` contains the experiment figures, summary, split metadata, final MLP
weights, and the recovered representation matrices. The two NPZ files are
readable with `numpy.load(..., allow_pickle=False)`. In the representation file,
the leading index of an action array is the relabeled group element; the label
map in `metadata.json` converts it to the canonical group ordering.

## Analysis

Known-feature projection measures the share of weight energy in each cyclic
Fourier or S5 representation block. The logit diagnostic fits character
coefficients for each input pair relative to its true product and checks their
variation across pairs. A shared coefficient vector fitted on training pairs
is evaluated on held-out logits after aligning by the known product.

The extraction uses the group table to define left and right row permutations.
It centers the feature matrix across elements, takes a truncated SVD, and
measures how much each permutation moves the feature space outside itself.
Averaging the projector over both actions and thresholding its eigenvalues
yields a space invariant under both actions. Its fit to the original weights,
rank, retained energy, and comparison with a same-rank row-shuffled subspace
quantify how much structure was already present. We also recover the left and
right operand spaces using their corresponding one-sided actions. Character
information is used afterward to identify the extracted blocks. Faithfulness
measures whether different group elements give distinct transformations on the
recovered space.
