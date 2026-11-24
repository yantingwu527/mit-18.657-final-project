# MIT 18.657 Final Project

A small ReLU MLP learns group composition from a fixed subset of the multiplication
table. We track held-out accuracy and compare known representation features with
representations recovered from the network's weights.

## Report reconciliation and Borel subgroup experiments

The [November 24 report audit](reports/report_reconciliation_2026-11-24.md)
maps the supplied draft's tables and figures to repository evidence. D59 source
experiments and the alternate S5 shared run remain unresolved, and the identities
of Table 2's shared multi-seed routes lack matching source evidence. The audit's
all-match condition is unmet, so no old
experiment data was removed.

The [Borel subgroup experiments](results/borel3/README.md) use
the determinant-one upper triangular subgroup of PSL3(F3), of order 108.
The group table is independently checked through its faithful action on 13
projective points. A character table is recovered from central convolution and
certified by exact integer orthogonality and projector identities.

The main plan uses initialization seeds 0 and 1, each with shared and separate
embeddings at `d=256, m=128` for 250,000 full-batch AdamW updates. All four runs
use label seed 2 and split seed 1, with 4,666 training, 1,166 validation, and 5,832
reserved test pairs. The report's class/nonclass denominators and signed
training-RMS-normalized character cutoff are implemented in `borel3_metrics.py`.
They differ from the older analyzer's relative-to-maximum coefficient threshold.

All four fixed-width baselines reached 100% validation accuracy, and their
validation-selected checkpoints each scored 5,832/5,832 on the reserved test
split. No small-to-expanded supplement was needed for these runs.

```sh
for seed in 0 1; do
    for mode in shared separate; do
        run="runs/borel3/${mode}_seed${seed}"
        python train_borel3.py --output "$run" --embedding "$mode" --seed "$seed" --device mps
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze_borel3.py "$run"
        python evaluate_borel3.py "$run" --fixed-final
        python evaluate_borel3.py "$run" --include-test
    done
done
python export_borel3.py --run-root runs/borel3 --output results/borel3
python report_borel3.py --run-root runs/borel3 --output results/borel3
```

Raw logs and resumable Adam checkpoints remain under ignored `runs/`. The compact
results retain final and validation-selected model weights, the group and split
metadata, report tables, figure measurements, and independent CPU float64 scores.
The character table only names the spaces after blind projector correction.

## PSL2(F7) with a shared embedding

The [shared-embedding experiment](results/psl2_f7_shared/README.md) follows the
[group's separate-embedding experiment](results/psl2_f7/RESULTS.md): train a
`d=32, m=64` model for 1,000,000 updates, then expand its learned weights and
Adam state to `d=64, m=128` for another 120,000 updates. A single learned table
`E` serves both inputs; their linear maps remain independent. The two stages
have 20,224 and 48,640 trainable parameters.

The completed shared route reached 100% validation accuracy after expansion.
Its validation-selected checkpoint scored 14,112/14,112 on the reserved test
set. The small model finished at 44.05% validation accuracy. See the
[experiment report](results/psl2_f7_shared/README.md) for the
training comparison and representation diagnostics.

The multiplication table, random labels, and ordered train/validation/test
indices match the supplied archive exactly. There are 11,290 training, 2,822
validation, and 14,112 reserved test pairs. Seed 0 initializes the small model;
seed 17 initializes the added parameters. Training uses the reference full-batch
AdamW settings, float32 on MPS, with an equivalent embedding gather implementation.
Each local route stores source snapshots, environment information, resumable
checkpoints, and complete metrics under the ignored `runs/` directory.

```sh
python train_psl2.py --output runs/psl2_f7_shared/seed0 --device mps
# Repeat the same command with --resume after an interruption.

# After both stages complete, freeze the validation-selected checkpoint and test it.
python evaluate_psl2_shared.py --select-expanded-best runs/psl2_f7_shared/seed0 \
    --include-test

for stage in small expanded; do
    python prepare_psl2_analysis.py "runs/psl2_f7_shared/seed0/$stage"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze.py \
        "runs/psl2_f7_shared/seed0/$stage" --translation-probe --probe-rank-cap 49
done

# Extract the archived reference to regenerate the comparison figures.
python -m zipfile -e results/psl2_f7/psl2_f7_reproducible_2026-11-15.zip \
    runs/psl2_f7_reference
python report_psl2_shared.py --run-root runs/psl2_f7_shared/seed0 \
    --output results/psl2_f7_shared
```

`evaluate_psl2_shared.py` independently evaluates a specified checkpoint using
direct concatenation and CPU float64. `--include-test` evaluates the reserved
test split after checkpoint selection. Representation analysis uses the known
table retrospectively; its logit reconstruction error is distinct from product
prediction accuracy. Small-to-large expansion retains training history, and
these single-seed observations do not establish an average advantage of sharing.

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

## Shared embedding comparison on S5

The shared model looks up both operands in one learned table $E$. Its forward
pass is $U\,\mathrm{ReLU}(AE(g)+BE(h))$, where $A$ and $B$ are trained
independently and $E(g)$ denotes the embedding of label $g$. The separate
model uses an independent lookup table for each operand. In column-vector
notation the embedding map is $L\in\mathbb{R}^{d\times120}$, with
$E(g)=L\,\mathbf{1}_g$ for the one-hot vector $\mathbf{1}_g$. PyTorch stores
the lookup table as $E=L^\top$.

| Embedding dimension $d$ | Hidden width $m$ | Each of $A,B$ | $E$ in PyTorch | $U$ in PyTorch | Separate parameters | Shared parameters |
| ---: | ---: | --- | --- | --- | ---: | ---: |
| 256 | 128 | $128\times256$ | $120\times256$ | $120\times128$ | 142,336 | 111,616 |
| 384 | 192 | $192\times384$ | $120\times384$ | $120\times192$ | 262,656 | 216,576 |

Each pair uses the same 5,760 training and 8,640 held-out examples, as well as
the same relabeling, optimizer, and 250,000 updates. Within a width and seed, the
models start with identical $A,B,U$ and left embeddings. Sharing uses that left
table at both positions from the first update. We use seeds 2, 3, and 4 and
include the original S5 run as the separate 256/128 baseline at seed 2.
At both widths, $d$ is at least the number of group elements. A shared table
whose rows are linearly independent can realize any pair of effective input
tables through separate $A$ and $B$. The comparison therefore tests how sharing
changes the learned factorization and training dynamics, including how weight
decay acts on the two parameterizations.

| Embedding / hidden size | Seed | Separate steps to 99% | Shared steps to 99% | Shared minus separate |
| --- | ---: | ---: | ---: | ---: |
| 256 / 128 | 2 | 68,800 | 75,200 | +6,400 |
| 256 / 128 | 3 | 75,400 | 55,900 | −19,500 |
| 256 / 128 | 4 | 135,200 | 119,400 | −15,800 |
| 384 / 192 | 2 | 32,100 | 22,900 | −9,200 |
| 384 / 192 | 3 | 33,000 | 45,000 | +12,000 |
| 384 / 192 | 4 | 43,700 | 38,300 | −5,400 |

Here 99% refers to held-out accuracy. All 12 runs finished at 100% on held-out
pairs. Sharing reached the threshold earlier in four of six paired runs and
had higher final held-out cross-entropy in four. The median paired change in
steps was −15,800 at 256/128 and −5,400 at 384/192. Increasing both dimensions
advanced the threshold for every tested seed in each architecture.

In every separate run, each raw embedding followed the action of its own
operand side more closely than the opposite action. At 256/128, the shared
models for seeds 2 and 3 each recovered a 17-dimensional space invariant
under both actions, containing sign and the full standard matrix-coefficient
block. The recovered space retained about 98.6% of the centered embedding
energy. Fitted on 80 source elements, the left and right actions had less than
0.008 relative prediction error on the 40 remaining source elements in the
original principal-component scale. Across the other four shared runs, the
recovered spaces retained about 58% to 99% of the energy, and the corresponding
probe errors ranged from 0.41 to 0.81. With three initialization seeds at each
width and one data split, these results show how much the learned structure
can vary even when final prediction accuracy is the same.

[Accuracy curves](results/s5_embedding_comparison/learning_curves.png) ·
[Loss curves](results/s5_embedding_comparison/loss_curves.png) ·
[Paired outcomes](results/s5_embedding_comparison/paired_outcomes.png) ·
[Translation diagnostics](results/s5_embedding_comparison/translation_diagnostics.png) ·
[Raw embedding trajectories](results/s5_embedding_comparison/raw_translation_curves.png) ·
[Comparison summary](results/s5_embedding_comparison/comparison_summary.json)

Training reports the first recorded step at which held-out top-1 accuracy
reaches 99%, along with the final accuracy and cross-entropy. The translation
probe fits each action on 80 source elements and evaluates on 40 other source
elements. It uses up to 17 feature directions fitted to the source split and
compares with a shuffled-label control of the same rank. The probe uses the known
group table and checks the fitted maps before projector correction, including
the composition law and whether the two actions commute. Some targets of
fitting equations are held-out source rows, so this assesses transfer across
source elements and does not treat their embeddings as unseen data. The probe
reports the retained energy because different features can concentrate in
different numbers of directions. The probe reports prediction error in both
whitened coordinates and the original principal-component scale. Whitening
puts weak and strong directions on equal footing. Original-scale error gives
more weight to directions that account for more variation in the embedding.

To reproduce all six pairs in a fresh run directory:

```sh
root=runs/s5_embedding_reproduction
for d in 256 384; do
    m=$((d / 2))
    for seed in 2 3 4; do
        for mode in separate shared; do
            run="$root/d$d-m$m-$mode-seed$seed"
            python train.py S5 --device mps --embedding "$mode" --embedding-dim "$d" \
                --hidden-dim "$m" --seed "$seed" --checkpoint-every 5000 --output "$run"
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze.py "$run" \
                --translation-probe --probe-fixed-rank --probe-rank-cap 17
        done
    done
done
python compare_embeddings.py --output "$root/report" "$root"/d*-seed[234]
```
