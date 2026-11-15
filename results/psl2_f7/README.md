# Learning multiplication in the projective special linear group over seven elements

The supplied experiments show that a small ReLU network can learn highly accurate multiplication on this nonabelian group, but the route through parameter space matters. A smaller model reaches about 70% validation accuracy; expanding its learned state raises validation accuracy to 100%. A fresh larger model memorizes the training data but remains below 0.3% validation accuracy through 1.2 million updates. These are observations from particular seeds on a fixed split, not a seed-averaged comparison.

The other central finding is that successful multiplication prediction does not make the entire centered logit function a fixed combination of irreducible characters. At the final successful checkpoint, the best such combination explains only 27.23% of its squared norm.

## What the network is asked to learn

The group is

$$
G=\mathrm{PSL}_2(\mathbb{F}_7),\qquad |G|=168.
$$

Every example supplies two randomly labeled group elements and asks for their product. The model receives token labels rather than the entries of their defining matrices. Of the 28,224 ordered pairs, 11,290 are used for training, 2,822 for validation, and 14,112 are reserved for testing. All reported generic experiments share these labels and this split.

The network has separate learned embedding tables for the two operand positions. With row-vector conventions, its candidate scores are

$$
L(g,h)=\mathrm{ReLU}\bigl(E_L[g]W_L+E_R[h]W_R\bigr)U.
$$

The embedding dimension and number of hidden ReLU units specify the model size. Each output has 168 entries, one score (a logit) per possible answer. Softmax over those entries turns scores into probabilities, and cross-entropy penalizes low probability for the true product. Full-batch AdamW updates all parameters from all training pairs at each step. A complete dimension and measurement specification is in [METHODS.md](METHODS.md).

## What happened during training

| Training history | Total updates | Validation correct | Validation accuracy |
|---|---:|---:|---:|
| Smaller model: embedding 32, hidden width 64 | 1,000,000 | 1,977 / 2,822 | 70.0567% |
| Same learned model expanded: embedding 64, hidden width 128 | 1,020,000 | 2,821 / 2,822 | 99.9646% |
| Expanded model continued | 1,120,000 | 2,822 / 2,822 | 100% |
| Fresh model: embedding 64, hidden width 128, seed 17 | 1,200,000 | 8 / 2,822 | 0.2835% |

All three final trajectories have 100% training accuracy. Training accuracy alone therefore fails to distinguish learning a useful multiplication rule from memorizing observed pairs. Uniform random guessing would give about 0.595% expected accuracy.

The smaller model shows a sharp validation improvement around 115,000–125,000 updates, after learning the training examples, before settling near 70%. This delayed improvement is the reported grokking phenomenon. It does not reach full validation accuracy at that size within the recorded budget.

Expansion preserves the old network's predictions initially: old parameter blocks are copied, while newly added hidden units have zero outgoing weights. Subsequent learning can use the extra coordinates and units. Existing Adam moments and step counters are retained, so the transferred state includes both model parameters and optimizer history. The observed improvement is consistent with a useful learned starting point plus additional capacity. It does not establish that size alone caused success, nor that every fresh large initialization must fail. Initialization seeds, training history, and per-update compute differ.

The full table of recorded ablations is in [RESULTS.md](RESULTS.md). Increasing only embedding dimension did not yield a comparable gain over 20,000 adaptation updates; neither did adding a bias. This helps motivate the combined expansion but does not settle which change is necessary.

![Training history of the smaller and expanded model](learning_curves.png)

![Fresh larger model versus the smaller-then-expanded trajectory](fresh_vs_expanded.png)

## What the character analysis measures

For fixed inputs, a model gives a function of the candidate output. To compare these functions across inputs, the report changes coordinates from the candidate to its error relative to the true product:

$$
z=ghx^{-1}.
$$

The correct candidate is the true product and corresponds to the identity in the aligned coordinate. For each input pair, subtract its mean output score to obtain the centered aligned function.

Write this function as

$$
F(g,h;z).
$$

There are two distinct questions. First, is this a class function in the aligned variable, so that it is a linear combination of irreducible characters for each input pair? Second, can the same coefficients work for every input pair? Write the per-input class-function projection and its shared-coefficient average as

$$
C(g,h;z)=\sum_\rho a_\rho(g,h)\chi_\rho(z),\qquad
S(z)=\sum_\rho\mu_\rho\chi_\rho(z).
$$

Here the per-input character coefficient is the inner product of the aligned score function with a known irreducible character. The shared coefficient is its average over all ordered input pairs. Orthogonal projection separates the two errors:

$$
\|F-S\|^2=\|F-C\|^2+\|C-S\|^2.
$$

At the final successful checkpoint, dividing each norm by the norm of the centered logits gives:

- Non-class-function residual: 85.14%.
- Variation of character coefficients across input pairs: 5.37%.
- Total shared-character residual: 85.30%.
- Shared-character explained squared norm: 27.23%.

The percentages in the first three bullets are norm ratios, not energy fractions. The energy calculation is

$$
1-\frac{\|F-S\|^2}{\|F\|^2}\approx0.2723.
$$

Thus most of the failed fit comes from score patterns outside the class-function subspace. Small coefficient variation after projection does not mean the whole score function is close to a shared character formula.

There is no contradiction with perfect classification. Correct classification with a strict winning score requires only

$$
F(g,h;e)>F(g,h;z)\qquad\text{for every }z\ne e.
$$

A residual can change many wrong-answer scores without changing the winner. Consequently, score reconstruction and multiplication accuracy are different measurements. The report contradicts an exact shared-character description at these successful finite checkpoints; it does not prove what happens at infinite training time.

![Character diagnostics throughout the successful trajectory](character_diagnostics.png)

## What this says about representations

The seven-dimensional irreducible representation is prominent in the successful model's post-training diagnostics. Its matrix-coefficient space has dimension 49. At the final expanded checkpoint, this space contains about 94.95% and 94.88% of the centered effective left and right input feature energies, and about 80.75% of the centered output feature energy. Its mean character coefficient is approximately 3.4724, with relative standard deviation 7.33% across input pairs.

A seven-dimensional representation, its 49-dimensional coefficient space, and its one-dimensional character span are different objects. Strong feature energy in the coefficient space can coexist with a substantial non-class-function logit residual. Nonlinear combinations and additional components need not preserve a character-only formula.

The known characters and projectors are used after training. This is evidence of alignment with known representation structure. The supplied analysis does not itself construct and certify a previously unknown action from the learned features. That further claim would require translation operators, span/conditioning checks, held-out equivariance, group-law defects, and suitable random-feature controls. The additive-hidden-component removal is a useful intervention, but it does not isolate the seven-dimensional block or establish a complete causal multiplication mechanism.

## Validation, test, and experimental limits

The expanded checkpoint after the first 20,000 adaptation updates was selected by validation performance and scored 14,105 correct out of 14,112 reserved test pairs: 99.9504%. This provides strong evidence on pairs excluded from gradient training and validation-based checkpoint selection.

The later 1,120,000-update checkpoint was not evaluated on the reserved test split. Its 100% figure is validation accuracy. Character diagnostics average the full group table retrospectively, including pairs reserved for prediction evaluation. They are descriptive analyses, not a separate held-out representation-discovery test. This matters if the same reserved pairs will be used in future claims after inspecting those diagnostics.

The separate structured matrix model explicitly multiplies learned matrices and adds composition and orthogonality objectives. Its success answers a different architectural question and should remain separate from the generic ReLU results.

Useful next experiments would repeat the fresh-versus-expanded comparison across paired seeds, match compute as well as update counts, and separate copied weights from copied optimizer state. On the representation side, extracting an approximate action and testing controlled interventions would address questions that character projection alone leaves open. None of those proposed experiments has been run as part of this review.

## Files and independent verification

The original [reproducibility archive](psl2_f7_reproducible_2026-11-15.zip) contains all 16 final model/Adam checkpoints, source code, configurations, full numeric histories, plots, environment records, and the file manifest. It is preserved byte-for-byte. [RESULTS.md](RESULTS.md) is the supplied results report. [METHODS.md](METHODS.md) is a mathematical-markup reading copy of the supplied methods; the original is inside the archive.

For reproduction, extract the archive and follow its README. It provides environment setup, file/checkpoint verification, short training/resume/expansion checks, figure regeneration, diagnostics, and the long training recipes.

During this review on November 15, 2026, independent CPU float64 evaluation reproduced the recorded training/validation correct counts for all 16 final checkpoints, with losses within the package's stated tolerance. File hashes, dataset regeneration, group checks, and Adam counters passed. A short CPU execution check also verified exact resume behavior and initially prediction-preserving expansion with trainable added units. The successful expanded checkpoint's character and feature diagnostics were independently recomputed. See [independent_verification.json](independent_verification.json) and [expanded_checkpoint_diagnostics.json](expanded_checkpoint_diagnostics.json).

The review did not repeat million-update training or evaluate the reserved test split. Original reserved-test counts above are reported from the supplied logs.
