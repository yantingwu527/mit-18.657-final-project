# Model, data, and measurements

This reading copy restates the supplied METHODS.md with renderer-compatible mathematical markup. The original methods, source code, configurations, complete logs, figures, and final checkpoints remain unchanged in the accompanying archive.

## Data and generic model

The group is

$$
G=\operatorname{SL}_2(\mathbb F_7)/\{I,-I\},\qquad |G|=168.
$$

The code checks every associativity triple and verifies multiplication independently through the faithful action on the eight points of the projective line. Elements are randomly labeled with label seed 2. Split seed 1 divides all 28,224 ordered pairs into 11,290 training, 2,822 validation, and 14,112 reserved test pairs. All generic experiments use this fixed split.

Using row vectors, the model produces a row of 168 candidate scores:

$$
L(g,h)=\operatorname{ReLU}\bigl(E_L[g]W_L+E_R[h]W_R\bigr)U.
$$

The parameter shapes are

$$
E_L,E_R\in\mathbb R^{168\times d},\qquad
W_L,W_R\in\mathbb R^{d\times m},\qquad
U\in\mathbb R^{m\times168}.
$$

The default network has no bias or second hidden layer. Embeddings and weights are initialized with independent Gaussian entries with the scales recorded in the original methods. Parameter count is

$$
336d+2md+168m.
$$

Training uses full-batch cross-entropy on the true product, with AdamW learning rate 0.001, momentum coefficients 0.9 and 0.98, epsilon 0.00000001, and decoupled weight decay 1, unless an ablation explicitly changes it. The original comparisons use initialization seed 0; the fresh large model uses seed 17.

## Expansion

After one million smaller-model updates, embedding dimension grows from 32 to 64 and hidden width from 64 to 128. Old parameter blocks are copied. New embedding coordinates and incoming weights are random; their connections into old hidden units start at zero. New hidden units have zero outgoing weights. Thus expansion initially preserves the predictions. All parameters are then trained jointly.

Adam moments and counters are retained for existing tensor blocks. New coordinates receive zero moments while sharing the old counter of their enlarged tensor. This matters: the expanded run differs from a fresh run in both weights and optimizer state. Expansion seed is 17. The first adaptation lasts 20,000 updates and a further continuation adds 100,000, giving 1,120,000 total updates.

## Character projections

First subtract each input pair's mean output score, obtaining centered logits. Write those centered logits as

$$
\widetilde L(g,h;x)=L(g,h;x)-\frac{1}{168}\sum_{y\in G}L(g,h;y).
$$

For candidate output and aligned error coordinates, use

$$
z=ghx^{-1},\qquad x=z^{-1}gh,\qquad
F(g,h;z)=\widetilde L(g,h;z^{-1}gh).
$$

The correct candidate corresponds to the identity. For an irreducible complex character, define

$$
a_\rho(g,h)=\frac{1}{168}\sum_{z\in G}F(g,h;z)\overline{\chi_\rho(z)},\qquad
\mu_\rho=\frac{1}{168^2}\sum_{g,h\in G}a_\rho(g,h).
$$

Define the per-input class-function projection and the shared-character projection:

$$
C(g,h;z)=\sum_\rho a_\rho(g,h)\chi_\rho(z),\qquad
S(z)=\sum_\rho\mu_\rho\chi_\rho(z).
$$

Norms below average uniformly over all ordered input pairs and aligned candidate elements. Orthogonality gives

$$
\frac{\|F-S\|^2}{\|F\|^2}
=
\frac{\|F-C\|^2}{\|F\|^2}
+
\frac{\|C-S\|^2}{\|F\|^2}.
$$

The two terms separate failure to be a class function from variation of character coefficients between input pairs. These diagnostics use the full table retrospectively; their values are not independent held-out predictive scores.

The complex irreducible dimensions are 1, 3, 3, 6, 7, and 8. The two three-dimensional representations are conjugate. Combining that pair gives real matrix-coefficient spaces of dimensions 18, 36, 49, and 64 for the nontrivial components. The 49-dimensional coefficient space belongs to the seven-dimensional irreducible representation; these are different dimensions and different objects.

Feature-energy projections onto those spaces are separate from the logit-character projections. Known characters and coefficient-space projectors enter post-training analysis, not generic network training.

The additive intervention fits a sum of one-input terms to the hidden activations using training examples, subtracts it, and applies the original output matrix. Its prediction accuracy describes the intervened network.

## Reproduction and scope

The original long training used float32 on Apple MPS. Supplied checkpoints are evaluated independently on CPU in float64. The archive preserves all 16 final model/Adam checkpoints, complete metric histories and the scientific configurations. Intermediate checkpoints and large activation arrays are omitted. Logged intermediate measurements support replotting; new intermediate activation measurements require a new training run. The reserved test set is excluded from the package's verification command.

The structured matrix comparison supplies explicit matrix multiplication and additional composition/orthogonality objectives. It is a separate architecture and is excluded from the generic ReLU comparison. Device-dependent long training trajectories need not be bitwise identical.
