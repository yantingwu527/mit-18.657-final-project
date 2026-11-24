# Experimental report evidence for D59 and the alternate shared S5 run

This archive supplements the November 24 report reconciliation. It contains the
three local runs that match the report, with 57 original PyTorch checkpoints
per run (weights plus optimizer state), split metadata, complete numeric
training logs, and the available final extraction outputs. Publisher-side
report diagnostics were computed from the original saved weights.

| Directory | Held-out correct at 250,000 steps | First logged held-out 99% |
| --- | ---: | ---: |
| d59/separate-seed2 | 9,747 / 9,747 | 22,000 |
| d59/shared-seed2 | 9,747 / 9,747 | 23,000 |
| s5/shared-seed2-crossing-116700 | 8,640 / 8,640 | 116,700 |

All three use initialization seed 2, label seed 4, split seed 5, embedding
dimension 256, and hidden width 128. D59 has order 118. The S5 result is the
alternate report run. Its raw two-sided correction changes rank from 31 to
17 with 98.53% corrected energy and distance 0.540, distinct from the
75,200-step run already recorded in the repository's S5 comparison.

The report directory contains evaluation measurements and coefficients for
these three runs, reconstructed bases, the D59 plateau readings used in
Figure 4, and the separate PSL2(F7) 0/19 expansion trajectory used in Figure 3.
The latter is a derived numeric table for the existing PSL2(F7) seed-sweep
release; its original checkpoints are in that release. The evidence here
does not identify any additional shared PSL2(F7) runs.

The code subdirectories contain the saved training and relevant extraction
sources. The S5 extraction sources match the hashes recorded in its final
correction summary. In metadata, the linearized pair index is g * |G| + h.
Use torch.load with map_location='cpu' and weights_only=True for checkpoints,
and numpy.load with allow_pickle=False for NumPy files. The SHA256SUMS file
covers all payload members. Run shasum -a 256 -c SHA256SUMS after extraction.
