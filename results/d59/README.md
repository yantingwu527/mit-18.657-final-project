# D59 report experiments

These are the exact order-118 dihedral runs used in the experimental supplement:
initialization/relabeling/split seeds 2/4/5, d=256, m=128, 250,000 updates.
There are 4,177 training pairs and 9,747 held-out pairs.

| Run | Final held-out | First train ≥99% | First held-out ≥99% |
| --- | --- | --- | --- |
| [Separate](separate-seed2/) | 9,747/9,747 | 500 | 22,000 |
| [Shared](shared-seed2/) | 9,747/9,747 | 500 | 23,000 |

Each directory contains metadata, figure measurements and final native model
weights. The separate model's original weight export and saved-checkpoint
analysis are also retained. Publisher training/extraction sources are in `code/`.
All 114 original checkpoints were independently evaluated, and final projector
corrections, constituents and cutoff intervals were independently recomputed.
The shared 57-checkpoint diagnostic trajectory is included in the common
[report evidence](../../reports/source_evidence/README.md).

Figure 4 uses the separate model: all 226 logged held-out scores from 25,000 to
250,000 updates are perfect, while class error changes from 21.43% to 12.38%
at 50,000 and finishes at 12.42%.
