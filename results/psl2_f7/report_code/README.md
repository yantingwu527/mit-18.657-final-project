# Source snapshots and compact-model verification

`train.py`, `finetune.py`, `group_data.py`, `training_diagnostics.py` and
`requirements.lock` are exact source snapshots from the original PSL2(F7)
reproducibility archive. The released seed-sweep `train.py`, `finetune.py` and
`group_data.py` are byte-identical to those originals. The source hashes and
archive-member origins are in [source_manifest.json](source_manifest.json).

`analyze_sweep.py` and `analyze_reference.py` preserve the seed-sweep analysis
script and the version of its imported analyzer distributed with that release.
These historical scripts expect the original archive directory layout and
native Torch optimizer checkpoints. They are preserved to identify the original
methods; running them against the compact NPZ package requires adapting their
input paths and loaders.

`verify_weights.py` is the portable verifier for the compact package. It loads
only numeric NPZ arrays, independently computes the network by direct operand
concatenation in NumPy CPU float64, checks the recorded endpoint predictions,
losses and threshold measurements, and reproduces the original selected test
score. It also independently aligns candidate logits by `z=ghx^-1`, averages
directly over conjugacy classes, and checks class/nonclass errors against the
supplied endpoint diagnostics. It uses no character table for this check.
It does not train models or select a new test checkpoint.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python results/psl2_f7/report_code/verify_weights.py
```
