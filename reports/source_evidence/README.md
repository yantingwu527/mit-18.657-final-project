# Sources for the report's experimental data

The D59 and alternate shared S5 data were supplied in the
[November 24 evidence release](https://github.com/yantingwu527/mit-18.657-final-project/releases/tag/repsnn-d59-s5-evidence-2026-11-24).
Archive SHA-256: `5e62162548adec88761af526569c990dc3cad671bfe73d0b669447080ecc1ad1`.
All 273 payload checksums were verified. [SOURCE_README.md](SOURCE_README.md)
preserves the publisher's run identities; [import_manifest.json](import_manifest.json)
maps each imported artifact to its original member and checksum.

| File | Purpose |
| --- | --- |
| [measurements.json](measurements.json) | 171 saved-weight report diagnostics: 57 each for D59 separate/shared and alternate S5 shared |
| [complex_coefficients.csv](complex_coefficients.csv) | Publisher's final normalized character coefficient data |
| `bases/` | Recovered bases and labeled multiplication tables for reconstructing actions |
| `pair_coefficients/` | Frozen final pair-level coefficients and split indices |
| [d59-separate-heldout-accuracy.csv](d59-separate-heldout-accuracy.csv) | Figure 4's 226 perfect-accuracy plateau measurements |
| [psl2-expansion-0-19.csv](psl2-expansion-0-19.csv) | Figure 3's 1,000-update expansion measurements |
| [independent_verification.json](independent_verification.json) | Independent float64 recomputation of all 171 diagnostics and final extraction results |

The separate PSL2 seed-sweep archive was also downloaded and verified:
[release](https://github.com/yantingwu527/mit-18.657-final-project/releases/tag/psl2-f7-seed-sweep-2026-11-23),
SHA-256 `73ef7b546fe0ae7cfc439f84f86253a15dca1ebb3979a93506ac2f4e5f2dc2a7`.
Its report runs are curated under [results/psl2_f7](../../results/psl2_f7/README.md).
The [additional report diagnostics](../repsnn_experimental_diagnostics.json)
and [complex coefficient table](../repsnn_complex_coefficients.csv) supplied in
commit `56caa75` cover C113, separate S5 and the shared/separate PSL2 models.

Original resumable checkpoints remain unchanged in those releases and in a
verified local archive. This Git tree contains model-only final weights and the
measurements used in the report rather than full optimizer histories.

```sh
python reports/import_report_evidence.py /path/to/repsnn-d59-s5-report-evidence-2026-11-24.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reports/verify_source_evidence.py \
    /path/to/extracted/evidence --output /tmp/source-verification.json
```

The publisher's `code/measure_expansion.py` is retained as a source snapshot; it
imports external report modules that were not bundled. Use the independent
verification scripts for checks that do not depend on those external modules.
