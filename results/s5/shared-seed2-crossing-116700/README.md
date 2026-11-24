# Alternate shared S5 run used in the report

This is the report's seed-2 trajectory crossing 99% held-out accuracy at 116,700
updates. It is distinct from the archived 75,200-step shared comparison run.
Final training and held-out scores are 5,760/5,760 and 8,640/8,640.
Dimensions are d=256, m=128 and the initialization/relabeling/split seeds are 2/4/5.

The final raw shared table's joint correction is rank 31→17, retaining 98.53%
centered energy with normalized projector distance 0.540. Its constituents are
sign and standard, with positive cutoff interval (0.00311, 0.49898] to displayed
precision. All 57 saved-weight diagnostics and the final corrections were
independently recomputed.

Metadata, native final weights, prediction curves and final actions are here;
training/extraction sources are in [../code/](../code/). Character coefficients,
recovered bases and the 57-checkpoint report measurements are in the common
[source evidence](../../../reports/source_evidence/README.md).
