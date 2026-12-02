Extending the frame-normalized adaptation budget from 6 to 12 epochs slightly improves the existing BFMD validation results but does not eliminate raw-video errors. Both candidates start from the same raw parent; the cosine learning-rate period changes with the epoch budget, so their first six epochs are not identical. All fifteen raw clips remain training data, and the original BFMD validation set selects checkpoints and policies. The newly reviewed Fuzhou proposals are not used.

The selected member epochs are 10 and 8. Model SHA-256: `f489c3e1c0df201cdfaee6a7685da008f0f948ea13d5fc03fdf29536b5bf1d15`. Counts are TP / FP / FN on the source clock.

| Scope | Tolerance | 6 epochs | 12 epochs |
| --- | --- | --- | --- |
| Original nine training clips, previous reviewed reference | 100 ms | 152 / 1 / 0 | 151 / 1 / 1 |
| Same nine | 50 ms | 137 / 16 / 15 | 139 / 13 / 13 |
| Six promoted training clips | Both tolerances | 61 / 1 / 1 | 61 / 1 / 1 |
| BFMD validation, complete-clock global scoring | 100 ms | 1276 / 62 / 122 | 1278 / 63 / 120 |
| Same validation | 50 ms | 1192 / 146 / 206 | 1195 / 146 / 203 |
| 102 fixed windows, enhanced observations | 100 ms | 198 / 17 / 15 | 201 / 16 / 12 |
| Same windows | 50 ms | 180 / 35 / 33 | 181 / 36 / 32 |

Bangkok frame53 is no longer reported. In the promoted six, frame126 is recovered while frame193 is lost; false frame0 remains. The Fuzhou old frame76 now maps to79, a 120 ms error under the retained prior point reference. The separately frozen pixel review supports interval78-80; that finding is not substituted into this experiment's original scores. The confirmed close-up interval receives tolerance credit, not an exact-contact guarantee. Synthetic windows reuse cached full-clip observations and overlap.

The training process again printed Saved and Selected policy, then returned 1 without a traceback. Independent strict loading, CRC and finite checks pass; both the official complete-clock validation and a separate recomputation exited0, agreeing on all140 rallies and all1341 events. Fifteen-video and window evaluations also exited0. The cause of the training-process termination remains unresolved. [Execution verification](promoted-frame12-execution-verification.json) · [Full-clock validation](promoted-frame12-full-clock.json)

[Invocation](promoted-frame12-training-invocation.json) · [Training/selection](rally_hit_promoted_frame12.validation.json) · [All training clips](promoted-frame12-training-clips.json) · [Changes and remaining errors](promoted-frame12-development-comparison.json) · [Fixed windows](promoted-frame12-camera-windows.json)

The public default is unchanged; no sealed v3 predictions, BFMD test, or legacy data were opened. Restore the archived evaluator to `data/work/hit_promoted_frame12_adaptation/evaluate_training_clips.py` with the corresponding model in that directory to reproduce full-video scoring. Use fresh work outputs to preserve these records.
