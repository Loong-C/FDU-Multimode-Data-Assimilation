# Frozen Fuzhou interval sensitivity

Post-hoc non-blind label-audit sensitivity on three existing training/development videos, not an independent accuracy test. No model inference or adjustment.

All values are TP / FP / FN. Full-video predictions are retained, one-to-one DP is used, and the original scores below reproduce the archived original-reference counts. No detector was rerun.

| Model | Tolerance | Original 58 points | Nearest of 58 intervals | Worst case of 58 intervals | 28 representative points, all predictions |
|---|---:|---|---|---|---|
| camera-visible | 50 ms | 44 / 14 / 14 | 58 / 0 / 0 | 45 / 13 / 13 | 25 / 33 / 3 |
| camera-visible | 100 ms | 56 / 2 / 2 | 58 / 0 / 0 | 55 / 3 / 3 | 28 / 30 / 0 |
| promoted-temporal | 50 ms | 45 / 13 / 13 | 58 / 0 / 0 | 47 / 11 / 11 | 25 / 33 / 3 |
| promoted-temporal | 100 ms | 55 / 3 / 3 | 58 / 0 / 0 | 55 / 3 / 3 | 28 / 30 / 0 |
| promoted-frame | 50 ms | 45 / 13 / 13 | 58 / 0 / 0 | 45 / 13 / 13 | 26 / 32 / 2 |
| promoted-frame | 100 ms | 57 / 1 / 1 | 58 / 0 / 0 | 57 / 1 / 1 | 28 / 30 / 0 |

**The representative-only column is a restricted-reference diagnostic:** the other 30 real contacts are not references, so their predictions are mechanically counted as FP. It is not the full-video false-positive rate. No representative or midpoint was invented for the 30 interval-only contacts.

Nearest distance gives an optimistic bound; worst-case distance requires the prediction to be within tolerance of every possible contact time in the bracket. Neither bound is an independent accuracy claim.

Interval durations (last endpoint minus first, not inclusive frame count): {0.0: 2, 40.0: 38, 80.0: 14, 120.0: 4} ms. 18 intervals span more than 50 ms. Four intervals span 120 ms, making a 50 ms worst-case guarantee impossible for any continuous-time prediction; an 80 ms interval permits only its central source frame on this 25 fps clock.

| Model | 50 ms nearest pairs whose truth remains uncertain | 100 ms uncertain pairs | Representative exact / 28 | Representative MAE at 100 ms |
|---|---:|---:|---:|---:|
| camera-visible | 13 | 3 | 19 / 28 | 17.14 ms |
| promoted-temporal | 11 | 3 | 19 / 28 | 17.14 ms |
| promoted-frame | 13 | 1 | 18 / 28 | 17.14 ms |

Of the 28 defensible representatives, 10 equal the old frame and 18 differ. Signed representative-minus-old frame histogram: {-3: 1, -2: 1, -1: 4, 0: 10, 1: 9, 2: 2, 3: 1}. Per-contact signed model errors, exact matched frames, unmatched references, all unmatched predictions, clocks, and source hashes are in `model-sensitivity.json`.

Validation: 200 random point cases agree with the existing event scorer; 400 random interval cases agree with exhaustive unordered matching; all actual scores agree in cardinality and distance with independent assignment. Input/proposal hashes were checked before and after.
