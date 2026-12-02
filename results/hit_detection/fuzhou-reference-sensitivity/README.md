# Frozen-reference sensitivity companion

This is a post-hoc sensitivity analysis of three already trained/developed Fuzhou clips, using only existing predictions from camera-visible, promoted-temporal, and promoted-frame. The 58-contact proposal was frozen before these predictions were read. The proposal and its archive manifest remain unchanged. This analysis is not an independent accuracy test, model selection result, or a claim of 100% general accuracy.

See `model-sensitivity.md` for the comparison and `model-sensitivity.json` for every match, unmatched prediction, source clock, representative-frame error, and input SHA-256. Original-point scores reproduce both the counts and one-to-one pairs in each archived original-reference report. All existing predictions count in every scoring variant. In the 28-representative subset, this mechanically counts predictions of the other 30 actual contacts as FP; those subset FP values are not the full-video false-positive rate.

The nearest-interval distance is optimistic. The worst-case distance requires agreement with every possible time in the inclusive interval. At 50 ms, four 120 ms intervals cannot receive a worst-case guarantee for any possible prediction; this is uncertainty in the reference timing, not evidence that a contact was absent. The script never makes a midpoint label for the 30 interval-only contacts.

To reproduce from the repository root, retain the three existing development reports, nine prediction JSON files, and three original-clock shuttle CSV files listed and hashed in `model-sensitivity.json`. No weights or detector inference are required.

```powershell
Copy-Item -Path 'results/hit_detection/fuzhou-reference-sensitivity/score_model_sensitivity.py' -Destination 'data/work/fuzhou_full_reference_review/score_model_sensitivity.py'
D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.score_model_sensitivity
```

The script verifies the frozen proposal's exact bytes (`1dbc86cbca3ab62c62b687ae84f2c0e714a7fbf79a3d22ccadd6b4bd045c7af4`), exact prediction time-to-frame agreement with the original source clocks, every input's hash before/after, and one-to-one score equivalence with independent assignment. Two hundred point cases also agree with the existing scorer, and 400 random interval cases agree with exhaustive unordered matching. Regeneration changes only the report creation timestamp and corresponding report hash when observations are unchanged.

The archive uses byte hashes. Reproduction of the older proposal's external text-file verification may require the original checkout line endings; content-equivalent LF/CRLF files have different byte hashes. This companion neither relaxes those checks nor rewrites the original proposal. Binary video/image identity and original numerical timestamps are unchanged.
