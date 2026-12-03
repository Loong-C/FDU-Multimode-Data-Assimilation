# Weight versus decoder-policy diagnosis

Swapping the two existing validation-selected policies changes **none of the fifteen complete-video event frames** for either model. The returned Bangkok frame-53 false positive and recovered Fuzhou frame-126 contact therefore follow the learned weights in this pair, rather than the change in bounce/live coefficients. The enhanced-window left-edge counts also remain unchanged by swapping policies: baseline TP/FP 11/16, boundary TP/FP 10/10 at 100 ms. All six research subprocesses exit 0 and each model's own-policy cell reproduces its previously archived report exactly.

This is a post-hoc fixed 2×2 diagnosis over development data. The two policies were frozen before these crossing runs; no grid search, retraining, default change or independent-test evaluation was performed. Both use cutoff 0.45, separation 0.22 s, serve boost 0.25 and offset gain 0.7. Only bounce/live weights differ: baseline 0.6/0.22, boundary 0.4/0.35. Existing source caches, movies, source times and model hashes were verified. [Plan](plan.json) · [Process results](process-results.json)

Each cell gives TP / FP / FN. Full-video rows use the existing reference, including tolerance credit for a confirmed close-up interval.

| Weights | Policy | 15 videos, 100 ms | Enhanced windows, 100 ms | BFMD global, 100 ms | BFMD global, 50 ms |
|---|---|---|---|---|---|
| Baseline | Baseline | 212 / 2 / 2 | 199 / 17 / 14 | 1275 / 66 / 123 | 1194 / 147 / 204 |
| Baseline | Boundary | 212 / 2 / 2 | 199 / 17 / 14 | 1274 / 67 / 124 | 1193 / 148 / 205 |
| Boundary | Baseline | 214 / 2 / 0 | 197 / 12 / 16 | 1279 / 65 / 119 | 1201 / 143 / 197 |
| Boundary | Boundary | 214 / 2 / 0 | 198 / 13 / 15 | 1276 / 64 / 122 | 1199 / 141 / 199 |

The complete-clock BFMD metrics are supplementary diagnostics; their differences do not override the frozen checkpoint/policy selection objective on native, stress and raw-domain validation groups. Within the 102 windows, the boundary policy retains an additional TP and FP relative to baseline policy on the boundary weights. It does not restore the lost Fuzhou [55,115) left-edge contact. All fifteen videos are training sources and the BFMD matches are development validation, not independent tests.

The head inspection supplies a direct reason that simply raising one global cutoff cannot fix these remaining full-video errors while preserving the recovered hit. Under the candidate's own policy, the Bangkok false event has composite score **0.461177** at source peak 54, while the genuine Fuzhou contact recovered at frame 126 has score **0.453791** at peak 127. The false frame-0 event is higher still at **0.535790**. All three are network detections. A cutoff high enough to remove either false event also rejects that genuine candidate; these comparisons do not propose a new per-clip threshold.

| Case, scored local peak | Baseline hit head | Boundary hit head | Baseline own composite | Boundary own composite |
|---|---|---|---|---|
| False Bangkok visual 53, peak 54 | 0.440696 | 0.461362 | 0.440573 | 0.461177 |
| False Fuzhou first frame 0 | 0.604629 | 0.527661 | 0.615719 | 0.535790 |
| True Fuzhou visual 126, peak 127 | 0.440483 | 0.454042 | 0.440306 | 0.453791 |
| Fuzhou cropped [55,115), reference 57, peak 56 | 0.502176 | 0.426378 | 0.507219 | 0.429575 |

The last row was detected at frame 55 and received 100 ms credit against reference 57 in the baseline; it was already outside the 50 ms tolerance. The negative augmentation lowers its hit head by about 0.076, similar to the roughly 0.077 reduction at the false physical frame 0. This observation motivates investigating the balance and difficulty of boundary supervision, but four post-hoc cases do not establish a general causal mechanism. [All neighboring head values](head-diagnosis.json)

Restore `run.py.txt` and `heads.py.txt` under `data/work/hit_native_policy_factorial/` to reproduce, using the two archived model paths recorded in the plan. The existing `probe_hit_mixed_norm` helpers are reused only to evaluate a supplied model and policies; this experiment does not mix any network members. Six stage reports are gzip-compressed JSON, with SHA-256 coverage in `integrity.json`. The production model and decoder remain unchanged.
