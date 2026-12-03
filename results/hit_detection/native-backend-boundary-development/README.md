# Native GRU backend and boundary-negative training

The boundary-negative recipe recovers both original-reference misses in the fifteen training clips, but retains two false positives and loses a genuine contact in a cropped-window diagnostic. It does not meet the zero-error goal. All fifteen clips are training data; both BFMD validation matches select checkpoints and policies. No v3, BFMD test or legacy predictions were opened.

Both runs start from raw parent `6c77beb9…`, use frame normalization, the native CUDA GRU training policy, the same two seeds, six epochs, learning rate 0.0001, camera `visible-events-v2` targets and all fifteen exposed raw clips. Neither uses the Fuzhou review overlay. The candidate appends 451 label-safe flight crops from the five BFMD training matches. The original 3,957 encoded examples were audited separately as unchanged. Adding examples also changes minibatch order and increases updates from 744 to 828 per member; this measures the entire augmentation recipe, not sample content at an equal update budget. [Frozen invocation](invocation.json) · [Optimization scope](optimization-scope.json)

Both runs select epochs 6 and 4. Their validation-selected decoder policies differ: baseline bounce/live weights are 0.6/0.22, candidate 0.4/0.35. Both use cutoff 0.45, separation 0.22 s, serve boost 0.25 and offset gain 0.7. The comparison therefore includes independently selected operating policies.

| Development scope | Tolerance | Baseline TP / FP / FN | Boundary candidate TP / FP / FN |
|---|---|---|---|
| Original nine training clips, existing reviewed reference | 100 ms | 151 / 1 / 1 | 152 / 1 / 0 |
| Same nine clips | 50 ms | 136 / 16 / 16 | 136 / 17 / 16 |
| Six promoted training clips, including confirmed interval credit | 100 ms and 50 ms | 61 / 1 / 1 | 62 / 1 / 0 |
| Two BFMD validation matches, complete-clock global matching | 100 ms | 1275 / 66 / 123 | 1276 / 64 / 122 |
| Same validation matches | 50 ms | 1194 / 147 / 204 | 1199 / 141 / 199 |
| Fixed 102 overlapping windows, enhanced cached observations | 100 ms | 199 / 17 / 14 | 198 / 13 / 15 |
| Same enhanced windows | 50 ms | 181 / 35 / 32 | 180 / 31 / 33 |
| Same windows, raw observations | 100 ms | 198 / 20 / 15 | 197 / 17 / 16 |

The candidate recovers frame 126 in `professional_match4_2_05_07`. It also moves Fuzhou `1_03_02` from frame 79 to 77, gaining credit against the existing frame-76 reference, while reintroducing false frame 53 in `bangkok_1_05_02`. False frame 0 in `professional_match4_1_15_10` remains. Consequently the fifteen-clip 100 ms result is **214 / 2 / 0**, with precision 99.07% and recall 100%, conditional on those existing training references. A prediction at frame 317 still receives tolerance credit for confirmed interval [314,316]; exact close-up timing is not established.

Enhanced-window left-edge FP falls from 16 to 10, but left-edge TP also falls from 11 to 10: `fuzhou_3_02_00` window [55,115) loses a genuine contact. The Bangkok [95,155) boundary example is not the lost left-edge TP. Total window recall declines. Inside BFMD rally windows, first-hit recall decreases from 105/140 to 103/140, and exact rallies from 68/140 to 67/140. Global metrics include outside-window detections; the publisher trajectories are still restricted by their original annotation availability. Window metrics reuse cached full-clip observations, overlap, and do not measure a newly started pixel tracker. [All measures and changed frames](comparison.json)

Supplementary timing sensitivity preserves the previously frozen Fuzhou pixel review and the same predictions. At the conservative farthest endpoint of each reviewed interval, baseline/candidate score 58/0/0 versus 57/1/1 at 100 ms, and 46/12/12 versus 45/13/13 at 50 ms. Thus the old-reference gain is not a corresponding improvement in reviewed timing. Both have 18 exact matches among 28 representative points. This diagnostic was added after the baseline result was seen; it is neither an independent test nor a reason to overwrite old references. The nearest-interval optimistic scores and the restricted 28-reference column cannot establish full-video zero errors. [Interval methods and per-event evidence](interval-sensitivity/model-sensitivity.json)

The complete training processes return native exit **0** in 1027.13 s and 1015.45 s. Both retain the recorded cuDNN weight-compaction warning during evaluation; no failure status is hidden. ZIP CRC, finite arrays, positive scales, strict version-3 loading, source hashes, dataset provenance and every event/peak timestamp pass separate-process checks. Both full-match records reproduce exactly, and independent Hungarian matching agrees with global TP/FP/FN at both tolerances. Full-video, window, BFMD and verification subprocesses all return 0. The public MP4 module CLI also returns 0 for the first fixed development clip and reproduces all sixteen API event objects exactly, using verified cached pixel observations. [Baseline verification](baseline/execution-verification.json) · [Candidate verification](boundary/execution-verification.json)

The baseline model SHA-256 is `e94590bbaa686a47e7d89c46bebba59b54fbd47f0918e34623171adb65ec6500`; candidate is `0cf71dbc974d8e6e3feb9330f9fa1583bf3dda02d49317ef796e51286d8cead0`. The public default remains unchanged. The older cuDNN frame model is a historical diagnostic, not the matched control for this recipe.

For reproduction, use commands recorded in the invocation and process JSON files, writing fresh outputs under `data/work`. Restore the `.py.txt` utilities in `reproduction/` to their recorded `data/work/` paths if needed. The runner refuses to overwrite an existing frozen plan or started training trace. Each model, report, raw terminal stream, prediction and reproduction script is covered by `integrity.json`. Existing first-test results and frozen reference files remain untouched.
