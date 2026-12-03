# Boundary-positive augmentation development result

Adding the early-contact crops recovers the previously lost cropped-window contact, but increases window false positives and loses a weak contact in a complete training clip. It does not meet the zero-error objective and is not promoted to the public default. All fifteen clips are training sources; both BFMD matches are development sources used to select checkpoints and decoder settings. No sealed v3, BFMD test or legacy inference was opened.

The run uses the raw parent `6c77beb9…`, the native CUDA GRU training policy, frame normalization, seeds 7613/17613, six epochs and learning rate 0.0001. The existing camera and negative recipes are retained, with 448 early-contact sequences appended after the audited unchanged 4,408-example prefix. The total is 4,856 sequences and 912 optimizer updates per member, versus 828 in the negative-only control. This compares whole training recipes, including changed shuffle composition and update count. Neither model uses the Fuzhou review overlay. [Frozen invocation](invocation.json) · [Dataset proposal and verification](../boundary-positive-proposal/README.md)

The candidate selects epochs 4 and 6; the control selected 6 and 4. Candidate/control bounce weights are 0.6/0.4; other decoder settings agree: cutoff 0.45, separation 0.22 s, live weight 0.35, serve boost 0.25, offset gain 0.7. The comparison includes these independently selected decoder settings; it does not isolate a causal weight-only effect.

| Development scope | Tolerance | Negative-only control TP / FP / FN | Negative + positive TP / FP / FN |
|---|---|---|---|
| Fifteen complete training clips, existing references | 100 ms | 214 / 2 / 0 | 212 / 3 / 2 |
| Same fifteen clips | 50 ms | 198 / 18 / 16 | 194 / 21 / 20 |
| Two BFMD development matches, global full-clock matching | 100 ms | 1276 / 64 / 122 | 1275 / 61 / 123 |
| Same matches | 50 ms | 1199 / 141 / 199 | 1194 / 142 / 204 |
| Fixed 102 overlapping windows, enhanced observations | 100 ms | 198 / 13 / 15 | 200 / 18 / 13 |
| Same enhanced windows | 50 ms | 180 / 31 / 33 | 180 / 38 / 33 |
| Same windows, raw observations | 100 ms | 197 / 17 / 16 | 200 / 19 / 13 |
| Same raw windows | 50 ms | 170 / 44 / 43 | 173 / 46 / 40 |

The original false event at frame 0 in `professional_match4_1_15_10` remains. The Bangkok false event moves from frame 53 to 52. The weak true contact at frame 126 in `professional_match4_2_05_07` is lost again. Its confirmed close-up interval [314,316] now receives prediction 318 rather than 317, retaining 100 ms credit but losing 50 ms credit. Fuzhou `1_03_02` changes 77 to 79 against the existing point reference 76, producing a timing FP/FN pair; this is not a third newly invented physical event. [All changed frames and measures](comparison.json)

In enhanced windows, left-edge TP increases 10 to 12 but left-edge FP increases 10 to 15. The targeted `fuzhou_3_02_00` [55,115) window now predicts [56,75,96] for [57,76,97], recovering its first contact at both tolerances. The other new 100 ms left-edge TP is a timing shift 16 to 17 against reference 19 in `fuzhou_3_07_05` [15,75). These overlapping windows reuse cached full-video observations, not a newly initialized pixel tracker. BFMD inside-rally first-hit recovery is 104/140 versus 103/140, and exact rallies 69/140 versus 67/140; the table uses global matching including outside-window detections.

Separately, the frozen Fuzhou pixel-review intervals give conservative farthest-endpoint scores of **58/0/0 at 100 ms** and **45/13/13 at 50 ms** for the same three training clips. The negative-only control gave 57/1/1 and 45/13/13. The frame-79 shift agrees better with that reviewed interval even though it worsens the older point score. Eighteen of 28 representative points are exact. This is non-blind reference sensitivity on training footage, not independent 100% accuracy or grounds to replace the original reports. [Interval sensitivity](interval-sensitivity/model-sensitivity.json)

Training returns native exit 0 after 2528.42 s, including normal module return and the atexit trace. The recorded weight-compaction warning during evaluation remains in stderr. All six downstream subprocesses return 0. Separate-process checks pass source hashes, exact positive/negative sampling audits, strict model version 3, finite arrays, positive scales and ZIP CRC. Both complete-match records reproduce exactly, and an independent Hungarian matcher agrees at both tolerances. The public MP4 module CLI reproduces the first fixed clip's API event objects using the verified pixel cache. [Execution verification](execution-verification.json) · [CLI verification](mp4-cli-verification.json)

The new model SHA-256 is `c9e1809a1edc672dfa96269d1a5b63c7e2121d9eee65d35854502f64f3d9cfa9`. The frozen control remains in [its original archive](../native-backend-boundary-development/README.md), identified by `0cf71dbc…`. `failure-supervision.json` confirms both pre-existing whole-clip false peaks have hit target zero and active loss masks in actual training encoding; they are not omitted negatives. This diagnosis supplies no new inference rule.

Commands, native exit codes, streams, model bytes, predictions and reproduction scripts are preserved. Restore `.py.txt` utilities to their recorded `data/work` paths to reproduce into fresh destinations; frozen runs are not overwritten. `integrity.json` seals archive bytes. The optional augmentation remains available for research, while the public default and first independent-test reports remain unchanged.
