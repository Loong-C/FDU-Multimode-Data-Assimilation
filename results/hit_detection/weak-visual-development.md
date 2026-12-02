# Visual support for weak contact peaks on 15 opened clips

Three hypotheses selected after inspecting three missed contacts from the **same physical match** recover all three on these clips. The original two false positives and one missed close-up interval remain. No production code, reference labels or held-out predictions were changed.

| Cohort and tolerance | Camera model with stationary-flight cleanup | Add strong turn or directly observed arm evidence | Also use the wrist impulse in a long occlusion | Use the subsequent extension maximum in that occlusion |
| --- | --- | --- | --- | --- |
| Nine training clips, 50 ms | 137 / 15 / 15 | 137 / 15 / 15 | 137 / 15 / 15 | 137 / 15 / 15 |
| Nine training clips, 100 ms | 152 / 0 / 0 | 152 / 0 / 0 | 152 / 0 / 0 | 152 / 0 / 0 |
| Six exposed development clips, 50 ms | 58 / 2 / 4 | 60 / 2 / 2 | 60 / 3 / 2 | 61 / 2 / 1 |
| Six exposed development clips, 100 ms | 58 / 2 / 4 | 60 / 2 / 2 | 61 / 2 / 1 | 61 / 2 / 1 |

Counts are TP / FP / FN, including interval-only contacts. All nine training-clip event lists are unchanged. Their earlier, uncorrected reference gives 134 / 18 / 17 at 50 ms and 149 / 3 / 2 at 100 ms for every proposed combination. The six-clip reference still counts false events at frames 0 and 320 and the missed confirmed interval [314, 316].

## What distinguished the three weak peaks

- **Frame 193, near lift.** The incoming and outgoing raw shuttle fits meet within 0.032 image widths, turn by 172°, and change speed from 0.21 to 1.48 widths per second. The nearest anchors are 80 and 40 ms away. Both the near-player box and the near wrist are missing. This is a second use of the detector's shuttle observations. The arm supplies no independent confirmation.
- **Frame 126, far overhead.** Both raw flight legs continue in nearly the same direction, with a 3° change at frame 126. At frame 127 the far player's same wrist has impulse 3.50, an observed shuttle 0.46 body heights from the forearm extension, and upper-body RGB motion above its local background. These signals support the weak network event at 126. The forearm extension is a geometric approximation of the racket.
- **Reference frame 138, near underhand.** Predicted trajectories from raw frames 125–127 and 142–146 suggest a 161° reversal, with a 600 ms gap between observations. Their distance to the moving near hand exceeds one body height. The network event is at 135. The near wrist impulse peaks at 136, 80 ms before the reference. The wrist continues to extend by 0.145 player heights and then retracts. Its first extension maximum is at 139, 40 ms after the reference and inside its annotated 137–139 range. Neither the contact nor the racket tip was observed by the two trajectory fits.

## False positives and transfer

At a network score of at least 0.15, 11 peaks were at least 180 ms from an accepted event in the same main-camera shot. Eight lacked a corresponding missed contact. Two of these eight had a large directional change and three had an observed shuttle close to a forearm extension. Each stricter cue family admitted a single missed contact. Simply admitting the separated weak peaks introduces five false positives on the nine clips at 100 ms and yields 60 / 5 / 2 on the six clips. The archive contains the native fits, motion and forearm distances for all 11 candidates.

Among 208 already-matched network events at that score floor, 41 passed the strong-flight check and 12 passed the direct-arm check. Their union contained 51 events. The two previously confirmed wrist-only rescues were outside the network-peak pool. All existing events were protected. Proximity alone also passes both existing false events. At the false start in match4 the observed shuttle is only 0.15 body heights from the far forearm. Real start-of-clip events in other clips also sometimes have weak wrist motion.

At nominal visual thresholds, lowering the network floor from 0.15 to 0.03 leaves the additions unchanged across 346 total decoded peaks. Tightening all visual checks by 20% leaves only frame 193. When rule selection leaves match4 out, the remaining sources have no missed weak positive and the selector chooses the baseline. The other folds only test false-positive behavior on clips already inspected. For a separate timing check on six already-correct events with visible underhand extension, replacing the baseline time with the extension maximum increases mean absolute error from zero to 72.3 ms and reduces the 100 ms count from six to three. These results do not establish transfer of the three rescue rules.

The archive includes references and source-cache identities, per-clip original and hypothetical predictions, cue ablations, physical-match folds, and full criteria for the 11 separated candidates. To reproduce with the original 15 visual caches, run `python -m scripts.probe_hit_weak_visual --archive results/hit_detection/weak-visual-development.json` from the repository root. [Results and native evidence](weak-visual-development.json) · [Probe source](../../scripts/probe_hit_weak_visual.py) · [Frozen comparison](camera-stationary-development-factorial.json)
