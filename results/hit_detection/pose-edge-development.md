# Wrist evidence at clip and camera-window boundaries

All four predictions within 100 ms of a source-video edge in the 15 training clips fell near the left edge. The three confirmed hits and the false alarm all had an outgoing shuttle track with insufficient pre-event observations to fit an incoming track. Their hand-motion measurements overlapped.

| Whole clip | Predicted / reference frame | Closest observed shuttle to forearm extension, in player heights | Highest impulse within 0.50 heights, observed or extrapolated |
|---|---|---:|---:|
| `1_03_02` | 2 / 2 | unavailable | unavailable |
| `bangkok_1_05_02` | 1 / 1 | 0.384 | 5.36 |
| `professional_match4_1_15_10` | 0 / false positive | 0.152 | 1.96 |
| `professional_match4_2_14_17` | 2 / 2 | 0.516 | 1.77 |

At the last contact, the manually reviewed player is on the near side. Its strongest qualifying wrist in the projected image belongs to the far-side track. In `1_03_02`, even the most active available wrist had impulse 0.76. Forearm projection and wrist speed alone would discard genuine starts under an impulse threshold of 2.

## Fixed 102 windows

Every window begins on the previously defined 15 + 40k source-frame grid and spans 60 frames. Only references inside the crop count. A pose supports a candidate in the following table when a reliable elbow/wrist estimate is within 0.50 player heights of an observed shuttle in the same frame. The impulse bins describe the strongest qualifying hand within 80 ms of the candidate. In-window position estimates, smoothing and derivatives use observations from that window's continuous main view. Cached pixel observations come from the full clip.

| Track input and edge | Actual | Candidates | Impulse unavailable | <1 | 1 to <2 | 2 to <3 | ≥3 |
|---|---|---:|---:|---:|---:|---:|---:|
| Enhanced, left | TP | 12 | 6 | 1 | 0 | 2 | 3 |
| Enhanced, left | FP | 16 | 10 | 3 | 1 | 1 | 1 |
| Enhanced, right | TP | 7 | 4 | 0 | 1 | 1 | 1 |
| Raw, left | TP | 11 | 5 | 1 | 0 | 2 | 3 |
| Raw, left | FP | 15 | 9 | 3 | 1 | 1 | 1 |
| Raw, right | TP | 8 | 4 | 0 | 1 | 2 | 1 |

Neither variant produced a right-edge false positive. The two left-edge enhanced false positives with impulse ≥2 lie only one and two source frames after annotated contacts outside their crops. Such timing allows an actual follow-through to overlap a false event at the new boundary. Eight of the 16 enhanced left-edge false positives fell within 100 ms after an out-of-window reference and remained false positives under the frozen in-window evaluation. The two variants share all 102 windows.

The analysis used the published 12-epoch checkpoint's original policy. No new policy was selected. Reproduce with `python -m scripts.probe_hit_pose_edges --output results/hit_detection/pose-edge-development.json`. The JSON includes all edge candidates, observed-only and extrapolated geometry, per-hand witness identity, and hashes of the source reports. [Probe](../../scripts/probe_hit_pose_edges.py) · [Candidate evidence](pose-edge-development.json)
