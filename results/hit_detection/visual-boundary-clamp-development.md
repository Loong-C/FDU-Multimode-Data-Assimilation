# Continuous departure estimates at clip boundaries

On the 15 opened videos, the false contact at frame 0 in `professional_match4_1_15_10` was the only network event whose visual timestamp was clamped to a physical source boundary. Both models followed the same path. The raw shuttle center was (670, 285), the first cleaned departure sample was visible, and a one-frame visual correction proposed frame −1. Clamping returned frame 0. The 12-epoch model's continuous departure estimate was −13.198 ms, and the reviewed model's was −15.526 ms. Both lie nearer to sample 0 than to an extrapolated preceding sample on the 25 fps clock.

The model also produces this pattern on a genuine start-of-window contact. On Bangkok window [95, 155), the manually referenced contact is exactly frame 95. The enhanced-track crop gave peak/departure 95 and score 0.604121. Before rounding, the network's offset was −8.960 ms and the gain of 0.7 put the continuous estimate at 3.160394759 s, or **6.272 ms before the first sample**. On the complete clip, peak/departure 96 had score 0.614543 and a raw offset of −16.405 ms. The continuous estimate was 3.188516734 s. The clean departure was visible in both cases. The complete clip mapped 96 to 95 directly, while the cropped inference mapped 95 to 94 and clamped back to 95. The shuttle moved from (610, 285) to (617, 287) to (637, 280) on frames 94–96. The far-side hand at frame 96 had an impulse of 4.894 and a projected shuttle distance of 0.132 player heights. The preceding annotated contact was 16 frames earlier. [Pose evidence](pose-edge-development.json)

## Counterfactual scoring

Each cell gives TP / FP / FN. The counterfactual omits only visible departures sampled at the very first frame of a physical source or research crop. In particular, departure 1 can still map to visual 0. The whole-video comparison includes the original wrist rescues. Re-running the wrist proposal step after the omission produced the same frames as removing the source-boundary false positive from the completed event list.

| Model and input | Before, 50 ms | Omit, 50 ms | Before, 100 ms | Omit, 100 ms |
|---|---|---|---|---|
| 12 epochs, nine training videos | 139/13/13 | 139/13/13 | 151/1/1 | 151/1/1 |
| Reviewed, nine training videos | 134/18/18 | 134/18/18 | 150/2/2 | 150/2/2 |
| Either model, six promoted videos | 61/1/1 | 61/0/1 | 61/1/1 | 61/0/1 |
| 12 epochs, 102 enhanced windows | 181/36/32 | 180/24/33 | 201/16/12 | 200/4/13 |
| 12 epochs, 102 raw windows | 170/49/43 | 169/41/44 | 199/20/14 | 198/12/15 |

The 217 enhanced-window network events included 13 conversions of a visible departure 0 to visual 0, comprising one TP and 12 FP at 100 ms. Of four additional departure-1 conversions that produced visual 0, two were TP and two FP. The 219 raw-window network events included nine visible departure-0 clamps, comprising the same TP and eight FP. Three additional false positives occurred on unseen departure 0, which has no visual one-frame shift.

Each model produced 212 whole-clip network events across the 15 videos. None had a visible departure at the first frame of an **internal** main-camera segment following another view. The internal-segment counterfactual therefore supplies no empirical test of moving an event onto the preceding view. A preceding physical frame exists at a camera cut, while at the start of a source video only an extrapolated earlier timestamp is available.

## All first-sample departure estimates

These signed offsets are the continuous departure time minus clip/window start, in milliseconds. “Visible” means cleaned shuttle visibility at the decoded departure. A blank means that track variant had no first-sample departure. The complete-video population contributed the two estimates for the same source false positive given above. The following table includes every first-sample departure in the two variants of the 102 windows.

| Window source | Start frame | 100 ms outcome | Raw track | Enhanced track |
|---|---:|---|---:|---:|
| 1_03_02 | 55 | FP | −12.735 visible | −11.660 visible |
| 2_02_05 | 175 | FP | | −16.559 visible |
| 2_02_05 | 215 | FP | −8.531 visible | −5.960 visible |
| 3_18_17 | 135 | FP | −17.465 visible | −18.723 visible |
| 3_18_17 | 335 | FP | −13.755 visible | −16.907 visible |
| 3_18_17 | 415 | FP | −3.904 visible | −5.554 visible |
| 3_18_17 | 455 | FP | +1.311 unseen | −6.960 visible |
| bangkok_1_02_00 | 95 | TP | −6.234 visible | −6.272 visible |
| bangkok_1_02_00 | 215 | FP | +4.049 unseen | |
| bangkok_1_05_02 | 375 | FP | −8.921 unseen | −14.864 visible |
| bangkok_1_05_02 | 655 | FP | −15.015 visible | −15.306 visible |
| match1_1_01_00 | 495 | FP | +8.072 visible | +8.949 visible |
| match1_1_02_00 | 15 | FP | | +1.456 visible |
| match1_1_02_00 | 55 | FP | −16.783 visible | −17.211 visible |

In 13 enhanced-window and ten raw-window events, the continuous target lay outside the decoder's available timestamp interval. Only one event in each variant selected a different *nearest discrete departure* than it would have using source samples beyond the crop. This was `match1_1_02_00` at crop start 55, for which the nearest complete-clock sample was 54. The other out-of-range estimates stayed within half a sampling interval of the selected departure.

The continuous estimate, unclamped visual frame, visibility and physical boundary type can identify timing uncertainty for future comparisons. Rejecting every negative continuous estimate would remove the genuine Bangkok hit. These are previously opened development samples.

Run `python -m scripts.probe_hit_boundary_clamp` from the repository root. The script reproduces the official discretization, checks it against every observed network event, and gives all event-level values, including the feasible frame bounds, model score, source frame and 50/100 ms match status. The CPU run exited 0. [Probe](../../scripts/probe_hit_boundary_clamp.py) · [234 window and whole-clip records](visual-boundary-clamp-development.json.gz)
