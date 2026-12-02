# Serve-head and timing ablation on the frame-normalized model

Removing the direct serve boost, removing both serve contributions to the composite score, or setting offset gain to zero produced **identical event frames on all 15 opened training clips**. The fixed operating threshold was 0.45. The direct serve boost helps recover BFMD validation contacts.

| Source event | Frozen hit head | Frozen serve head | Composite | Composite without direct boost | Visual result |
| --- | ---: | ---: | ---: | ---: | --- |
| Match4 1_15_10, false opening | .6059 | .1969 | .6168 | .6051 | 0 |
| Bangkok 1_05_02, false mid-rally event | .4544 | .0003 | .45422 | .45421 | 53, visible departure peak 54 |
| Match4 2_05_07, missed reference 126 | .4445 | .0003 | .44422 | .44420 | Unselected peak 127 |
| Bangkok 1_05_02, true opening reference 1 | .5744 | .6738 | .6140 | .5734 | 1, visible departure peak 2 |

The frame-0 and frame-54 false peaks had explicit hit-loss masks and hit targets of zero. On the same unperturbed enhanced inputs the frozen temporal teacher supplied soft serve targets of .153 and .00010 respectively. The teacher's hit probabilities were .485 and .162. Hit labels came from source references. The student hit head alone exceeds threshold in both cases. The frozen teacher's soft auxiliary losses could still affect learned shared representations; decoder ablation cannot identify a training cause. Both false peaks have observed shuttle centers. The actual Bangkok opening is frame **1** in both archived reference versions.

At 100 ms the 15-clip totals remain 152 / 1 / 0 and 61 / 1 / 1 for the historical nine and promoted six respectively. Every clip's first *confirmed* reference is matched. The accepted frame 317 still matches the annotated interval [314,316] within tolerance.

| BFMD validation, full source clock including outside-rally detections | Original policy | Disable direct serve boost |
| --- | --- | --- |
| 50 ms, TP / FP / FN | 1192 / 146 / 206 | 1182 / 139 / 216 |
| 100 ms, TP / FP / FN | 1276 / 62 / 122 | 1264 / 57 / 134 |

The JSON records per-clip event lists for all four policies, per-peak head values and supervision, each first confirmed reference, and both whole-match validation tolerances. Run `python -m scripts.probe_hit_serve_boost` to reproduce with the original visual caches. The probe also saves all native-frame heads under `data/work/hit_promoted_frame_adaptation`. [Full comparison](promoted-frame-serve-ablation.json) · [Probe](../../scripts/probe_hit_serve_boost.py)
