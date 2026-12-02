# Equal-weight temporal and frame-normalized ensemble

A fixed four-member ensemble eliminated the false Bangkok frame 53 and recovered the missed match4 frame 126. It still missed match4 frame 193 and the confirmed close-up interval [314,316]. The extra predictions at frames 0 and 320 remained. On the nine older clips, a Fuzhou reference at frame 76 matched neither policy's prediction at frame 79 (120 ms). The ensemble did not reproduce the gains of both constituent detectors.

Both weight files had identical input centers, scales and pre-serve windows. Each of the two temporal members and two frame-normalized members retained its own forward pass. Their five output logits were averaged with weight 0.25 before the activation functions. The same tracking, camera-run and wrist-rescue pipeline was used throughout. No weight coefficient or threshold was fitted on the 15 clips or 102 camera windows.

At the 0.45 detection cutoff, the mixed peak corresponding to Bangkok 53 scored .300 (temporal .180, frame-normalized .454). The peak for reference 126 scored .452 (.460, .444), whereas the peak for reference 193 scored .401 (.306, .491). Another peak for reference 264 survived averaging at .605 (.443, .713). The strongest peak near the close-up interval moved back from 317 to 320.

| Evaluation | Temporal ensemble | Frame-normalized ensemble | Mixed, temporal policy | Mixed, frame policy | Mixed, validation-selected policy |
| --- | --- | --- | --- | --- | --- |
| Original nine training clips, 50 ms | 138/14/14 | 137/16/15 | 135/17/17 | 136/16/16 | 136/16/16 |
| Original nine training clips, 100 ms | 151/1/1 | 152/1/0 | 151/1/1 | 151/1/1 | 151/1/1 |
| Six promoted training clips, 50 and 100 ms | 59/2/3 | 61/1/1 | 60/2/2 | 60/2/2 | 60/2/2 |
| 102 enhanced camera windows, 50 ms | 172/33/41 | 180/35/33 | 175/34/38 | 175/34/38 | 175/34/38 |
| 102 enhanced camera windows, 100 ms | 189/16/24 | 198/17/15 | 193/16/20 | 193/16/20 | 193/16/20 |
| Two complete BFMD validation matches, 50 ms | 1201/136/197 | 1192/146/206 | 1202/123/196 | 1201/124/197 | 1201/124/197 |
| Two complete BFMD validation matches, 100 ms | 1273/64/125 | 1276/62/122 | 1266/59/132 | 1266/59/132 | 1266/59/132 |

Counts are TP / FP / FN. The two full-match rows include detections outside annotated rallies. The six-clip totals include interval-only contacts. The historical nine-clip rows use adjudicated references; the archive also includes original-reference scores. At 50 ms the mixed detector with the validation-selected policy reduced global false positives to 124, compared with 136 and 146 for its constituent ensembles. At 100 ms the lower false-positive count accompanied a higher miss count of 132, compared with 125 and 122.

The unchanged validation grid used 140 rallies from the two original BFMD validation matches in native, stress and raw-augmentation conditions. It selected the frame model's existing policy before the mixed raw-clip and camera-cut results were scored. The two archived policies differ only in offset gain (0 versus 0.7). These are training and validation comparisons. The weights remain separate source archives.

From the repository root, run `python -m scripts.probe_hit_mixed_norm --stage select`, then repeat with `--stage native`, `--stage windows` and `--stage full`. Pass `--frame-model PATH` if the archived checkpoint has moved from the original working directory. [All three policies and full stage reports](mixed-norm-development.json.gz) · [Probe](../../scripts/probe_hit_mixed_norm.py)
