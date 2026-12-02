# Finer decoder cutoffs on two existing checkpoints

The 6-epoch model recovered the contact at frame 126 in the promoted training clip `professional_match4_2_05_07`. Its two complete BFMD validation matches gained ten true positives and five false positives at 100 ms. The 12-epoch model kept every prediction on the 15 training clips and lost four true positives and four false positives on the two complete validation matches at 100 ms. Both selections use the same two BFMD validation matches on which the checkpoints were selected.

## Frozen selection

Each CPU run scored 140 validation rallies once per native, perturbed and raw-augmented group. The search evaluated all 976 combinations of 61 thresholds (0.350 through 0.650 in 0.005 steps), two separation values, two bounce weights, two live weights, one serve boost and two offset gains. Each group's score is averaged across the two matches, then the original objective assigns 0.55 to 100 ms and 0.45 to 50 ms. The [script](../../scripts/probe_hit_decoder_grid.py) specifies the ranges, random seeds, tie breaking, source checkpoint hashes and second direct decoding check.

| Model | Original → selected policy changes | Original CPU objective | Selected CPU objective | Policy file SHA-256 |
|---|---|---:|---:|---|
| 6 epochs | cutoff 0.45 → 0.43 | 0.893894153 | 0.893945560 | `c480ac8d1e12f90d5c8c87a27180bb7c229f4525f81ead03f950f5750f080f70` |
| 12 epochs | cutoff 0.45 → 0.455, live weight 0.22 → 0.35 | 0.895713800 | 0.896788453 | `7e7735f87d58426ee47f7e98a12b06a9b61a86c772ea6b8730e6340ffcf91365` |

The 6-epoch original objective matches the training archive. The 12-epoch training archive records 0.895734556. The original coarse-grid implementation independently reproduced 0.895713800 on CPU. Its low-threshold decode followed by score filtering agreed event by event with a direct decode at 0.45 on all 420 CPU sequences. A paired run of the same checkpoint and inputs on CPU and CUDA reproduced the two count differences. On native China rally 058, peak 216 scored 0.449942315 on CPU and 0.450069984 on CUDA. On perturbed Malaysia rally 061, peak 47 scored 0.450011079 on CPU and 0.449993326 on CUDA. Both peaks are annotated contacts. CUDA reproduced the training counts at both tolerances on the two groups. Every other event frame and peak frame matched across devices in these 140 rallies. The maximum observed composite score difference was 0.000602. Run `python -m scripts.probe_hit_policy_devices` to reproduce the paired check. [Device probe](../../scripts/probe_hit_policy_devices.py) · [Training validation](rally_hit_promoted_frame12.validation.json)

## Downstream comparisons

Values are TP / FP / FN. Each policy was frozen before running these comparisons. The nine original clips use the previously corrected point references. The six promoted clips include confirmed interval contacts. The 102 overlapping, fixed 60-frame windows reuse full-video pixel observations and apply temporal inference within each window. Complete validation matches include predictions outside annotated rally ranges.

| Model | Scope | Original 50 ms | Fine 50 ms | Original 100 ms | Fine 100 ms |
|---|---|---|---|---|---|
| 6 epochs | Nine training clips | 137/16/15 | 137/16/15 | 152/1/0 | 152/1/0 |
| | Six promoted training clips | 61/1/1 | 62/1/0 | 61/1/1 | 62/1/0 |
| | 102 windows, raw track | 169/48/44 | 170/50/43 | 197/20/16 | 198/22/15 |
| | 102 windows, enhanced track | 180/35/33 | 181/36/32 | 198/17/15 | 199/18/14 |
| | Two complete validation matches | 1192/146/206 | 1198/155/200 | 1276/62/122 | 1286/67/112 |
| 12 epochs | Nine training clips | 139/13/13 | 139/13/13 | 151/1/1 | 151/1/1 |
| | Six promoted training clips | 61/1/1 | 61/1/1 | 61/1/1 | 61/1/1 |
| | 102 windows, raw track | 170/49/43 | 169/48/44 | 199/20/14 | 198/19/15 |
| | 102 windows, enhanced track | 181/36/32 | 181/35/32 | 201/16/12 | 200/16/13 |
| | Two complete validation matches | 1195/146/203 | 1193/140/205 | 1278/63/120 | 1274/59/124 |

For each of `frame6` and `frame12`, run `python -m scripts.probe_hit_decoder_grid --model MODEL --stage select` first, then run the same command with `--stage native`, `--stage windows` and `--stage full`. All eight evaluation processes exited 0. The archive contains the full grid, frozen hashes, per-source predictions or scores, original nine-clip references as a separate score, interval scoring, and the per-match CPU/training audit. [Machine-readable report](decoder-fine-development.json.gz)
