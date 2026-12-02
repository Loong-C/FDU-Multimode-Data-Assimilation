Replacing unreliable Fuzhou hard labels with reviewed points and interval exclusions improves timing against the frozen pixel-review brackets inside those training clips. It does not eliminate errors in the other clips or BFMD validation. Original reference lists and scores are preserved.

The six-epoch paired run starts from the same raw parent as the frame6 control, uses the same frame normalization, data, seeds, learning rate and camera targets, and only enables `--fuzhou-review`. The review supplies 28 representative points and masks 30 interval-only contacts; it does not invent their midpoint or label them negative. Both members select epochs 6 and 4. Model SHA-256: `93f25b5b1650527f1d2adf08d83828e8608ad340fb7e6fbabaa1eab91afcfef8`.

All 3957 training inputs are bitwise identical in the paired dataset audit. The 3653 original BFMD examples have identical inputs and targets; only the hit/offset/mask columns of 12 Fuzhou raw or perturbed sequences change before repetition. Serve, bounce and live soft targets remain identical. The audit replays every RNG call and verifies encoder inputs, while reusing identical BFMD encoded results on the second pass; it does not claim two independent full BFMD encodings. [Dataset pairing](fuzhou-reviewed-dataset-pair-audit.json)

Counts are TP / FP / FN on the source clock.

| Scope | Tolerance | Frame6 control | Reviewed training |
| --- | --- | --- | --- |
| Original nine training clips, prior reviewed reference | 100 ms | 152 / 1 / 0 | 150 / 2 / 2 |
| Same nine | 50 ms | 137 / 16 / 15 | 134 / 18 / 18 |
| Six promoted training clips | Both tolerances | 61 / 1 / 1 | 61 / 1 / 1 |
| BFMD validation, complete-clock global scoring | 100 ms | 1276 / 62 / 122 | 1275 / 62 / 123 |
| Same validation | 50 ms | 1192 / 146 / 206 | 1191 / 146 / 207 |
| 102 fixed windows, enhanced cached observations | 100 ms | 198 / 17 / 15 | 196 / 18 / 17 |
| Same windows | 50 ms | 180 / 35 / 33 | 178 / 36 / 35 |
| Fuzhou58, frozen pixel brackets, worst-case distance | 100 ms | 57 / 1 / 1 | 58 / 0 / 0 |
| Same conservative brackets | 50 ms | 45 / 13 / 13 | 46 / 12 / 12 |

The conservative 100 ms bracket result requires each prediction to lie within tolerance of every possible contact time in the respective bracket. An independent assignment calculation verifies all58, with maximum worst-case distance80 ms. The28 representative points improve from18 to20 exact frames and from17.14 to14.29 ms mean absolute error. These are training-data measurements using a post-hoc pixel review, including targets used by this run; they are not an independent 100% result. Four120 ms brackets cannot support a50 ms worst-case guarantee. [All bracket/point scores](frame-reviewed-interval-sensitivity.json) · [Independent source-clock verification](frame-reviewed-interval-verification.json)

The remaining six-clip errors are false frame0 and missed frame126. The original Fuzhou point metrics get worse and are retained above; the pixel timing and original label metrics must not be silently substituted. No public default is changed. No sealed v3 predictions, BFMD test or legacy data were opened.

Training printed Saved and Selected policy, returned normally from its Python module, and executed the exit callback, but the process still returned1. There was no caught exception, unraisable callback or faulthandler output. A zero-epoch CUDA control with the same tracing wrapper exited0. This narrows the observed failure to after the module return/exit callback, without identifying a responsible library. No failure is suppressed or forced to return0. Independent strict loading, CRC, finite-array checks, official validation and a separate source-clock recomputation passed; the three actual evaluation processes and independent verifier exited0. [Training trace](frame-reviewed-exit-trace.jsonl) · [Execution checks](frame-reviewed-execution-verification.json)

[Invocation](frame-reviewed-training-invocation.json) · [Training selection](rally_hit_frame_reviewed.validation.json) · [Full-video comparison](frame-reviewed-development-comparison.json) · [Full-clock validation](frame-reviewed-full-clock.json) · [Fixed windows](frame-reviewed-camera-windows.json)

Reproduction uses the command in the invocation. Restore the archived full-video evaluator and tracing wrapper to their recorded data/work paths; preserve the pinned proposal bytes. Write fresh outputs to a new work directory to retain these measurements. Training source hashes, source identities and original-clock checks are recorded with the artifacts.
