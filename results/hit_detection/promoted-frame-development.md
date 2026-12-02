The optional frame-normalized model improves some contact recall, but does not reach zero errors and does not improve every timing measure. All fifteen raw clips are training sources. The two BFMD validation matches also select checkpoints and decoder policies; none of these measurements is an independent test.

The paired runs use the same raw parent, source clips, seeds, six epochs, learning rate and visible-events-v2 camera targets. Only the student's normalization changes; the frozen temporal teacher supplies the same auxiliary targets. The selected frame model uses epochs 6 and 4. Its SHA-256 is `e47cc193db24db4fe33c5e75f96bd01ba600ad3236e46dac8eead45e69ca8038`. [Invocation](promoted-frame-training-invocation.json) · [Training and validation](rally_hit_promoted_frame.validation.json)

Counts below are TP / FP / FN, always on the original clock.

| Scope | Tolerance | Temporal control | Frame candidate |
| --- | --- | --- | --- |
| Original nine training clips, previously reviewed reference | 100 ms | 151 / 1 / 1 | 152 / 1 / 0 |
| Same nine clips | 50 ms | 138 / 14 / 14 | 137 / 16 / 15 |
| Six promoted training clips, including one confirmed interval | 100 ms and 50 ms | 59 / 2 / 3 | 61 / 1 / 1 |
| Two BFMD validation matches, complete-clock global scoring | 100 ms | 1273 / 64 / 125 | 1276 / 62 / 122 |
| Same validation matches | 50 ms | 1201 / 136 / 197 | 1192 / 146 / 206 |
| Fixed 102 camera windows, enhanced cached observations | 100 ms | 189 / 16 / 24 | 198 / 17 / 15 |
| Same camera windows | 50 ms | 172 / 33 / 41 | 180 / 35 / 33 |

The remaining full-video 100 ms errors are false frame 53 in Bangkok `1_05_02`, false frame 0 in professional match4 `1_15_10`, and missed frame 126 in match4 `2_05_07`. Frame 317 in the latter clip receives interval credit against confirmed contact [314,316]; this does not establish an exact close-up contact timestamp. The camera windows reuse full-clip cached observations and overlap, so they do not measure a freshly started pixel tracker or independent examples. Left-edge false positives increase from 14 to 16 at 100 ms. [Full-video comparison](promoted-frame-development-comparison.json) · [All clip scores](promoted-frame-training-clips.json) · [Camera windows](promoted-frame-camera-windows.json) · [Full-clock validation](promoted-frame-full-clock.json)

The training process printed Saved and Selected policy, then returned exit code 1 with no traceback even under faulthandler. The cause is unresolved. A separate process passed ZIP CRC, finite-array checks and strict version3/frame loading; actual official BFMD validation and an independent original-clock recomputation both exited 0 and reproduced every score. Full-video and camera-window evaluation processes also exited 0. These checks establish usable saved artifacts, not a successful training-process termination. [Execution evidence](promoted-frame-execution-verification.json)

Concurrent review of all 58 contacts in the three full Fuzhou clips was not used in training or scoring above. Its proposals remain separate from prior frozen references and reported results. No v3 unseen-match predictions, BFMD test or legacy evaluations were opened for this experiment. The public default model is unchanged.

Reproduce training with the command in the invocation JSON. For full-video scoring, restore [the evaluator](promoted-frame-evaluate-training-clips.py.txt) to `data/work/hit_promoted_frame_adaptation/evaluate_training_clips.py` and the model to that directory, then run it from the repository root. It verifies the previously frozen source-selection hash, source movies, model hash and original timestamps. Run camera diagnostics with `python -m scripts.probe_hit_camera_windows --model results/hit_detection/rally_hit_promoted_frame.npz --output data/work/hit_promoted_frame_reproduction/windows.json --threads 2`. Write fresh outputs under data/work to preserve the archived observations.
