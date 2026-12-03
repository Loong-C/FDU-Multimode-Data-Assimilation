# Forward arm motion and matched controls — development only

Both geometric models remove the Bangkok false event without losing a confirmed
event on the 15 training clips. One false Fuzhou opening remains. The original
nine training clips now score 152/0/0 at ±100 ms, but this is **training accuracy**,
not an independent test or achievement of the overall 100% goal.

| Model | BFMD global ±100 ms TP/FP/FN | BFMD global ±50 ms TP/FP/FN | 15 training clips ±100 ms | 15 training clips ±50 ms |
| --- | --- | --- | --- | --- |
| Frozen native base | 1276/64/122 | 1199/141/199 | 214/2/0 | 198/18/16 |
| Forward motion + static geometry + head context | 1279/62/119 | 1201/140/197 | 214/1/0 | 198/17/16 |
| Static geometry + head context, same future gate | 1281/63/117 | 1198/146/200 | 214/1/0 | 198/17/16 |
| Head context only, same future gate | 1280/65/118 | 1199/146/199 | 213/2/1 | 197/18/17 |

The static-geometric control has slightly higher 100 ms validation F1 than the
motion model; motion has better 50 ms validation counts. The experiment does not
establish that arm motion is necessary for removing the Bangkok event. The
head-only control retains that false event and loses the known real frame 126 in
`professional_match4_2_05_07`; both geometric models retain the real contact.

BFMD scores count predictions across the complete publisher source clock,
including outside-rally detections. They remain publisher-trajectory evaluations,
not complete-video pixel tests. No BFMD test/legacy or sealed v3 inference was run.
Default weights and the public MP4 CLI were not changed by this experiment.

## Protocol

Frozen plan SHA-256:
`1c76a0e4faa1f15a5b2226cc57bbd8bf832fef79e5d24c59304610cf56092e75`.
Base model SHA-256:
`0cf71dbc974d8e6e3feb9330f9fa1583bf3dda02d49317ef796e51286d8cead0`.

All original base-head values, offsets, source clocks, static geometry, labels
and loss masks from `arm-fusion-development-v1` are exactly unchanged. The new
shared evidence gate retains 97,701 supervised frames, including 8,142 targets
above .25, from five BFMD training matches and the already-used 15 raw clips.
Raw rows retain weight 4. Validation rows never enter the optimizer.

The future window begins at the current source frame and ends at the first
sample 80–120 ms later. The closest temporal midpoint breaks ties toward the
earlier source frame with a 1 ns tolerance. Every selected-arm observation in
the window must be reliable; camera cuts and source-clock gaps over 50 ms reject
the window. No manual rally boundary, clip position, identity, quality value or
missingness indicator enters learned features. Missing evidence gives exactly
zero correction. Publisher pose availability remains a limitation shared by all
three controls.

All modes read the four base-head logits at current, midpoint and endpoint
frames. Static geometry adds the prior 12 same-frame features. Motion adds 12
shoulder-relative velocity, acceleration, angular-speed, extension and curvature
features, using current-frame height and direction. Forward-only sampling avoids
requiring missing pre-clip context, while events near the right edge cannot be
corrected. This is an offline lookahead model.

Each mode trains two seeds (8649/18649), 60 epochs, on CPU with two threads, with
96/48-unit hidden layers, AdamW, the original focal hit loss, and a .005 residual
square penalty. The residual is bounded to ±2 logits. Widths/parameter counts
are 36/8,257, 24/7,105 and 12/5,953 respectively. This is a matched data/training
protocol, not identical network capacity. It also differs from the earlier
single-frame experiment in gate, head context, capacity and epoch budget.

Only the two repeatedly used BFMD validation matches select epoch and strength
(0, .25, .5, 1), maximizing global F1 at 100 ms, then 50 ms, then lower strength
and earlier epoch. This expanded search is development tuning. Selections:

| Mode | Epoch / strength | Weight SHA-256 |
| --- | --- | --- |
| Motion geometry | 51 / .5 | `586a2b9377607948938e40f3aa6a84dd21075bf1bd3a1b205fe64a14895ab9be` |
| Static geometry | 51 / 1 | `28eeabcf6f923343638338c1f2a96d147552318db6662e427cfe67ded80b0011` |
| Head-context control | 55 / 1 | `9259228deb223f8b38fb7735766921b3324caf0395d0a090a6905cb99e0a698c` |

## Checks and remaining failure

All four native stages (build, baseline, train, evaluate) exited 0. The baseline
exactly reproduces the archived full-clock counts and all 15 raw event-frame
lists. Final BFMD counts agree across ordered dynamic programming, Hungarian
assignment and the checkpoint selector. Seventeen geometry/motion/fallback tests
pass, including 25/30/60 fps, crop/time-origin invariance, camera cuts, unreliable
interior pose samples and missing evidence. All control input prefixes and all
pre-existing cached arrays are checked exactly. Runtime versions are recorded.

A pre-freeze unit test exposed floating-point midpoint ties changing with an
absolute-clock shift; the frozen implementation contains the deterministic tie
fix. This was fixed before dataset generation or training.

At the remaining Fuzhou frame-0 false peak, the future gate is valid. The selected
motion correction is about −.097 logit; the static correction is about +.161.
Neither removes the false event. Only the motion model moves the score in the
needed direction for this training case. This observation does not establish a
general boundary rule or justify changing references.

`models/` retains the three selected checkpoints and the three zero-initialized
epoch-0 controls. All 183 checkpoint hashes, complete validation histories and
byte-exact subprocess streams are retained; remaining weights stay locally in
the work directory. `reproduction/` holds exact source snapshots. Reproduction
requires the previous verified local cache/source files; raw and derived pose
arrays are not redistributed. `integrity.json` seals this archive's bytes.
