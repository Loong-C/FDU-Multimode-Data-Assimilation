# Hard-negative weighting: rejected development recipe

Applying eightfold weight to uniformly selected difficult training negatives
does not remove the Fuzhou opening false event, and all three selected models
lose the known real contact at source frame 126 in `professional_match4_2_05_07`.
The earlier portable geometric models are retained; these weights are not
substituted into the public examples or defaults.

| Hard-negative model | BFMD global ±100 ms TP/FP/FN | BFMD global ±50 ms TP/FP/FN | 15 training clips ±100 ms | 15 training clips ±50 ms |
| --- | --- | --- | --- | --- |
| Motion geometry | 1273/56/125 | 1198/131/200 | 213/1/1 | 197/17/17 |
| Static geometry | 1276/62/122 | 1198/140/200 | 213/1/1 | 197/17/17 |
| Head-context control | 1274/61/124 | 1196/139/202 | 213/1/1 | 197/17/17 |

For comparison, the prior matched motion/static recipes score 214/1/0 on the
15 training clips and respectively 1279/62/119 and 1281/63/117 on BFMD at 100 ms.
All results use already-opened development data. No independent test was opened.

## Frozen change and checks

Plan SHA-256:
`89bd3e05469322188c262a38b01679b64cdadc426f1c9561492d435c216996fd`.
The base remains `0cf71dbc974d8e6e3feb9330f9fa1583bf3dda02d49317ef796e51286d8cead0`.

Among already-supervised, eligible, future-pose-gated training rows, require
Gaussian hit target `< 1e-4` and base hit probability `≥ .35`. The first condition
puts the row more than 120 ms from its nearest supervised departure target
(28 ms target sigma). This selects 377 BFMD and 13 raw rows, with no clip-specific
rule. Their original float32 loss weights are multiplied by eight, adding 3,003
units of weight. Raw rows otherwise retain weight 4. No input, target, mask,
reference, seed, optimizer, epoch budget, decoder or checkpoint-selection rule
changes. The 97,701 training rows contain 8,142 soft positives; raw contributes
4,892 rows and 475 positives before weighting.

The prior 60-epoch, two-seed recipes are reused as controls. Their executed
motion/MLP/encoding/residual ASTs are verified unchanged despite the intervening
addition of archive I/O helpers. Training and evaluation exit 0. All 390 selected
rows, exact cache hashes, float32 weights and training-only optimizer inputs are
recomputed. Final BFMD counts agree across DP, Hungarian matching and the fast
selector. Three selected weights and hashes of all 183 checkpoints are retained.
The immutable independent references are verified against the committed bytes.

Selections are motion epoch 42/strength .5, static epoch 45/.25, and head-context
epoch 11/.5. The full-strength motion correction at the remaining false opening
is about −.339 logit, but the selected strength halves it. At the true frame-127
departure the full-strength correction is about −.063, enough to lose the visual
frame-126 event. This diagnosis does not justify altering individual thresholds.

## Fixed camera-window diagnostic

`camera-windows/` adds a separate diagnostic for the frozen earlier controls and
this recipe. It uses the original nine sources and 102 label-independent
60-frame windows starting at `15 + 40*k`, for raw and enhanced tracks. The base
exactly reproduces every original window event object and score. No fixed wrist
rescues are added, preserving comparability with the earlier temporal-only
window diagnostic; this is not a fresh pixel extraction or a new test set.

Enhanced-window counts:

| Model | ±100 ms TP/FP/FN | ±50 ms TP/FP/FN | Left-edge TP/FP at 100 ms |
| --- | --- | --- | --- |
| Frozen base | 198/13/15 | 180/31/33 | 10/10 |
| Earlier motion geometry | 200/11/13 | 179/32/34 | 11/10 |
| Earlier static geometry | 199/12/14 | 181/30/32 | 10/11 |
| Earlier head-context control | 199/13/14 | 180/32/33 | 11/11 |
| Hard-negative motion | 200/11/13 | 179/32/34 | 11/10 |
| Hard-negative static | 198/12/15 | 180/30/33 | 10/10 |
| Hard-negative head-context | 198/12/15 | 181/29/32 | 10/10 |

The earlier motion model improves the 100 ms window counts but has slightly worse
50 ms counts; the advantage is not uniform across timing tolerances. Raw-window
counts and every per-window event remain in the JSON report. None reaches zero
error on the windows, so no 100% conclusion follows from the nine full training
videos' 152/0/0 result.
