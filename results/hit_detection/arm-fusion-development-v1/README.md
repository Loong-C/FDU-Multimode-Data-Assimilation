# Same-frame arm geometry residual: development experiment

The learned residual gives a small improvement on the two repeatedly used BFMD
validation matches. It does **not** remove the two remaining false detections on
the 15 training videos, and does not meet the automatic hit-detection goal.
No independent test was opened. The default model and public MP4 CLI are unchanged.

| Model | BFMD global ±100 ms TP/FP/FN | BFMD global ±50 ms TP/FP/FN | 15 training videos ±100 ms | 15 training videos ±50 ms |
| --- | --- | --- | --- | --- |
| Frozen native negative-augmentation base | 1276/64/122 | 1199/141/199 | 214/2/0 | 198/18/16 |
| Same-frame arm geometry + base heads | 1278/62/120 | 1199/141/199 | 214/2/0 | 198/18/16 |
| Base heads only, same evidence gate | 1277/64/121 | 1199/142/199 | 214/2/0 | 198/18/16 |

Counts include all predictions on the complete published BFMD source clock,
including detections outside manual rally windows. This is publisher-trajectory
evaluation, not an independent complete-video pixel test. Raw-video interval-only
references and sparse/uncertain training masks retain their existing semantics.

## Frozen protocol

- Base SHA-256: `0cf71dbc974d8e6e3feb9330f9fa1583bf3dda02d49317ef796e51286d8cead0`.
- Plan SHA-256: `5310a1a83fe0fb232f2987b689b8b0c26688014b7d4325b2c011273d1460b1df`.
- Five BFMD training matches and the already-used 15 raw videos provide 39
  records, 118,873 gated supervised frames, and 11,176 soft-positive frames
  (`target > .25`). Raw rows have weight 4. Native BFMD observations only are used
  in this residual experiment; there is no additional trajectory augmentation.
- Two seeds (8649 and 18649), 20 epochs, CPU with two threads, 64/32-unit MLP,
  bounded ±2 logit residual, hit-only focal BCE and residual-square penalty.
- Only the two BFMD validation matches select epoch and residual strength from
  0, .25, .5, 1. Selection orders global F1 at 100 ms, then 50 ms, lower strength,
  then earlier epoch. All original decoder parameters remain fixed.
- Geometry selects epoch 8/strength 1; head-only control selects epoch 18/.5.
  Full histories and every epoch's two-member weights are preserved.

The same-frame input uses the nearest wrist's shoulder, elbow and wrist geometry,
normalized by player box height. Selection happens before the confidence check:
an unreliable nearby hand cannot be replaced by a reliable distant player. Four
candidate arms must have finite geometry; the selected arm needs all three
quality scores ≥.5. Confidence values, player/hand identities, source frame
positions, rally boundaries and missingness indicators are absent from learned
features. No residual is applied when evidence is missing or the base frame is
ineligible. The head-only control uses this identical gate, so availability alone
cannot be credited as an advantage of geometry over that control.

BFMD poses exist only within publisher rally intervals; pose-source and camera
domain differences remain limitations. The geometry has no arm velocity, no
temporal context, and no visual-contact-to-departure shift. Horizontal direction
is canonicalized using the wrist-minus-shoulder x component; exactly vertical
arms retain the source x orientation. This is not a universally invariant pose
representation. The head-only network has 768 fewer weights per member because
it omits 12 geometric inputs. This is a matched protocol, not identical capacity.

## Checks and failure diagnosis

The cached baseline reproduces all 15 raw event-frame lists exactly and the BFMD
global counts at both tolerances. The final results agree across ordered dynamic
programming, independent Hungarian assignment, and the checkpoint selector's
cardinality matcher. There are 300 randomized matcher checks, 300 exact target
equivalence checks, and 9 geometry/fallback unit tests. All local cache hashes and
training-only optimizer inputs are verified. Validation caches have no target or
loss-mask arrays. Missing-evidence corrections are exactly zero.

Preparation, baseline verification, training, and corrected evaluation exited
normally. The initial final evaluator exited 1 because its prediction wrapper
omitted required source-clock metadata (`source_frames`, `frame_index_origin`,
`fps`). Its source and streams are retained. The corrected copy adds only that
metadata; predictions, references, matching and selection did not change.

Both raw-video false peaks have valid geometry. At Bangkok peak 54 the selected
geometric correction is only about +.001 logit; at Fuzhou frame 0 it is about
−.012. Neither removes the false event. The only raw frame-list change, shared by
both residual models, is Fuzhou `3_18_17` frame 507 → 509; aggregate counts are
unchanged. These are training cases, not new tests.

## Reproduction and retained files

`reproduction/` contains exact source snapshots, including the frozen evaluator
and its separately recorded metadata fix. Restore the `.py.txt` files to their
recorded module paths and use the same pinned local sources. Start in a fresh
work directory: stage wrappers refuse to overwrite previous process records.
The sequence is freeze → build → baseline → train → corrected evaluation → verify.
`data.json` identifies all cache/source hashes; raw and derived pose arrays remain
local under the dataset's research-only distribution terms. Model archives,
plans, histories, predictions, failures and byte-exact subprocess streams are
included. `integrity.json` seals the archive's file bytes.
