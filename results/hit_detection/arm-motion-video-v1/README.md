# Optional learned arm residual in the public MP4 entry

The public `badminton.hit_video` API/CLI now accepts an optional arm model. The
portable archive stores its selected strength, feature version, training-plan
hash, epoch and exact base-model SHA-256. Loading rejects a mismatched base,
incompatible metadata, missing/nonfinite/wrong-shape weights, and unsupported
versions. It requires `--mode pose` with visual source-frame timing. Omitting
`--arm-model` retains existing dispatch and defaults.

Example, from the repository root (the local source movie supplies the input):

```powershell
python -m badminton.hit_video "比赛片段.mp4" --device cpu --model results/hit_detection/native-backend-boundary-development/boundary/rally_hit_native_boundary.npz --mode pose --arm-model results/hit_detection/arm-motion-video-v1/static_geometry.npz --output hits-arm.json
```

`motion_geometry.npz` is the corresponding movement-feature candidate.
`head_context_control.npz` is retained for comparison, not a recommended model.
All three packages reproduce the selected weights and strengths from
`arm-motion-development-v1`; no retraining or new model selection occurred.

This remains experimental. On 15 already-used training clips both geometric
packages give 214/1/0 TP/FP/FN at ±100 ms and 198/17/16 at ±50 ms. The Fuzhou
opening false event remains. BFMD validation remains 1281/63/117 (static) and
1279/62/119 (motion) at ±100 ms. These are development results, not independent
accuracy estimates. No independent test was opened and no default model changed.

## Verification

- All 130 existing/new regression tests pass, including portable-weight
  round-trips, base binding, corrupted archives, output protection, source-clock
  geometry, camera cuts and missing-pose fallback.
- The public API ran all 15 videos with each of the three residuals: all 45
  complete event objects exactly match the frozen experiment. It also ran the
  same explicit native base without an arm model: all 15 event objects exactly
  match the original archive. This checks the arm-disabled branch for that base;
  it is not a new real-video benchmark of the legacy default ContactTCN.
- Two public CLI runs verify the corrected Bangkok event list and the remaining
  Fuzhou opening failure. With the same two CPU threads as the API, entire JSON
  reports are exactly equal. The predictions preserve all original source-frame
  and peak-frame timestamps and include residual-model provenance.
- All video checks reuse verified cached pixel observations. They exercise the
  MP4 entry and processing pipeline, but do not rerun the expensive tracker or
  provide an independent test on new footage.

The first verification script completed all 60 API calls, then exited 1 because
it demanded byte-equal confidence scores across different CPU thread counts.
The CLI itself exited 0. Default CLI threads were 20 versus API threads 2;
maximum score difference was `6.217901216132304e-08`. Event frames/times and every
other JSON field were identical. The initial script, output and process record
are retained. A continuation checked the retained API files and reran only the
two CLI checks with matched threads; it exited 0 and both reports matched exactly.
No model, reference or detector logic was changed to resolve that comparison.

`verification.json` binds all packages and predictions to their sources.
`reproduction/` preserves export/integration-check scripts and changed code.
`integrity.json` seals this archive's file bytes.
