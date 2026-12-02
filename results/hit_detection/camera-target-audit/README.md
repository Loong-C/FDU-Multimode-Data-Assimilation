# Camera target audit

These are train-only target-construction audits, not model-accuracy results. Only the five BFMD `train` matches are read. No validation/test/legacy trajectories or labels, raw-video references, or v3 videos are needed. The original camera v1 model and its reports remain unchanged.

## Findings and definitions

- `source-context-v1-audit.json` reconstructs the 42f2445 training dataset with seeds 7613, 7714, 7815 and camera seed 7916. There are 1,844 camera crops and 1,802 encoded camera sequences. Its **primary half-open crop** definition finds 58 strong outside-generated encoded boundary targets (40 first, 18 last); five belong to crops with no inside contact. The closed retained-point-span sensitivity gives 61.
- `visible-events-v2-verification.json` uses the implemented **closed actual encoded macro-clock** `[clock[0],clock[-1]]`, with 1 ns numerical tolerance, including the true final sample after 25 fps augmentation. This finds 81 strong outside targets (40 first, 41 last): the extra 3 come from crop endpoint convention, and the extra 20 from internal macro-run bounds. All 81 are removed by v2. All 237 offset weights pointing outside are removed. Live has zero changed frames.
- `input-valid-live-parity.json` checks the actual `encode_record` branches on all 1,802 camera sequences / 329,366 frames. X, valid and live are byte-for-byte identical, as are camera RNG states and original times/xy/hit/bounce arrays. For this comparison, real kinematics is calculated once per crop and its immutable results are supplied to both actual encoder branches.
- All 3,653 BFMD default-v1 target tensors are byte-for-byte identical to the original target constructor. V2 is opt-in and changes camera views only; it does not promote a retained second shot to serve.

## Reproduction

Run from the repository root with the project Python environment, the pinned local BFMD train files under `data/raw/bfmd`, and parent archive `results/hit_detection/rally_hit_raw.npz` (SHA-256 `6c77beb994cc273145c2cbc872846a7e3fa5b29b6afa8c5c2cc2650181c4fed4`). No fetching is performed.

The v1 replay extracts only `random_camera_views` and `encode_record` from Git revision `42f244505b9ddb927c4e2aef62d62aae92ccb3b3`; it does not execute historical training or change the working tree. Other kinematic/loader dependencies are hash-checked. V2 replays require the target implementation from `e49bd498941c1f730627c7c8abb3432886935c7c`, or identical LF source hashes listed in the reports. A later changed implementation must not silently replace these audits.

```powershell
python -c "import runpy; runpy.run_path('results/hit_detection/camera-target-audit/reproduce_source_context_v1.py', run_name='__main__')"
python -c "import runpy; runpy.run_path('results/hit_detection/camera-target-audit/reproduce_visible_events_v2.py', run_name='__main__')"
python -c "import runpy; runpy.run_path('results/hit_detection/camera-target-audit/reproduce_input_parity.py', run_name='__main__')"
```

Fresh outputs go to `data/work/hit_camera_target_audit/replay/`; archived reports are never overwritten. To check source/model identities without opening BFMD data, set `sys.argv=['audit','--verify-source-only']` before `runpy.run_path` in any command above.

The paired training invocation is:

```powershell
python -m scripts.train_hit_raw_adaptation --model results/hit_detection/rally_hit_raw.npz --output data/work/hit_camera_visible_events/rally_hit_camera_visible.npz --epochs 6 --learning-rate 0.0001 --camera-views 1 --camera-target-policy visible-events-v2 --threads 2
```

That training invocation is documented for provenance, not run by these replay scripts. The resulting training process returned exit code 1 after Saved/Selected policy output without an observed traceback; separate artifact and inference verification does not establish why the process terminated that way.
