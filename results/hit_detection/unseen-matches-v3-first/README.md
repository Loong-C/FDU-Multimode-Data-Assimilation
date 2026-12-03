# Six-clip first frozen evaluation: pre-inference seal

This plan is committed before any hit prediction on `unseen-matches-v3.json`. It fixes the portable background model (epoch 33, cutoff 0.65), its base, all source code, pixel extractor weights, device choices, original video hashes, and the existing ±100/±50 ms scoring protocol. The run script refuses to overwrite an earlier attempt.

The six publisher-selected rally excerpts contain 98 confirmed point contacts and one unresolved observation across three matches outside hit-head training/development. TrackNet may have trained on the exact clips. This tests hit-head match transfer, not whole-pipeline unseen-video accuracy or complete-match dead-time false positives. The model uses automatic pixel features only; publisher human ball coordinates were used solely for independent reference review.

After this seal is pushed, restore the two reproduction scripts to `data/work/` and run `python data/work/run_unseen_v3_first.py run`. No model setting may be changed after viewing results while retaining a first-test claim. Extraction uses CUDA TrackNet/person detection and CPU OpenCV pose with two threads; the existing native evaluation CLI uses CPU hit prediction with two Torch threads and the verified fresh pixel caches.

At seal time there are no test predictions or scores in this directory. Results will be added in a later commit without altering `plan.json`.
