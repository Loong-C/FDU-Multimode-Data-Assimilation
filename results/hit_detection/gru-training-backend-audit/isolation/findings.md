# CUDA shutdown diagnostic

A pure torch.nn.GRU with two layers, nonzero dropout, packed variable-length batch2 and CUDA train-mode forward reproduces native returncode3221226505 (0xC0000409) after runpy_returned_normally and atexit_callback, with empty stderr. Backward, AdamW, project model, sklearn, and real data are not required by this reproducer.

The tested differentiator is the cuDNN GRU train/nonzero-dropout path and shutdown. This is a Windows fail-fast status; it does not identify an actual buffer overflow, faulty DLL, destructor, or prove historical full training had the identical native status. Historical external shell exit1 remains unchanged.

| Synthetic case | Native return code |
|---|---|
| cpu-rally-training-step | 0x0 |
| cuda-conv-minimal-forward | 0x0 |
| cuda-conv-minimal-backward | 0x0 |
| cuda-conv-minimal-step | 0x0 |
| cuda-rally-training-forward | 0xc0000409 |
| cuda-rally-training-backward | 0xc0000409 |
| cuda-rally-training-step | 0xc0000409 |
| cuda-rally-minimal-forward | 0xc0000409 |
| cuda-gru-minimal-forward | 0x1 (diagnostic script error; excluded) |
| cuda-conv-training-forward | 0x0 |
| cuda-rally-training-forward-flatten | 0xc0000409 |
| cuda-rally-training-forward-no-cudnn | 0x0 |
| cuda-gru-minimal-train-forward | 0xc0000409 |
| cuda-gru-minimal-eval-forward | 0x0 |
| cuda-gru-minimal-dropout0-forward | 0x0 |
| cuda-gru-minimal-no-cudnn-forward | 0x0 |
| cuda-rally-training-no-cudnn-step | 0x0 |
| cuda-rally-training-scoped-gru-3-step | 0x0 |

The narrowest tested successful control changes only the GRU forward backend inside a local `torch.backends.cudnn.flags(enabled=False)` context. Three AdamW steps complete with finite values and native exit0; dropout remains 0.2, and convolutions retain cuDNN. This was implemented only in a synthetic probe. Production code, old model artifacts, and historical shell exit1 records remain unchanged.

A backend change affects numerical execution and stochastic training. Before adoption, use an explicit training policy, verify an actual short training subprocess returns0, and measure runtime/validation effects. Do not relabel old nonzero exits as success.

Each run preserves raw `stdout.bin` / `stderr.bin`, readable text copies, and `trace.jsonl`. All original-symptom failures reached normal runpy return and the registered atexit callback; stderr was empty. One initial pure-GRU probe had an ordinary Python variable-initialization error, retained separately and corrected before drawing GRU conclusions.

Parent and torch-only workers start with KMP_DUPLICATE_LIB_OK unset. Current sklearn/__init__.py line56 sets it to True on import. This existing library side effect was observed and logged, not introduced as a workaround. Pure-GRU failure reproduces without sklearn.

Each round report records exact script hashes. Historical copies are in synthetic-round1-source, isolation-round2-source and cudnn-round3-source; restore those script bytes to the main diagnostic directory to replay that historical round, including its documented round2 script bug. Current scripts include the bugfix and narrow-GRU control.

See `findings.json` for all commands, package identities, hashes, and limitations. No official bug diagnosis is claimed.
